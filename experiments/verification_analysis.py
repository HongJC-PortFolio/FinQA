"""Post-hoc analysis of the M verifier/repair follow-up. CPU only; no model, no inference.

Labels compared (qid-paired, dev 30 + dev_unans 10):
    P1, A0_B0, A1_B0          stored results of the earlier prompt experiment (read only;
                              earlier labels P1, A0, A1 under its own root)
    A0_B1 .. A1_B3              new stores (experiments/verification_experiment.py; B1, B2, B3)

Reuse is allowed only when the data hashes, model/tokenizer revisions, generation settings,
constrained decoding, fixed experiment settings, limits and initial prompt hash agree with the
new stores (hard check). Code commit, library versions and GPU/driver are recorded as soft
differences. Initial and final answers are scored with the unchanged official scorer through
experiments/prompt_analysis helpers. Unmeasured values stay missing, never 0. P1 comparisons use
M's full cost (initial + verification + repair + re-execution).
"""

from collections import Counter
import copy
import hashlib
from pathlib import Path
from statistics import mean

from agents.constrained_decoding import BASE_SCHEMA_NAMES
from scoring import score as official
from . import prompt_analysis as pa
from . import prompt_experiment as pe
from . import verification_experiment as ve
from .agent_runner import read_questions
from .runner_storage import encoded, merge, read_store

CORRECT = pa.CORRECT
SPLITS = pe.SPLITS
# label: (earlier prompt-experiment label or None, agent, prompt_variant, verification_variant)
LABELS = {'P1': ('P1', 'P1', None, None), 'A0_B0': ('A0', 'M', 'A0', 'B0'), 'A1_B0': ('A1', 'M', 'A1', 'B0'),
          **{label: (None, 'M', a, b) for label, (_, a, b) in ve.LABELS.items()}}
PAIRWISE = (('B0->B1', 'A0_B0', 'A0_B1'), ('B0->B1', 'A1_B0', 'A1_B1'),
            ('B1->B2', 'A0_B1', 'A0_B2'), ('B1->B2', 'A1_B1', 'A1_B2'),
            ('B1->B3', 'A0_B1', 'A0_B3'), ('B1->B3', 'A1_B1', 'A1_B3'),
            ('A0->A1', 'A0_B0', 'A1_B0'), ('A0->A1', 'A0_B1', 'A1_B1'), ('A0->A1', 'A0_B2', 'A1_B2'),
            ('A0->A1', 'A0_B3', 'A1_B3'))
INTERPRETATION = {'B0->B1': 'verifier change (parser fix + currency-omission partial, combined)',
                  'B1->B2': 'compromise repair prompt (combined wording changes)',
                  'B1->B3': 'repair may switch to insufficient_evidence (contract + short guidance)',
                  'A0->A1': 'initial prompt difference'}
IDENTITY_PAIRS = (('B1 vs B2', 'A0_B1', 'A0_B2'), ('B1 vs B2', 'A1_B1', 'A1_B2'),
                  ('B1 vs B3', 'A0_B1', 'A0_B3'), ('B1 vs B3', 'A1_B1', 'A1_B3'),
                  ('B0 vs B1 (reference)', 'A0_B0', 'A0_B1'), ('B0 vs B1 (reference)', 'A1_B0', 'A1_B1'))
COMPARE_METRICS = ('total_latency', 'input_tokens', 'output_tokens', 'llm_calls', 'tool_calls', 'peak_vram',
                   'max_context_length')


# ---------- loading ----------

def load_new(root, label, split, work, catalog=None):
    found = ve.shards(root, label, split)
    if not found:
        return None, {}
    if len(found) == 1:
        manifest, _, records = read_store(found[0])
    else:
        target = Path(work) / 'merged' / label / split
        merge([str(p) for p in found], str(target))
        manifest, _, records = read_store(target)
    ve.check_store(manifest, label, split, catalog=catalog)
    return manifest, records


def _runner_catalog(catalog):
    """label -> (condition, prompt, verification) of the labels stored by the verification runner."""
    return {label: entry[1:] for label, entry in catalog.items() if entry[0] is None}


def load(prompt_root, root, label, split, work, catalog=None):
    catalog = catalog or LABELS
    earlier = catalog[label][0]
    if earlier is not None:  # Read-only reuse; prompt hash is checked against the current A0/A1 text.
        return pa.load_label(prompt_root, earlier, split, Path(work) / 'earlier')
    return load_new(root, label, split, work, _runner_catalog(catalog))


def comparable(manifest):
    """Fields that must agree for results to be compared (hard check)."""
    common = manifest['common']
    engine = copy.deepcopy(common['engine'])
    info = engine.get('constrained_decoding_info')
    if isinstance(info, dict):
        info.pop('compile_seconds', None)  # Session-specific wall time.
        # Grammars added later (B3 repair) are a soft difference; the base grammars must agree.
        if isinstance(info.get('schemas'), list):
            info['schemas'] = [s for s in info['schemas'] if s in BASE_SCHEMA_NAMES]
    engine.pop('versions', None)  # Library versions: soft difference.
    settings = {k: common['settings'].get(k) for k in (*pe.FIXED_SETTINGS, 'revision') if k != 'local_files_only'}
    dataset = {k: common['dataset'].get(k) for k in ('sha256', 'answer_sha256', 'manifest_sha256', 'qids', 'count')}
    return dict(settings=settings, dataset=dataset, engine=engine, loading=common['loading'],
                limits=common['limits'], measurement=common['measurement'])


def soft(manifest):
    common = manifest['common']
    return dict(commit=common['code']['commit'], source_sha256=common['code']['source_sha256'],
                python=common['software'].get('python'), cuda=common['software'].get('cuda'),
                packages=common['software'].get('packages'), engine_versions=common['engine'].get('versions'),
                gpu=common['hardware'].get('gpu_models_drivers'),
                constrained_schemas=(common['engine'].get('constrained_decoding_info') or {}).get('schemas'))


def check_compatibility(manifests, catalog=None):
    """manifests: {(label, split): manifest}. Raises on a hard difference; returns per-store rows."""
    catalog = catalog or LABELS
    rows, reference = [], {}
    new = [k for k in manifests if catalog[k[0]][0] is None]
    for split in SPLITS:
        anchor = next((k for k in new if k[1] == split), None) or next((k for k in manifests if k[1] == split), None)
        if anchor is not None:
            reference[split] = (anchor, comparable(manifests[anchor]), soft(manifests[anchor]))
    for (label, split), manifest in sorted(manifests.items()):
        anchor, hard, soft_ref = reference[split]
        mine = comparable(manifest)
        differing = sorted(k for k in hard if hard[k] != mine[k])
        if differing:
            raise ValueError(f'{label}/{split}: not comparable with {anchor[0]}/{split}: {differing}')
        current = soft(manifest)
        prompt = manifest['common'].get('prompt') or {}
        rows.append(dict(label=label, split=split, reused=catalog[label][0] is not None, compatible=True,
            reference=anchor[0], prompt_sha256=prompt.get('system_prompt_sha256'),
            verification=(manifest['common'].get('verification') or {}).get('variant'),
            parser_fix_applied=(manifest['common'].get('verification') or {}).get('parser_fix_applied', False),
            commit=current['commit'], source_sha256=current['source_sha256'],
            soft_differences=sorted(k for k in current if current[k] != soft_ref[k])))
    return rows


# ---------- per-run facts (stored history only) ----------

def _plans(history):
    plans = [e for e in history if e['event'] == 'plan']
    return (next((e['response'] for e in plans if e.get('repair') == 0), None),
            next((e['response'] for e in plans if e.get('repair') == 1), None))


def repair_change(history):
    """Structured comparison of the parsed initial and repair responses (plan events)."""
    if not any(e['event'] == 'repair_llm' for e in history):
        return None
    initial, repaired = _plans(history)
    if repaired is None or initial is None:
        return 'no_valid_repair_response'
    if repaired['kind'] != initial['kind']:  # e.g. plan_to_insufficient_evidence (B3 only).
        return f"{initial['kind']}_to_{repaired['kind']}"
    if repaired == initial:
        return 'identical'
    strip = lambda r: {k: v for k, v in r.items() if k != 'unit'}
    if strip(repaired) == strip(initial):
        return 'unit_only'
    return 'plan_or_operand_changed'


def _currency_omitted(report):
    return sum(i['code'] == 'final_unit_unverifiable' and (i.get('details') or {}).get('reason') == 'currency_omitted'
               for i in report['issues'])


def facts(run):
    history = run['history']
    summary = pa.run_summary(run)
    validations = [e for e in history if e['event'] == 'automatic_validation']
    first = next((e for e in validations if e['repair'] == 0), None)
    second = next((e for e in validations if e['repair'] == 1), None)
    initial_llm = next((e for e in history if e['event'] == 'llm' and e['attempt'] == 1), None)
    initial_plan, repair_plan = _plans(history)
    return dict(summary, raw_initial=initial_llm.get('raw_response') if initial_llm else None,
                initial_plan=initial_plan, repair_plan=repair_plan, repair_change=repair_change(history),
                initial_kind=initial_plan['kind'] if initial_plan else None,
                repair_kind=repair_plan['kind'] if repair_plan else None,
                initial_currency_omitted=_currency_omitted(first['report']) if first else 0,
                revalidation_currency_omitted=_currency_omitted(second['report']) if second else 0)


# ---------- analysis ----------

def analyze(repo, prompt_root, root, answer_paths, output, *, labels=None, allow_partial=False, catalog=None,
            roots=None, pairwise=PAIRWISE, identity_pairs=IDENTITY_PAIRS, interpretation=INTERPRETATION,
            notes=None, extra_tables=None):
    """catalog: label -> (earlier prompt-experiment label or None, agent, prompt, verification) (default LABELS);
    roots: {label: root} for runner stores kept under another root than `root`; extra_tables:
    callable(scored, per_question, golds) -> {name: rows}, written with the standard tables."""
    catalog = catalog or LABELS
    labels = tuple(catalog) if labels is None else labels
    roots = roots or {}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    expected = {s: read_questions(pe.split_files(repo, s)[0])[1] for s in SPLITS}
    stores, manifests, by_split, integrity = {}, {}, {}, []
    for label in labels:
        stores[label] = {}
        agent = catalog[label][1]
        for split in SPLITS:
            manifest, records = load(prompt_root, roots.get(label, root), label, split, output / 'work', catalog)
            keys = {(q, agent, 1) for q in expected[split]['qids']}
            if manifest is not None:
                if manifest['common']['dataset']['sha256'] != expected[split]['sha256']:
                    raise ValueError(f'{label}/{split}: question file differs from the stored data hash')
                manifests[(label, split)] = manifest
                by_split.setdefault(split, []).append(manifest)
            extra = set(records) - keys
            if extra:
                raise ValueError(f'{label}/{split}: unexpected executions {sorted(extra)}')
            runs = [r['run'] for r in records.values()]
            integrity.append(dict(label=label, split=split, expected=len(keys), completed=len(records),
                missing=sorted(k[0] for k in keys - records.keys()),
                fingerprint=manifest['fingerprint'] if manifest else None,
                callback_mismatches=sum(r['callback_counts'].get('matches_engine_and_tools') is False for r in runs),
                incomplete_measurements=sum(not r['coverage'].get('calls_complete', False)
                    or r['coverage'].get('input_tokens_unknown', 0) > 0
                    or r['coverage'].get('output_tokens_unknown', 0) > 0 for r in runs),
                vram_measured=sum(r['metrics']['peak_vram'] is not None for r in runs)))
            stores[label][split] = {k[0]: r['run'] for k, r in records.items()}
    missing = [row for row in integrity if row['missing']]
    if missing and not allow_partial:
        raise ValueError('missing executions: ' + '; '.join(f"{r['label']}/{r['split']}={len(r['missing'])}"
                                                            for r in missing))
    compatibility = check_compatibility(manifests, catalog)
    golds, answer_hashes = pa.load_golds(answer_paths, by_split)
    for split in SPLITS:
        if {q for q, g in golds.items() if g['split'] == split} != set(expected[split]['qids']):
            raise ValueError(f'{split}: answer/question ID sets differ')

    strict = not allow_partial
    scored, per_question = {}, []
    for label in labels:
        runs = {q: run for split in SPLITS for q, run in stores[label][split].items()}
        is_m = catalog[label][1] == 'M'
        info = {q: facts(run) for q, run in runs.items()} if is_m else {}
        final = pa._score(output, f'{label}_final', {q: r['result'] for q, r in runs.items()}, golds, strict)
        initial = (pa._score(output, f'{label}_initial', {q: f['initial_result'] for q, f in info.items()},
                             golds, strict) if is_m else (None, None))
        scored[label] = dict(runs=runs, facts=info, final=final, initial=initial)
        for qid in sorted(golds):
            run, fact = runs.get(qid), info.get(qid)
            row = dict(qid=qid, split=golds[qid]['split'], type=golds[qid]['type'], label=label,
                       agent=catalog[label][1], prompt_variant=catalog[label][2],
                       verification_variant=catalog[label][3], completed=run is not None,
                       final_status=run['result']['status'] if run else None,
                       final_answer=run['result']['answer'] if run else None,
                       final_unit=run['result']['unit'] if run else None,
                       final_outcome=final[1][qid]['outcome'], final_correct=final[1][qid]['outcome'] in CORRECT,
                       termination_reason=run['termination_reason'] if run else None)
            if is_m:
                init_correct = initial[1][qid]['outcome'] in CORRECT
                row.update(initial_status=fact['initial_result']['status'] if fact else None,
                    initial_answer=fact['initial_result']['answer'] if fact else None,
                    initial_unit=fact['initial_result'].get('unit') if fact else None,
                    initial_outcome_kind=fact['initial_outcome'] if fact else None,
                    initial_official=initial[1][qid]['outcome'], initial_correct=init_correct,
                    transition=('C' if init_correct else 'W') + '->' + ('C' if row['final_correct'] else 'W'),
                    initial_validation=fact['initial_validation'] if fact else None,
                    initial_issue_codes=fact['initial_issue_codes'] if fact else None,
                    initial_currency_omitted=fact['initial_currency_omitted'] if fact else None,
                    repaired=fact['repaired'] if fact else None,
                    repair_change=fact['repair_change'] if fact else None,
                    initial_kind=fact['initial_kind'] if fact else None,
                    repair_kind=fact['repair_kind'] if fact else None,
                    revalidation=fact['revalidation'] if fact else None,
                    revalidation_issue_codes=fact['revalidation_issue_codes'] if fact else None,
                    validation_review_flag=pa._review_flag(init_correct, fact['initial_validation']) if fact else None)
            if run:
                row.update({'cost_' + m: run['metrics'][m] for m in (*pa.COST_METRICS, 'repair_count')})
                if fact:
                    for prefix, call in (('initial_llm_', fact['initial_call']), ('repair_llm_', fact['repair_call'])):
                        for name in ('input_tokens', 'output_tokens', 'latency'):
                            row[prefix + name] = call[name] if call else None
            per_question.append(row)

    final_rows, initial_rows, repair_rows, code_rows, crosstab_rows = [], [], [], [], []
    for label in labels:
        data = scored[label]
        runs, info = data['runs'], data['facts']
        summary, detail = data['final']
        n = summary['n_total']
        split_acc = pa._accuracy_by_split(detail, golds)
        statuses = Counter(r['result']['status'] for r in runs.values())
        row = dict(label=label, agent=catalog[label][1], prompt_variant=catalog[label][2],
            verification_variant=catalog[label][3], reused=catalog[label][0] is not None, n=n, completed=len(runs),
            final_accuracy=summary['accuracy_overall'], final_dev_accuracy=split_acc['dev'],
            final_dev_unans_accuracy=split_acc['dev_unans'], false_refusal_rate=summary['false_refusal']['rate'],
            failure_rate=pa._rate(statuses['failed'] + n - len(runs), n),
            final_answered=statuses['answered'], final_insufficient=statuses['insufficient_evidence'],
            final_failed=statuses['failed'])
        for metric in pa.COST_METRICS:
            row['mean_' + metric], row['measured_' + metric] = pa._mean(
                r['metrics'][metric] for r in runs.values() if pa._measured(r, metric))
        for metric in ('peak_vram', 'max_context_length'):
            row['max_' + metric] = max((r['metrics'][metric] for r in runs.values()
                                        if r['metrics'][metric] is not None), default=None)
        row['callback_mismatches'] = sum(r['callback_counts'].get('matches_engine_and_tools') is False
                                         for r in runs.values())
        row['measurement_coverage'] = pa._rate(sum(r['coverage'].get('calls_complete', False)
            and not r['coverage'].get('input_tokens_unknown', 0) and not r['coverage'].get('output_tokens_unknown', 0)
            for r in runs.values()), len(runs))
        final_rows.append(row)
        for split in SPLITS:
            for reason, count in Counter(r['termination_reason'] for q, r in runs.items()
                                         if golds[q]['split'] == split).items():
                code_rows.append(dict(label=label, split=split, stage='termination_reason', code=reason,
                                      reason=None, count=count))
        if not info:
            continue
        init_summary, init_detail = data['initial']
        init_split = pa._accuracy_by_split(init_detail, golds)
        outcomes = Counter(f['initial_outcome'] for f in info.values())
        attempted = sum(f['initial_calc_attempted'] for f in info.values())
        success = sum(f['initial_calc_success'] for f in info.values())
        initial_rows.append(dict(label=label, prompt_variant=catalog[label][2], verification_variant=catalog[label][3],
            n=n, completed=len(info), initial_accuracy=init_summary['accuracy_overall'],
            initial_dev_accuracy=init_split['dev'], initial_dev_unans_accuracy=init_split['dev_unans'],
            initial_false_refusal_rate=init_summary['false_refusal']['rate'],
            no_initial_candidate=sum(not f['initial_recorded'] for f in info.values()),
            json_parse_failures=outcomes['json_parse_failure'], schema_failures=outcomes['schema_validation_failure'],
            calc_attempted=attempted, calc_success=success, calc_success_rate=pa._rate(success, attempted)))
        for f in info.values():
            for stage, report_codes, key_name in (('initial_validation_issue', f['initial_issue_codes'], 'initial'),
                                                  ('revalidation_issue', f['revalidation_issue_codes'], 'revalidation')):
                for code in report_codes:
                    code_rows.append(dict(label=label, split=None, stage=stage, code=code, reason=None, count=1))
                omitted = f[f'{key_name}_currency_omitted']
                if omitted:
                    code_rows.append(dict(label=label, split=None, stage=stage, code='final_unit_unverifiable',
                                          reason='currency_omitted', count=omitted))
        for outcome, count in outcomes.items():
            code_rows.append(dict(label=label, split=None, stage='initial_outcome', code=outcome, reason=None,
                                  count=count))
        validation = Counter(f['initial_validation'] for f in info.values())
        repaired = [q for q, f in info.items() if f['repaired']]
        revalidation = Counter(info[q]['revalidation'] for q in repaired)
        changes = Counter(info[q]['repair_change'] for q in repaired)
        mine = [r for r in per_question if r['label'] == label and r['completed']]
        transitions = Counter(r['transition'] for r in mine)
        rep_transitions = Counter(r['transition'] for r in mine if r.get('repaired'))
        costs = [info[q]['repair_cost'] for q in repaired if info[q]['repair_cost']]
        initial_correct = sum(init_detail[q]['outcome'] in CORRECT for q in golds)
        final_correct = sum(detail[q]['outcome'] in CORRECT for q in golds)
        repair_row = dict(label=label, prompt_variant=catalog[label][2], verification_variant=catalog[label][3], n=n,
            initial_accuracy=pa._rate(initial_correct, n), final_accuracy=pa._rate(final_correct, n),
            accuracy_change_pp=100 * (final_correct - initial_correct) / n if n else None,
            initial_validation_passed=validation['passed'], initial_validation_partial=validation['partial'],
            initial_validation_failed=validation['failed'], initial_validation_not_run=validation['not_run'],
            initial_currency_omitted_runs=sum(f['initial_currency_omitted'] > 0 for f in info.values()),
            initial_partial_with_currency_omitted=sum(
                f['initial_validation'] == 'partial' and f['initial_currency_omitted'] > 0 for f in info.values()),
            repairs=len(repaired), repair_rate=pa._rate(len(repaired), len(info)),
            revalidation_passed=revalidation['passed'], revalidation_partial=revalidation['partial'],
            revalidation_failed=revalidation['failed'], revalidation_not_run=revalidation['not_run'],
            repair_identical=changes['identical'], repair_unit_only=changes['unit_only'],
            repair_plan_or_operand_changed=changes['plan_or_operand_changed'],
            repair_no_valid_response=changes['no_valid_repair_response'])
        # Switches to insufficient_evidence in the repair (B3 only; 0 elsewhere), split by data part:
        # dev_unans = intended correct refusals, dev = possible new false refusals.
        switched = [r for r in mine if r.get('repaired') and r.get('repair_kind') == 'insufficient_evidence'
                    and r.get('initial_kind') != 'insufficient_evidence']
        repair_row.update(
            repair_plan_to_insufficient=changes['plan_to_insufficient_evidence'],
            repair_direct_to_insufficient=changes['direct_to_insufficient_evidence'],
            repair_to_insufficient_dev=sum(r['split'] == 'dev' for r in switched),
            repair_to_insufficient_dev_unans=sum(r['split'] == 'dev_unans' for r in switched),
            repair_to_insufficient_correct=sum(r['final_correct'] for r in switched),
            repair_to_insufficient_revalidation=dict(Counter(r['revalidation'] for r in switched)) or None)
        for scope, counter in (('all', transitions), ('repaired', rep_transitions)):
            for t in ('W->C', 'C->W', 'C->C', 'W->W'):
                repair_row[f'{scope}_{t}'] = counter[t]
        repair_row['initial_correct_preserved_rate'] = pa._rate(
            transitions['C->C'], transitions['C->C'] + transitions['C->W'])
        for name in ('input_tokens', 'output_tokens', 'llm_latency', 'elapsed'):
            repair_row['mean_repair_' + name], repair_row['measured_repair_' + name] = pa._mean(
                c.get(name) for c in costs)
        repair_rows.append(repair_row)
        for stage, status_key, correct_key in (('initial', 'initial_validation', 'initial_correct'),
                                               ('post_repair', 'revalidation', 'final_correct')):
            table = Counter((r[status_key], r[correct_key]) for r in mine if r.get(status_key) is not None)
            for (status_value, correct), count in sorted(table.items(), key=str):
                crosstab_rows.append(dict(label=label, stage=stage, validation=status_value,
                                          official_correct=correct, count=count))

    compare_rows = [_paired('P1->M', 'P1', label, scored, interpretation) for label in labels
                    if label != 'P1' and 'P1' in scored]
    pair_rows = [_paired(name, a, b, scored, interpretation) for name, a, b in pairwise
                 if a in scored and b in scored]
    identity_rows = []
    for name, a, b in identity_pairs:
        if a in scored and b in scored:
            identity_rows.extend(_identity(name, a, b, scored))

    codes = Counter()
    for row in code_rows:
        codes[(row['label'], row['split'], row['stage'], row['code'], row['reason'])] += row['count']
    code_rows = [dict(label=k[0], split=k[1], stage=k[2], code=k[3], reason=k[4], count=v)
                 for k, v in sorted(codes.items(), key=str)]
    wide = {}
    for row in per_question:
        item = wide.setdefault(row['qid'], dict(qid=row['qid'], split=row['split'], type=row['type']))
        item[f"{row['label']}_final_correct"] = row['final_correct'] if row['completed'] else None
        if 'initial_correct' in row:
            item[f"{row['label']}_initial_correct"] = row['initial_correct'] if row['completed'] else None
            item[f"{row['label']}_transition"] = row['transition'] if row['completed'] else None

    tables = dict(final_performance=final_rows, vs_p1=compare_rows, pairwise=pair_rows,
                  initial_performance=initial_rows, verification_repair=repair_rows, error_codes=code_rows,
                  per_question=per_question, per_question_wide=list(wide.values()), initial_identity=identity_rows,
                  validation_crosstab=crosstab_rows, integrity=integrity, compatibility=compatibility)
    if extra_tables is not None:
        extra = extra_tables(scored, per_question, golds)
        if set(extra) & set(tables):
            raise ValueError(f'extra tables overwrite standard tables: {sorted(set(extra) & set(tables))}')
        tables.update(extra)
    for name, rows in tables.items():
        pa._write_csv(output / f'{name}.csv', rows)
    with (output / 'per_question.jsonl').open('x', encoding='utf-8') as stream:
        for row in per_question:
            stream.write(encoded(row).decode('utf-8') + '\n')
    meta = dict(answer_sha256=answer_hashes, allow_partial=allow_partial,
        scorer_sha256=hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),
        verification={label: (m['common'].get('verification')) for (label, split), m in manifests.items()
                      if split == 'dev'},
        interpretation=interpretation,
        notes=notes if notes is not None else ['Exploratory dev 40-question study; one question = 2.5%p. Not comparable to MAIN/Eval results.',
               'A*_B0 and P1 are the stored earlier prompt-experiment results (read only).',
               'B0->B1 combines the explanatory-parenthesis parser fix and the currency-omission partial rule; '
               'their separate effects are not identified.',
               'B1->B2 combines several repair-prompt wording changes; single-phrase effects are not identified.',
               'B1->B3: repair may switch plan/direct -> insufficient_evidence only; repair_to_insufficient_dev counts '
               'possible new false refusals, repair_to_insufficient_dev_unans intended refusals.',
               'P1 comparisons use M total cost (initial plan, retrieval, execution, checks, repair, re-execution).',
               'repair_change compares the parsed initial and repair responses (plan events): identical, '
               'unit_only (only the top-level unit differs), plan_or_operand_changed (anything else).',
               'Validation vs official crosstab marks review candidates only.'],
        roots={label: str(path) for label, path in roots.items()})
    (output / 'analysis.json').write_bytes(encoded(dict(meta, tables=tables)))
    return tables


def _paired(name, base_label, other_label, scored, interpretation=INTERPRETATION):
    base, other = scored[base_label], scored[other_label]
    common = sorted(set(base['runs']) & set(other['runs']))
    correct = lambda data, q: data['final'][1][q]['outcome'] in CORRECT
    a = pa._rate(sum(correct(base, q) for q in common), len(common))
    b = pa._rate(sum(correct(other, q) for q in common), len(common))
    flips = Counter(('C' if correct(base, q) else 'W') + '->' + ('C' if correct(other, q) else 'W') for q in common)
    row = dict(comparison=name, interpretation=interpretation.get(name, 'final research goal (P1 vs M)'),
               base=base_label, other=other_label, compared_questions=len(common),
               base_final_accuracy=a, other_final_accuracy=b,
               accuracy_diff_pp=100 * (b - a) if common else None,
               **{f'final_{t}': flips[t] for t in ('C->C', 'C->W', 'W->C', 'W->W')})
    for metric in COMPARE_METRICS:
        pairs = [(base['runs'][q], other['runs'][q]) for q in common
                 if pa._measured(base['runs'][q], metric) and pa._measured(other['runs'][q], metric)]
        base_mean = mean(x['metrics'][metric] for x, _ in pairs) if pairs else None
        other_mean = mean(y['metrics'][metric] for _, y in pairs) if pairs else None
        row.update({f'base_mean_{metric}': base_mean, f'other_mean_{metric}': other_mean,
                    f'paired_{metric}': len(pairs),
                    f'change_{metric}': (other_mean - base_mean) if pairs else None,
                    f'reduction_rate_{metric}': ((base_mean - other_mean) / base_mean)
                    if pairs and base_mean else None})
    return row


def _identity(name, a, b, scored):
    """Per-qid equality of the initial generation/plan/validation between two M labels."""
    left, right = scored[a]['facts'], scored[b]['facts']
    rows, totals = [], Counter()
    fields = (('raw_initial', 'raw_response_equal'), ('initial_plan', 'initial_plan_equal'),
              ('initial_validation', 'initial_validation_equal'), ('initial_issue_codes', 'initial_issue_codes_equal'),
              ('repaired', 'repair_triggered_equal'))
    for qid in sorted(set(left) & set(right)):
        row = dict(comparison=name, base=a, other=b, qid=qid)
        for field, column in fields:
            row[column] = left[qid][field] == right[qid][field]
            totals[column] += row[column]
        rows.append(row)
    rows.append(dict(comparison=name, base=a, other=b, qid='ALL', compared=len(rows), **totals))
    return rows
