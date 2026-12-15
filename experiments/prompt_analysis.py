"""Post-hoc analysis of the initial-plan prompt experiment. CPU only; no model, no inference.

Scores the initial (pre-verification) and final answers of M-A0..A3, and the final answers of P1,
with the unchanged official scorer (scoring/score.py: load_results + score). Answer files are read
only here, after inference, and must match the answer hashes recorded from the team manifests.

Measurement policy: values the run could not measure stay missing (never 0). Cost means exclude
runs with unknown values and report how many runs were measured. P1 comparisons use M's full cost
(initial + repair), never the initial call alone.
"""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from scoring import score as official
from .prompt_experiment import LABELS, SPLITS, check_store, shards, split_files
from .agent_runner import read_questions
from .runner_storage import encoded, merge, read_store

CORRECT = ('correct_tol', 'correct_exact', 'correct_refuse')
NO_CANDIDATE = {'status': 'failed', 'answer': None}
COST_METRICS = ('total_latency', 'llm_latency', 'tool_latency', 'validation_latency', 'llm_calls', 'tool_calls',
                'input_tokens', 'output_tokens', 'max_context_length', 'peak_vram')


# ---------- loading ----------

def load_label(root, label, split, work):
    """Records of one label/split; several shards are merged with the existing merge()."""
    found = shards(root, label, split)
    if not found:
        return None, {}
    if len(found) == 1:
        manifest, _, records = read_store(found[0])
    else:
        target = Path(work) / 'merged' / label / split
        merge([str(p) for p in found], str(target))
        manifest, _, records = read_store(target)
    check_store(manifest, label, split)
    return manifest, records


def load_golds(answer_paths, manifests):
    """{split: path}; each file must match the answer hash every store recorded for that split."""
    golds, hashes = {}, {}
    for split, path in answer_paths.items():
        data = Path(path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        expected = {m['common']['dataset'].get('answer_sha256') for m in manifests.get(split, [])}
        if not expected:
            raise ValueError(f'no store recorded an answer hash for {split}')
        if expected != {digest}:
            raise ValueError(f'{split}: answer file differs from the recorded team manifest hash')
        hashes[split] = digest
        for line in data.decode('utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row['qid'] in golds:
                raise ValueError(f'duplicate answer qid {row["qid"]}')
            golds[row['qid']] = dict(row, split=split)
    return golds, hashes


# ---------- per-run extraction (stored history only; no re-execution) ----------

def _call(event):
    m = event['metrics']
    return dict(input_tokens=m['input_tokens'], output_tokens=m['output_tokens'] if m['model_called'] else None,
                latency=m['llm_latency'], context=m['input_context_length'], model_called=m['model_called'])


def run_summary(run):
    """Initial/repair/final facts of one stored AgentRun dict."""
    history = run['history']
    cut = next((i for i, e in enumerate(history) if e['event'] == 'repair_llm'), len(history))
    before, after = history[:cut], history[cut:]
    initial = next((e for e in before if e['event'] == 'initial_result'), None)
    output_error = next((e for e in before if e['event'] == 'plan_output_error'), None)
    executions = [e for e in before if e['event'] == 'tool' and e['tool'] == 'execute_plan']
    llm = [e for e in history if e['event'] == 'llm']
    validations = [e for e in history if e['event'] == 'automatic_validation']
    first_check = next((e for e in validations if e['repair'] == 0), None)
    recheck = next((e for e in validations if e['repair'] == 1), None)
    repair_cost = next((e for e in history if e['event'] == 'repair_cost'), None)
    if initial is not None:
        kind = initial['response_kind']
        outcome = {'direct': 'direct', 'insufficient_evidence': 'insufficient_evidence'}.get(kind) or (
            'calculated' if initial['execution_status'] == 'ok' else 'calculation_failed')
        initial_result = initial['result']
    else:
        initial_result = dict(NO_CANDIDATE)
        if output_error is not None:
            outcome = output_error['code'] if output_error['code'] in (
                'json_parse_failure', 'schema_validation_failure') else 'output_error:' + output_error['code']
        elif executions:
            outcome = 'calculation_tool_failure'
        else:
            outcome = 'system_or_model_error'
    attempted = bool(executions)
    repaired = cut < len(history)
    repair_calls = [_call(e) for e in llm if e['attempt'] >= 2]
    return dict(
        initial_recorded=initial is not None, initial_result=initial_result, initial_outcome=outcome,
        initial_calc_attempted=attempted, initial_calc_success=attempted and outcome == 'calculated',
        initial_validation=first_check['status'] if first_check else 'not_run',
        initial_issue_codes=[i['code'] for i in first_check['report']['issues']] if first_check else [],
        repaired=repaired,
        repair_output_valid=repaired and any(e['event'] == 'plan' and e.get('repair') == 1 for e in after),
        repair_answer_generated=repaired and run['result']['status'] in ('answered', 'insufficient_evidence'),
        revalidation=recheck['status'] if recheck else ('not_run' if repaired else None),
        revalidation_issue_codes=[i['code'] for i in recheck['report']['issues']] if recheck else [],
        initial_call=_call(llm[0]) if llm else None,
        repair_call=repair_calls[0] if repair_calls else None,
        repair_cost=repair_cost,
    )


# ---------- helpers ----------

def _mean(values):
    values = [v for v in values if v is not None]
    return (mean(values) if values else None), len(values)


def _rate(k, n):
    return k / n if n else None


def _score(output, name, rows, golds, strict):
    """Write {'qid','result'} rows and score them with the official loader/scorer."""
    path = Path(output) / 'scored_inputs' / f'{name}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        for qid in sorted(rows):
            stream.write(encoded({'qid': qid, 'result': rows[qid]}).decode('utf-8') + '\n')

    class Fields:
        qid_field, result_field, status_field, answer_field = 'qid', 'result', 'status', 'answer'
    summary, detail = official.score(golds, official.load_results(str(path), Fields), strict=strict)
    return summary, {d['qid']: d for d in detail}


def _accuracy_by_split(detail, golds):
    out = {}
    for split in SPLITS:
        qids = [q for q, g in golds.items() if g['split'] == split]
        out[split] = _rate(sum(detail[q]['outcome'] in CORRECT for q in qids), len(qids))
    return out


def _write_csv(path, rows):
    if not rows:
        Path(path).write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                          for k, v in row.items()} for row in rows)


# ---------- analysis ----------

def analyze(repo, root, answer_paths, output, *, labels=tuple(LABELS), allow_partial=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    expected_qids = {s: read_questions(split_files(repo, s)[0])[1] for s in SPLITS}
    stores, manifests, integrity, prompts = {}, {}, [], {}
    for label in labels:
        stores[label] = {}
        for split in SPLITS:
            manifest, records = load_label(root, label, split, output)
            condition, _ = LABELS[label]
            dataset = expected_qids[split]
            keys = {(q, condition, 1) for q in dataset['qids']}
            if manifest is not None:
                if manifest['common']['dataset']['sha256'] != dataset['sha256']:
                    raise ValueError(f'{label}/{split}: question file differs from the stored data hash')
                manifests.setdefault(split, []).append(manifest)
                stored_prompt = manifest['common'].get('prompt')
                if label in prompts and prompts[label] != stored_prompt:
                    raise ValueError(f'{label}: dev and dev_unans stores used different prompts')
                prompts[label] = stored_prompt
            extra = set(records) - keys
            if extra:
                raise ValueError(f'{label}/{split}: unexpected executions {sorted(extra)}')
            runs = [r['run'] for r in records.values()]
            integrity.append(dict(label=label, split=split, expected=len(keys), completed=len(records),
                missing=sorted(k[0] for k in keys - records.keys()), shards=len(shards(root, label, split)),
                fingerprint=manifest['fingerprint'] if manifest else None,
                commit=manifest['common']['code']['commit'] if manifest else None,
                prompt_sha256=(manifest['common'].get('prompt') or {}).get('system_prompt_sha256') if manifest else None,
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
    golds, answer_hashes = load_golds(answer_paths, manifests)
    for split in SPLITS:
        if {q for q, g in golds.items() if g['split'] == split} != set(expected_qids[split]['qids']):
            raise ValueError(f'{split}: answer/question ID sets differ')

    strict = not allow_partial
    per_question, scored = [], {}
    for label in labels:
        runs = {q: run for split in SPLITS for q, run in stores[label][split].items()}
        facts = {q: run_summary(run) for q, run in runs.items()} if LABELS[label][1] else {}
        final_summary, final_detail = _score(output, f'{label}_final', {q: r['result'] for q, r in runs.items()},
                                             golds, strict)
        initial_summary = initial_detail = None
        if facts:
            initial_summary, initial_detail = _score(
                output, f'{label}_initial', {q: f['initial_result'] for q, f in facts.items()}, golds, strict)
        scored[label] = dict(runs=runs, facts=facts, final=(final_summary, final_detail),
                             initial=(initial_summary, initial_detail))
        for qid in sorted(golds):
            run, fact = runs.get(qid), facts.get(qid)
            row = dict(qid=qid, split=golds[qid]['split'], type=golds[qid]['type'], label=label,
                       agent=LABELS[label][0], prompt_variant=LABELS[label][1], completed=run is not None,
                       final_status=run['result']['status'] if run else None,
                       final_answer=run['result']['answer'] if run else None,
                       final_unit=run['result']['unit'] if run else None,
                       final_outcome=final_detail[qid]['outcome'],
                       final_correct=final_detail[qid]['outcome'] in CORRECT,
                       termination_reason=run['termination_reason'] if run else None)
            if initial_detail is not None:
                init_correct = initial_detail[qid]['outcome'] in CORRECT
                row.update(initial_recorded=fact['initial_recorded'] if fact else None,
                    initial_status=fact['initial_result']['status'] if fact else None,
                    initial_answer=fact['initial_result']['answer'] if fact else None,
                    initial_unit=fact['initial_result'].get('unit') if fact else None,
                    initial_outcome_kind=fact['initial_outcome'] if fact else None,
                    initial_official=initial_detail[qid]['outcome'], initial_correct=init_correct,
                    transition=('C' if init_correct else 'W') + '->' + ('C' if row['final_correct'] else 'W'),
                    initial_validation=fact['initial_validation'] if fact else None,
                    initial_issue_codes=fact['initial_issue_codes'] if fact else None,
                    repaired=fact['repaired'] if fact else None,
                    revalidation=fact['revalidation'] if fact else None,
                    validation_review_flag=_review_flag(init_correct, fact['initial_validation']) if fact else None)
            if run:
                row.update({'cost_' + m: run['metrics'][m] for m in COST_METRICS})
                if fact:
                    for prefix, call in (('initial_llm_', fact['initial_call']), ('repair_llm_', fact['repair_call'])):
                        for name in ('input_tokens', 'output_tokens', 'latency'):
                            row[prefix + name] = call[name] if call else None
            per_question.append(row)

    initial_rows, repair_rows, final_rows, compare_rows, code_rows, crosstab_rows = [], [], [], [], [], []
    for label in labels:
        data = scored[label]
        runs, facts = data['runs'], data['facts']
        final_summary, final_detail = data['final']
        n = final_summary['n_total']
        final_split = _accuracy_by_split(final_detail, golds)
        statuses = Counter(r['result']['status'] for r in runs.values())
        row = dict(label=label, agent=LABELS[label][0], prompt_variant=LABELS[label][1], n=n, completed=len(runs),
            final_accuracy=final_summary['accuracy_overall'], final_dev_accuracy=final_split['dev'],
            final_dev_unans_accuracy=final_split['dev_unans'], final_false_refusal_rate=final_summary['false_refusal']['rate'],
            final_answered=statuses['answered'], final_insufficient=statuses['insufficient_evidence'],
            final_failed=statuses['failed'], correct_exact_only=final_summary['answerable']['correct_by_exact_match_only'])
        for metric in COST_METRICS:
            value, measured = _mean(r['metrics'][metric] for r in runs.values() if _measured(r, metric))
            row['mean_' + metric] = value
            row['measured_' + metric] = measured
        row['max_peak_vram'] = max((r['metrics']['peak_vram'] for r in runs.values()
                                    if r['metrics']['peak_vram'] is not None), default=None)
        row['callback_mismatches'] = sum(r['callback_counts'].get('matches_engine_and_tools') is False for r in runs.values())
        if facts:
            for prefix, key_name in (('initial_llm_', 'initial_call'),):
                for name in ('input_tokens', 'output_tokens', 'latency'):
                    row['mean_' + prefix + name], row['measured_' + prefix + name] = _mean(
                        (f[key_name] or {}).get(name) for f in facts.values())
        final_rows.append(row)
        for split in SPLITS:
            for termination, count in Counter(r['termination_reason'] for q, r in runs.items()
                                              if golds[q]['split'] == split).items():
                code_rows.append(dict(label=label, split=split, stage='termination_reason', code=termination, count=count))
        if not facts:
            continue
        initial_summary, initial_detail = data['initial']
        init_split = _accuracy_by_split(initial_detail, golds)
        outcomes = Counter(f['initial_outcome'] for f in facts.values())
        init_status = Counter(f['initial_result']['status'] for f in facts.values())
        attempted = sum(f['initial_calc_attempted'] for f in facts.values())
        success = sum(f['initial_calc_success'] for f in facts.values())
        initial_rows.append(dict(label=label, prompt_variant=LABELS[label][1], n=n, completed=len(facts),
            initial_accuracy=initial_summary['accuracy_overall'], initial_dev_accuracy=init_split['dev'],
            initial_dev_unans_accuracy=init_split['dev_unans'],
            initial_false_refusal_rate=initial_summary['false_refusal']['rate'],
            initial_answered=init_status['answered'], initial_insufficient=init_status['insufficient_evidence'],
            initial_failed=init_status['failed'] + (n - len(facts)),
            no_initial_candidate=sum(not f['initial_recorded'] for f in facts.values()),
            json_parse_failures=outcomes['json_parse_failure'], schema_failures=outcomes['schema_validation_failure'],
            other_output_errors=sum(v for k, v in outcomes.items() if k.startswith('output_error:')),
            system_or_model_errors=outcomes['system_or_model_error'],
            direct_lookups=outcomes['direct'], insufficient_responses=outcomes['insufficient_evidence'],
            calc_attempted=attempted, calc_success=success,
            calc_failed=outcomes['calculation_failed'] + outcomes['calculation_tool_failure'],
            calc_success_rate=_rate(success, attempted)))
        for f in facts.values():
            for code in f['initial_issue_codes']:
                code_rows.append(dict(label=label, split=None, stage='initial_validation_issue', code=code, count=1))
            for code in f['revalidation_issue_codes']:
                code_rows.append(dict(label=label, split=None, stage='revalidation_issue', code=code, count=1))
        for outcome, count in outcomes.items():
            code_rows.append(dict(label=label, split=None, stage='initial_outcome', code=outcome, count=count))
        validation = Counter(f['initial_validation'] for f in facts.values())
        repaired = [q for q, f in facts.items() if f['repaired']]
        revalidation = Counter(facts[q]['revalidation'] for q in repaired)
        transitions = Counter(r['transition'] for r in per_question if r['label'] == label and r['completed'])
        rep_transitions = Counter(r['transition'] for r in per_question if r['label'] == label and r.get('repaired'))
        initial_correct = sum(initial_detail[q]['outcome'] in CORRECT for q in golds)
        final_correct = sum(final_detail[q]['outcome'] in CORRECT for q in golds)
        costs = [facts[q]['repair_cost'] for q in repaired if facts[q]['repair_cost']]
        repair_row = dict(label=label, prompt_variant=LABELS[label][1], n=n,
            initial_validation_passed=validation['passed'], initial_validation_partial=validation['partial'],
            initial_validation_failed=validation['failed'], initial_validation_not_run=validation['not_run'],
            repairs=len(repaired), repair_rate=_rate(len(repaired), len(facts)),
            repair_output_valid=sum(facts[q]['repair_output_valid'] for q in repaired),
            repair_answer_generated=sum(facts[q]['repair_answer_generated'] for q in repaired),
            revalidation_passed=revalidation['passed'], revalidation_partial=revalidation['partial'],
            revalidation_failed=revalidation['failed'], revalidation_not_run=revalidation['not_run'],
            initial_accuracy=_rate(initial_correct, n), final_accuracy=_rate(final_correct, n),
            accuracy_change_pp=100 * (final_correct - initial_correct) / n if n else None)
        for scope, counter in (('all', transitions), ('repaired', rep_transitions)):
            for t in ('W->C', 'C->W', 'C->C', 'W->W'):
                repair_row[f'{scope}_{t}'] = counter[t]
        for name in ('input_tokens', 'output_tokens', 'llm_latency', 'elapsed'):
            repair_row['mean_repair_' + name], repair_row['measured_repair_' + name] = _mean(
                c.get(name) for c in costs)
        repair_row['repair_output_tokens_unknown'] = sum(c.get('output_tokens_unknown', 0) for c in costs)
        repair_rows.append(repair_row)
        for stage, status_key, correct_key in (('initial', 'initial_validation', 'initial_correct'),
                                               ('post_repair', 'revalidation', 'final_correct')):
            table = Counter((r[status_key], r[correct_key]) for r in per_question
                            if r['label'] == label and r['completed'] and r.get(status_key) is not None)
            for (status_value, correct), count in sorted(table.items(), key=str):
                crosstab_rows.append(dict(label=label, stage=stage, validation=status_value,
                                          official_correct=correct, count=count))

    if 'P1' in scored:
        base = scored['P1']
        for label in labels:
            if label == 'P1':
                continue
            other = scored[label]
            common = sorted(set(base['runs']) & set(other['runs']))
            p1_acc = _rate(sum(base['final'][1][q]['outcome'] in CORRECT for q in common), len(common))
            m_acc = _rate(sum(other['final'][1][q]['outcome'] in CORRECT for q in common), len(common))
            row = dict(label=label, compared_questions=len(common), p1_accuracy=p1_acc, m_accuracy=m_acc,
                       accuracy_diff_pp=100 * (m_acc - p1_acc) if common else None)
            for metric in ('total_latency', 'input_tokens', 'output_tokens', 'llm_calls', 'peak_vram'):
                pairs = [(base['runs'][q], other['runs'][q]) for q in common
                         if _measured(base['runs'][q], metric) and _measured(other['runs'][q], metric)]
                p1_mean = mean(a['metrics'][metric] for a, _ in pairs) if pairs else None
                m_mean = mean(b['metrics'][metric] for _, b in pairs) if pairs else None
                row.update({f'p1_mean_{metric}': p1_mean, f'm_mean_{metric}': m_mean, f'paired_{metric}': len(pairs),
                            f'change_{metric}': (m_mean - p1_mean) if pairs else None,
                            f'reduction_rate_{metric}': ((p1_mean - m_mean) / p1_mean) if pairs and p1_mean else None})
            compare_rows.append(row)

    codes = Counter()
    for row in code_rows:
        codes[(row['label'], row['split'], row['stage'], row['code'])] += row['count']
    code_rows = [dict(label=k[0], split=k[1], stage=k[2], code=k[3], count=v) for k, v in sorted(codes.items(), key=str)]
    wide = {}
    for row in per_question:
        item = wide.setdefault(row['qid'], dict(qid=row['qid'], split=row['split'], type=row['type']))
        item[f"{row['label']}_final_correct"] = row['final_correct'] if row['completed'] else None
        if 'initial_correct' in row:
            item[f"{row['label']}_initial_correct"] = row['initial_correct'] if row['completed'] else None
            item[f"{row['label']}_transition"] = row['transition'] if row['completed'] else None

    tables = dict(initial_performance=initial_rows, verification_repair=repair_rows, final_efficiency=final_rows,
                  vs_p1=compare_rows, per_question=per_question, per_question_wide=list(wide.values()),
                  error_codes=code_rows, validation_crosstab=crosstab_rows, integrity=integrity)
    for name, rows in tables.items():
        _write_csv(output / f'{name}.csv', rows)
    with (output / 'per_question.jsonl').open('x', encoding='utf-8') as stream:
        for row in per_question:
            stream.write(encoded(row).decode('utf-8') + '\n')
    meta = dict(answer_sha256=answer_hashes, allow_partial=allow_partial,
        scorer_sha256=hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),
        prompts=prompts,
        notes=['Exploratory dev 40-question study; one question = 2.5%p. Not comparable to MAIN/Eval results.',
               'Initial result = M candidate before verification/repair; no candidate counts as failed.',
               'Calculation success rate denominator = runs that attempted the initial execute_plan.',
               'Validation vs official crosstab marks review candidates only, not confirmed false positives/negatives.',
               'P1 comparison uses M total cost including repair.',
               'M repair keeps the initial conversation, so repair inputs differ by prompt variant.'])
    (output / 'analysis.json').write_bytes(encoded(dict(meta, tables=tables)))
    return tables


def _measured(run, metric):
    value = run['metrics'][metric]
    if value is None:
        return False
    coverage = run['coverage']
    if metric == 'input_tokens' and coverage.get('input_tokens_unknown', 0):
        return False
    if metric == 'output_tokens' and coverage.get('output_tokens_unknown', 0):
        return False
    return True


def _review_flag(correct, validation):
    if validation == 'failed' and correct:
        return 'review:correct_but_failed_validation'
    if validation == 'passed' and not correct:
        return 'review:wrong_but_passed_validation'
    return None
