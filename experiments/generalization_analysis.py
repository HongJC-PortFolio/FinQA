"""CPU analysis of the generalization_v1 follow-up (P1, A0_B0, A1_B9 x 200). No model, no inference.

Reads the stores written by experiments/generalization_experiment.py (merging shards with the
existing runner_storage.merge), checks completeness and integrity, and scores the final answers of
every label and the initial (pre-verification) candidates of A0_B0 / A1_B9 with the unchanged
official scorer (scoring/score.py through prompt_analysis._score). The answer file is read only
here, after inference, and must match the answer hash every store recorded from the frozen manifest.

Cumulative steps 50/100/150/200 are aggregates of the same 600 runs (blocks 1..k), never reruns.
The primary comparison is A1_B9 vs A0_B0 on all 200 questions; every other comparison and step is
a pre-specified secondary analysis. Values a run could not measure stay missing (never 0).
"""

from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path
import random
from statistics import mean, median

from scoring import score as official
from . import generalization_experiment as ge
from .prompt_analysis import CORRECT, _measured, _score, _write_csv, run_summary
from .runner_storage import digest, encoded, merge, read_store

STEPS = (50, 100, 150, 200)
COMPARISONS = (('A1_B9', 'A0_B0'), ('A1_B9', 'P1'), ('A0_B0', 'P1'))   # priority order
PRIMARY = ('A1_B9', 'A0_B0', 200)
M_LABELS = tuple(l for l, (c, _, _) in ge.LABELS.items() if c == 'M')
SCALE_CODE = 'scale_conversion_missing'
NOTES = [
    'Separate post-hoc generalization study on 200 new FinQA dev questions; not the official 92 x 5 x 3 study.',
    'Primary analysis: A1_B9 vs A0_B0 on 200 questions. All other comparisons and cumulative steps are '
    'pre-specified secondary analyses. Cumulative steps 50/100/150 are nested subsets of the same runs, '
    'not independent experiments.',
    'The initial result is the M candidate before verification/repair inside the M run; it is not an '
    'independent P1+A measurement.',
    'A0_B0 vs A1_B9 changes both the initial prompt (A0->A1) and the verifier/repair (B0->B9); the '
    'difference is not the effect of strategy B alone.',
    'Official correctness is numeric (scorer tolerance); it does not establish that the plan was '
    'semantically valid. A verifier miss on a wrong answer is not necessarily a semantic error.',
    'Reliability (fewer accepted wrong answers) and accuracy are reported separately.',
    'The dataset has no unanswerable questions: no claim is made about insufficient-evidence detection; '
    'insufficient_evidence here is a refusal of an answerable question.',
    'Subset analysis draws stratified subsets (equal single/multi) of the 200 without replacement; it '
    'describes small-sample variability and does not resample the full 200.',
]


# ---------------------------------------------------------------- loading


def load_label(root, label, work, dataset):
    """Records {qid: record} of one label; several shards are merged with the existing merge()."""
    found = ge.shards(root, label)
    if not found:
        return None, {}
    for shard in found:   # Each shard: locks, temp files, checksums, condition/data/schedule.
        ge.check_store(read_store(shard)[0], label, dataset=dataset)
    if len(found) == 1:
        manifest, _, records = read_store(found[0])
    else:
        target = Path(work) / 'merged' / label
        merge([str(p) for p in found], str(target))
        manifest, _, records = read_store(target)
    condition = ge.LABELS[label][0]
    by_qid = {}
    for (qid, cond, rep), record in records.items():
        if cond != condition or rep != 1 or record.get('label', label) != label:
            raise ValueError(f'{label}: unexpected execution {(qid, cond, rep)}')
        by_qid[qid] = record
    return manifest, by_qid


def load_golds(path, dataset, manifests):
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    recorded = {m['common']['dataset']['answer_sha256'] for m in manifests}
    if sha != dataset['answer_sha256'] or recorded - {sha}:
        raise ValueError('answer file differs from the frozen manifest / recorded answer hash')
    golds = {}
    for line in data.decode('utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            if row['qid'] in golds:
                raise ValueError(f'duplicate answer qid {row["qid"]}')
            golds[row['qid']] = row
    if set(golds) != set(dataset['qids']):
        raise ValueError('answer/question ID sets differ')
    if {g['type'] for g in golds.values()} - {'single', 'multi'}:
        raise ValueError('generalization_v1 must contain only single/multi questions')
    return golds, sha


# ---------------------------------------------------------------- per-run facts (stored history only)


def log_facts(run):
    """Initial / repair log coverage of one M run. Nothing missing is regenerated."""
    history = run['history']
    cut = next((i for i, e in enumerate(history) if e['event'] == 'repair_llm'), len(history))
    before, after = history[:cut], history[cut:]
    first_llm = next((e for e in before if e['event'] == 'llm'), None)
    plan = next((e for e in before if e['event'] == 'plan' and e.get('repair') == 0), None)
    output_error = next((e for e in before if e['event'] == 'plan_output_error'), None)
    executions = [e for e in before if e['event'] == 'tool' and e['tool'] == 'execute_plan']
    validation = next((e for e in history if e['event'] == 'automatic_validation' and e['repair'] == 0), None)
    repair_llm = next((e for e in after if e['event'] == 'repair_llm'), None)
    repair_plan = next((e for e in after if e['event'] == 'plan' and e.get('repair') == 1), None)
    repair_executions = [e for e in after if e['event'] == 'tool' and e['tool'] == 'execute_plan']
    revalidation = next((e for e in after if e['event'] == 'automatic_validation' and e['repair'] == 1), None)
    repair_cost = next((e for e in after if e['event'] == 'repair_cost'), None)
    initial = next((e for e in before if e['event'] == 'initial_result'), None)
    return dict(
        initial_raw_response=first_llm is not None and first_llm.get('raw_response') is not None,
        initial_plan=plan is not None, initial_output_error=output_error is not None,
        initial_evidence=isinstance(run.get('provided_evidence_ids'), list) and bool(run['provided_evidence_ids']),
        initial_execution=bool(executions), initial_candidate=initial is not None,
        initial_validation_logged=validation is not None,
        initial_cost=first_llm is not None and first_llm.get('metrics') is not None,
        repaired=repair_llm is not None,
        repair_cause_logged=repair_llm is not None and isinstance(repair_llm.get('issues'), list),
        repair_plan=repair_plan is not None,
        repair_output_error=any(e['event'] in ('repair_output_error', 'plan_output_error') for e in after),
        repair_execution=bool(repair_executions), revalidation_logged=revalidation is not None,
        repair_cost_logged=repair_cost is not None,
        # No initial candidate and no recorded reason (output error, failed execution, model/system error):
        # the initial stage cannot be reconstructed from the log. A repaired run must carry cause and cost.
        initial_unrecoverable=initial is None and output_error is None and not executions and not any(
            e['event'] == 'system_error' for e in before) and not (first_llm and first_llm.get('error')),
        repair_unrecoverable=repair_llm is not None and (repair_cost is None or not isinstance(repair_llm.get('issues'), list)),
    )


# ---------------------------------------------------------------- statistics


def wilson(k, n):
    interval = official.wilson(k, n)
    return (None, None) if interval is None else interval


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def seeded(seed, *tag):
    return random.Random(int(digest([seed, *tag])[:16], 16))


def stratified_bootstrap(a, b, strata, *, draws, seed, tag):
    """95% percentile CI of mean(a) - mean(b), resampling paired questions within each stratum."""
    rng = seeded(seed, 'bootstrap', *tag)
    groups = [[i for i, s in enumerate(strata) if s == name] for name in sorted(set(strata))]
    n = len(a)
    diffs = []
    for _ in range(draws):
        total = 0
        for group in groups:
            for _ in range(len(group)):
                i = group[rng.randrange(len(group))]
                total += a[i] - b[i]
        diffs.append(total / n)
    return quantile(diffs, 0.025), quantile(diffs, 0.975)


# ---------------------------------------------------------------- tables


def _mean_measured(runs, metric):
    values = [r['metrics'][metric] for r in runs if _measured(r, metric)]
    return (mean(values) if values else None), len(values)


def _change_pct(new, old):
    return None if new is None or old in (None, 0) else 100 * (new - old) / old


def condition_row(label, step, qids, runs, final, golds, facts):
    present = [runs[q] for q in qids if q in runs]
    correct = [q for q in qids if final[q]['outcome'] in CORRECT]
    status = Counter(runs[q]['result']['status'] if q in runs else 'missing' for q in qids)
    n = len(qids)
    row = dict(label=label, step=step, n=n, completed=len(present), correct=len(correct),
               accuracy=len(correct) / n if n else None)
    row['accuracy_ci_low'], row['accuracy_ci_high'] = wilson(len(correct), n)
    for kind in ('single', 'multi'):
        part = [q for q in qids if golds[q]['type'] == kind]
        k = sum(final[q]['outcome'] in CORRECT for q in part)
        row[f'{kind}_n'], row[f'{kind}_accuracy'] = len(part), (k / len(part) if part else None)
    for name in ('answered', 'failed', 'insufficient_evidence'):
        row[f'{name}_rate'] = status[name] / n if n else None
    row['missing'] = status['missing']
    # Every question is answerable: an insufficient_evidence result is a refusal of an answerable question.
    row['answerable_refusal_rate'] = row['insufficient_evidence_rate']
    latencies = [r['metrics']['total_latency'] for r in present if _measured(r, 'total_latency')]
    row.update(latency_mean=mean(latencies) if latencies else None,
               latency_median=median(latencies) if latencies else None,
               latency_p95=quantile(latencies, 0.95), latency_measured=len(latencies))
    for metric in ('llm_calls', 'tool_calls', 'input_tokens', 'output_tokens'):
        row[f'{metric}_mean'], row[f'{metric}_measured'] = _mean_measured(present, metric)
    for metric in ('input_tokens', 'output_tokens'):
        values = [r['metrics'][metric] for r in present if _measured(r, metric)]
        row[f'{metric}_total'] = sum(values) if len(values) == len(present) and present else None
    vram = [r['metrics']['peak_vram'] for r in present if r['metrics']['peak_vram'] is not None]
    context = [r['metrics']['max_context_length'] for r in present if r['metrics']['max_context_length'] is not None]
    row.update(peak_vram_max=max(vram) if vram else None, peak_vram_mean=mean(vram) if vram else None,
               peak_vram_measured=len(vram), max_context_max=max(context) if context else None,
               max_context_measured=len(context))
    row['repair_rate'] = (sum(facts[q]['repaired'] for q in qids if q in facts) / len(present)
                          if facts and present else None)
    row['callback_matches'] = sum(r['callback_counts'].get('matches_engine_and_tools') is True for r in present)
    row['callback_mismatches'] = sum(r['callback_counts'].get('matches_engine_and_tools') is False for r in present)
    row['measurement_complete'] = sum(r['coverage'].get('calls_complete', False)
                                      and not r['coverage'].get('input_tokens_unknown', 0)
                                      and not r['coverage'].get('output_tokens_unknown', 0) for r in present)
    row['measurement_coverage'] = row['measurement_complete'] / len(present) if present else None
    return row


def comparison_row(a, b, step, qids, scored, golds, *, draws, seed):
    paired = [q for q in qids if q in scored[a]['runs'] and q in scored[b]['runs']]
    ca = [int(scored[a]['final'][q]['outcome'] in CORRECT) for q in paired]
    cb = [int(scored[b]['final'][q]['outcome'] in CORRECT) for q in paired]
    w_to_c = sum(x and not y for x, y in zip(ca, cb))   # b wrong -> a correct
    c_to_w = sum(y and not x for x, y in zip(ca, cb))
    n = len(paired)
    row = dict(a=a, b=b, step=step, primary=(a, b, step) == PRIMARY, paired=n,
               accuracy_a=sum(ca) / n if n else None, accuracy_b=sum(cb) / n if n else None)
    row['diff_pp'] = 100 * (row['accuracy_a'] - row['accuracy_b']) if n else None
    row.update(w_to_c=w_to_c, c_to_w=c_to_w, both_correct=sum(x and y for x, y in zip(ca, cb)),
               both_wrong=sum(not x and not y for x, y in zip(ca, cb)), mcnemar_p=mcnemar_exact(w_to_c, c_to_w))
    low, high = stratified_bootstrap(ca, cb, [golds[q]['type'] for q in paired], draws=draws, seed=seed,
                                     tag=(a, b, step)) if n else (None, None)
    row['diff_ci_low_pp'] = None if low is None else 100 * low
    row['diff_ci_high_pp'] = None if high is None else 100 * high
    for metric in ('total_latency', 'llm_calls', 'tool_calls', 'peak_vram', 'max_context_length'):
        pairs = [(scored[a]['runs'][q], scored[b]['runs'][q]) for q in paired
                 if _measured(scored[a]['runs'][q], metric) and _measured(scored[b]['runs'][q], metric)]
        ma = mean(x['metrics'][metric] for x, _ in pairs) if pairs else None
        mb = mean(y['metrics'][metric] for _, y in pairs) if pairs else None
        row.update({f'{metric}_a': ma, f'{metric}_b': mb, f'{metric}_paired': len(pairs),
                    f'{metric}_change_pct': _change_pct(ma, mb)})
    tokens = [(scored[a]['runs'][q], scored[b]['runs'][q]) for q in paired
              if all(_measured(r, m) for r in (scored[a]['runs'][q], scored[b]['runs'][q])
                     for m in ('input_tokens', 'output_tokens'))]
    total = lambda r: r['metrics']['input_tokens'] + r['metrics']['output_tokens']
    ta = mean(total(x) for x, _ in tokens) if tokens else None
    tb = mean(total(y) for _, y in tokens) if tokens else None
    row.update(tokens_a=ta, tokens_b=tb, tokens_paired=len(tokens), tokens_change_pct=_change_pct(ta, tb))
    return row


def _rate(k, n):
    return k / n if n else None


def strategy_b_row(label, step, qids, data):
    runs, facts, logs = data['runs'], data['facts'], data['logs']
    final, initial = data['final'], data['initial']
    present = [q for q in qids if q in runs]
    init_ok = {q: initial[q]['outcome'] in CORRECT for q in present}
    final_ok = {q: final[q]['outcome'] in CORRECT for q in present}
    row = dict(label=label, step=step, n=len(qids), completed=len(present),
               initial_correct=sum(init_ok.values()), final_correct=sum(final_ok.values()))
    for t, (x, y) in {'C->C': (1, 1), 'C->W': (1, 0), 'W->C': (0, 1), 'W->W': (0, 0)}.items():
        row[t] = sum(init_ok[q] == bool(x) and final_ok[q] == bool(y) for q in present)
    no_candidate = [q for q in present if not facts[q]['initial_recorded']]
    row['no_initial_candidate'] = len(no_candidate)
    row['initial_log_unrecoverable'] = sum(logs[q]['initial_unrecoverable'] for q in present)
    checked = [q for q in present if facts[q]['initial_validation'] != 'not_run']
    flagged = [q for q in checked if facts[q]['initial_validation'] == 'failed']   # failed -> one repair
    wrong = [q for q in checked if not init_ok[q]]
    right = [q for q in checked if init_ok[q]]
    row.update(validated=len(checked), flagged=len(flagged),
               flag_precision=_rate(sum(not init_ok[q] for q in flagged), len(flagged)),
               flag_precision_denominator=len(flagged),
               detection_rate=_rate(sum(q in flagged for q in wrong), len(wrong)), detection_denominator=len(wrong),
               false_alarm_rate=_rate(sum(q in flagged for q in right), len(right)), false_alarm_denominator=len(right))
    accepted = [q for q in present if runs[q]['result']['status'] == 'answered']
    row.update(accepted=len(accepted), accepted_wrong=sum(not final_ok[q] for q in accepted),
               accepted_wrong_rate=_rate(sum(not final_ok[q] for q in accepted), len(accepted)))
    repaired = [q for q in present if facts[q]['repaired']]
    rep_wrong = [q for q in repaired if not init_ok[q]]
    rep_right = [q for q in repaired if init_ok[q]]
    row.update(repairs=len(repaired), repair_rate=_rate(len(repaired), len(present)),
               repair_success=sum(final_ok[q] for q in rep_wrong), repair_success_denominator=len(rep_wrong),
               repair_success_rate=_rate(sum(final_ok[q] for q in rep_wrong), len(rep_wrong)),
               repair_damage=sum(not final_ok[q] for q in rep_right), repair_damage_denominator=len(rep_right),
               repair_damage_rate=_rate(sum(not final_ok[q] for q in rep_right), len(rep_right)),
               repair_log_unrecoverable=sum(logs[q]['repair_unrecoverable'] for q in repaired))
    costs = [facts[q]['repair_cost'] for q in repaired if facts[q]['repair_cost']]
    for name in ('llm_calls', 'tool_calls', 'input_tokens', 'output_tokens', 'llm_latency', 'elapsed'):
        values = [c[name] for c in costs if c.get(name) is not None
                  and not (name == 'output_tokens' and c.get('output_tokens_unknown'))]
        row[f'repair_{name}_mean'] = mean(values) if values else None
        row[f'repair_{name}_total'] = sum(values) if values else None
        row[f'repair_{name}_measured'] = len(values)
    for stage, key_name, pool in (('initial', 'initial_validation', present), ('revalidation', 'revalidation', repaired)):
        counts = Counter(facts[q][key_name] for q in pool)
        for value in ('passed', 'partial', 'failed', 'not_run'):
            row[f'{stage}_{value}'] = counts[value]
    scale = [q for q in present if SCALE_CODE in facts[q]['initial_issue_codes']]
    row.update(scale_flagged=len(scale), scale_initial_correct=sum(init_ok[q] for q in scale),
               scale_repaired=sum(facts[q]['repaired'] for q in scale),
               scale_revalidation_passed=sum(facts[q]['revalidation'] == 'passed' for q in scale),
               scale_revalidation_partial=sum(facts[q]['revalidation'] == 'partial' for q in scale),
               scale_revalidation_failed=sum(facts[q]['revalidation'] == 'failed' for q in scale),
               scale_final_correct=sum(final_ok[q] for q in scale),
               scale_check_enabled=(ge.LABELS[label][2] in ('B8', 'B9')))
    return row


def subset_analysis(scored, golds, labels, *, sizes=(50, 100, 150), draws=1000, seed=42):
    """Stratified subsets of the 200 (half single, half multi) without replacement; same draws for all labels."""
    singles = sorted(q for q, g in golds.items() if g['type'] == 'single')
    multis = sorted(q for q, g in golds.items() if g['type'] == 'multi')
    correct = {l: {q: scored[l]['final'][q]['outcome'] in CORRECT for q in golds} for l in labels}
    rows, summary = [], []
    for size in sizes:
        rng = seeded(seed, 'subset', size)
        values = []
        for draw in range(draws):
            qids = rng.sample(singles, size // 2) + rng.sample(multis, size // 2)
            row = dict(size=size, draw=draw, subset_sha256=digest(sorted(qids))[:16],
                       **{f'accuracy_{l}': sum(correct[l][q] for q in qids) / size for l in labels})
            for a, b in COMPARISONS:
                if a in labels and b in labels:
                    row[f'diff_pp_{a}_vs_{b}'] = 100 * (row[f'accuracy_{a}'] - row[f'accuracy_{b}'])
            values.append(row)
        rows += values
        for name in [k for k in values[0] if k.startswith(('accuracy_', 'diff_pp_'))]:
            series = [v[name] for v in values]
            item = dict(size=size, metric=name, draws=draws, mean=mean(series),
                        sd=(sum((x - mean(series)) ** 2 for x in series) / (len(series) - 1)) ** 0.5,
                        p2_5=quantile(series, 0.025), p50=quantile(series, 0.5), p97_5=quantile(series, 0.975))
            if name.startswith('diff_pp_'):
                item.update(share_positive=sum(x > 0 for x in series) / draws,
                            share_zero=sum(x == 0 for x in series) / draws,
                            share_negative=sum(x < 0 for x in series) / draws)
            summary.append(item)
    return rows, summary


# ---------------------------------------------------------------- analysis


def analyze(repo, root, answers_path, output, *, allow_partial=False, seed=42, bootstrap_draws=10000,
            subset_draws=1000):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _, dataset = ge.load_dataset(repo)
    blocks = {q: int(b) for b, qids in dataset['blocks'].items() for q in qids}
    steps = {step: [q for b in range(1, step // ge.BLOCK_SIZE + 1) for q in dataset['blocks'][str(b)]]
             for step in STEPS}
    labels = tuple(ge.LABELS)
    stores, manifests, integrity = {}, [], []
    for label in labels:
        manifest, records = load_label(root, label, output, dataset)
        if manifest is not None:
            manifests.append(manifest)
        runs = [r['run'] for r in records.values()]
        missing = sorted(set(dataset['qids']) - set(records))
        extra = sorted(set(records) - set(dataset['qids']))
        if extra:
            raise ValueError(f'{label}: unexpected questions {extra[:5]}')
        integrity.append(dict(label=label, expected=dataset['count'], completed=len(records), missing=len(missing),
            missing_qids=missing, shards=len(ge.shards(root, label)),
            sessions=len({r['session_id'] for r in records.values()}),
            fingerprint=manifest['fingerprint'] if manifest else None,
            commit=manifest['common']['code']['commit'] if manifest else None,
            model_revision=manifest['common']['engine'].get('model_revision') if manifest else None,
            prompt_sha256=(manifest['common'].get('prompt') or {}).get('system_prompt_sha256') if manifest else None,
            verification_sha256=digest(manifest['common']['verification']) if manifest and 'verification' in manifest['common'] else None,
            callback_mismatches=sum(r['callback_counts'].get('matches_engine_and_tools') is False for r in runs),
            incomplete_measurements=sum(not r['coverage'].get('calls_complete', False)
                or r['coverage'].get('input_tokens_unknown', 0) > 0
                or r['coverage'].get('output_tokens_unknown', 0) > 0 for r in runs),
            vram_measured=sum(r['metrics']['peak_vram'] is not None for r in runs)))
        stores[label] = {q: r['run'] for q, r in records.items()}
    incomplete = [r for r in integrity if r['missing']]
    if incomplete and not allow_partial:
        raise ValueError('missing executions: ' + '; '.join(f"{r['label']}={r['missing']}" for r in incomplete))
    if not manifests:
        raise ValueError('no stores found')
    commits = {(m['common']['code']['commit'], m['common']['code']['source_sha256']) for m in manifests}
    if len(commits) != 1:
        raise ValueError(f'labels were produced by different code: {sorted(commits)}')
    golds, answer_sha = load_golds(answers_path, dataset, manifests)

    strict = not allow_partial
    scored = {}
    for label in labels:
        runs = stores[label]
        _, final = _score(output, f'{label}_final', {q: r['result'] for q, r in runs.items()}, golds, strict)
        data = dict(runs=runs, final=final, facts={}, logs={}, initial=None)
        if label in M_LABELS:
            data['facts'] = {q: run_summary(r) for q, r in runs.items()}
            data['logs'] = {q: log_facts(r) for q, r in runs.items()}
            _, data['initial'] = _score(output, f'{label}_initial',
                                        {q: f['initial_result'] for q, f in data['facts'].items()}, golds, strict)
        scored[label] = data

    per_question, repair_log = [], []
    for label in labels:
        data = scored[label]
        for qid in dataset['qids']:
            run, fact = data['runs'].get(qid), data['facts'].get(qid)
            row = dict(qid=qid, block=blocks[qid], type=golds[qid]['type'], label=label, completed=run is not None,
                       final_status=run['result']['status'] if run else None,
                       final_answer=run['result']['answer'] if run else None,
                       final_unit=run['result']['unit'] if run else None,
                       final_outcome=data['final'][qid]['outcome'],
                       final_correct=data['final'][qid]['outcome'] in CORRECT,
                       termination_reason=run['termination_reason'] if run else None)
            if run:
                row.update({m: run['metrics'][m] for m in ('total_latency', 'llm_calls', 'tool_calls', 'input_tokens',
                                                           'output_tokens', 'max_context_length', 'peak_vram')})
                row['callback_match'] = run['callback_counts'].get('matches_engine_and_tools')
            if fact:
                init_correct = data['initial'][qid]['outcome'] in CORRECT
                row.update(initial_recorded=fact['initial_recorded'], initial_status=fact['initial_result']['status'],
                    initial_answer=fact['initial_result']['answer'], initial_outcome_kind=fact['initial_outcome'],
                    initial_official=data['initial'][qid]['outcome'], initial_correct=init_correct,
                    transition=('C' if init_correct else 'W') + '->' + ('C' if row['final_correct'] else 'W'),
                    initial_validation=fact['initial_validation'], initial_issue_codes=fact['initial_issue_codes'],
                    scale_flagged=SCALE_CODE in fact['initial_issue_codes'], repaired=fact['repaired'],
                    repair_output_valid=fact['repair_output_valid'], revalidation=fact['revalidation'],
                    revalidation_issue_codes=fact['revalidation_issue_codes'],
                    **{'log_' + k: v for k, v in data['logs'][qid].items()})
                for prefix, call in (('initial_llm_', fact['initial_call']), ('repair_llm_', fact['repair_call'])):
                    for name in ('input_tokens', 'output_tokens', 'latency'):
                        row[prefix + name] = call[name] if call else None
                if fact['repaired']:
                    cost = fact['repair_cost'] or {}
                    repair_log.append(dict(label=label, qid=qid, block=blocks[qid], type=golds[qid]['type'],
                        cause_codes=fact['initial_issue_codes'], scale_flagged=row['scale_flagged'],
                        initial_kind=fact['initial_outcome'], initial_correct=init_correct,
                        repair_plan=data['logs'][qid]['repair_plan'], repair_execution=data['logs'][qid]['repair_execution'],
                        repair_output_valid=fact['repair_output_valid'], revalidation=fact['revalidation'],
                        revalidation_issue_codes=fact['revalidation_issue_codes'],
                        accepted=run['result']['status'] == 'answered', final_status=run['result']['status'],
                        final_correct=row['final_correct'], transition=row['transition'],
                        **{f'repair_{k}': cost.get(k) for k in ('llm_calls', 'tool_calls', 'input_tokens',
                                                                'output_tokens', 'output_tokens_unknown',
                                                                'llm_latency', 'elapsed')},
                        cost_logged=fact['repair_cost'] is not None))
            per_question.append(row)

    condition_rows = [condition_row(l, s, steps[s], scored[l]['runs'], scored[l]['final'], golds, scored[l]['facts'])
                      for l in labels for s in STEPS]
    for row in condition_rows:   # The 200-question accuracy must equal the official summary.
        if row['step'] == 200 and not allow_partial:
            summary, _ = official.score(golds, {q: (r['result']['status'], r['result']['answer'])
                                                for q, r in scored[row['label']]['runs'].items()}, strict=True)
            if abs(summary['accuracy_overall'] - row['accuracy']) > 1e-12:
                raise ValueError(f"{row['label']}: accuracy differs from the official summary")
    comparison_rows = [comparison_row(a, b, s, steps[s], scored, golds, draws=bootstrap_draws, seed=seed)
                       for a, b in COMPARISONS for s in STEPS]
    strategy_rows = [strategy_b_row(l, s, steps[s], scored[l]) for l in M_LABELS for s in STEPS]
    coverage_rows = []
    for label in M_LABELS:
        logs = scored[label]['logs']
        repaired = [q for q, f in logs.items() if f['repaired']]
        row = dict(label=label, runs=len(logs), repaired=len(repaired))
        for name in ('initial_raw_response', 'initial_plan', 'initial_output_error', 'initial_evidence',
                     'initial_execution', 'initial_candidate', 'initial_validation_logged', 'initial_cost',
                     'initial_unrecoverable'):
            row[name] = sum(f[name] for f in logs.values())
        for name in ('repair_cause_logged', 'repair_plan', 'repair_output_error', 'repair_execution',
                     'revalidation_logged', 'repair_cost_logged', 'repair_unrecoverable'):
            row[name] = sum(logs[q][name] for q in repaired)
        coverage_rows.append(row)
    code_counts = Counter()
    for row in per_question:
        if row['label'] in M_LABELS and row['completed']:
            for code in row['initial_issue_codes']:
                code_counts[(row['label'], 'initial_validation_issue', code)] += 1
            for code in row['revalidation_issue_codes']:
                code_counts[(row['label'], 'revalidation_issue', code)] += 1
        if row['completed']:
            code_counts[(row['label'], 'termination_reason', row['termination_reason'])] += 1
    code_rows = [dict(label=k[0], stage=k[1], code=k[2], count=v) for k, v in sorted(code_counts.items(), key=str)]
    subset_rows, subset_summary = ([], []) if allow_partial and incomplete else subset_analysis(
        scored, golds, labels, draws=subset_draws, seed=seed)
    wide = {}
    for row in per_question:
        item = wide.setdefault(row['qid'], dict(qid=row['qid'], block=row['block'], type=row['type']))
        item[f"{row['label']}_final_correct"] = row['final_correct'] if row['completed'] else None
        if 'initial_correct' in row:
            item[f"{row['label']}_initial_correct"] = row['initial_correct']
            item[f"{row['label']}_transition"] = row['transition']

    tables = dict(integrity=integrity, condition_summary=condition_rows, comparisons=comparison_rows,
                  strategy_b=strategy_rows, log_coverage=coverage_rows, repair_log=repair_log,
                  per_question=per_question, per_question_wide=list(wide.values()), issue_codes=code_rows,
                  subset_summary=subset_summary, subset_draws=subset_rows)
    for name, rows in tables.items():
        _write_csv(output / f'{name}.csv', rows)
    meta = dict(dataset=dict(name=dataset['name'], sha256=dataset['sha256'], blocks_sha256=dataset['blocks_sha256'],
                             manifest_sha256=dataset['manifest_sha256']),
                answer_sha256=answer_sha, allow_partial=allow_partial, seed=seed, bootstrap_draws=bootstrap_draws,
                subset_draws=subset_draws, primary=dict(a=PRIMARY[0], b=PRIMARY[1], step=PRIMARY[2]),
                comparisons=[list(c) for c in COMPARISONS], steps=list(STEPS),
                scorer_sha256=hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),
                code=dict(commit=manifests[0]['common']['code']['commit'],
                          source_sha256=manifests[0]['common']['code']['source_sha256']),
                definitions=ge.definitions(), notes=NOTES)
    (output / 'analysis.json').write_bytes(encoded(dict(meta, tables={k: v for k, v in tables.items()
                                                                        if k != 'subset_draws'})))
    return tables
