"""Post-hoc analysis of the M repair-structure follow-up (A1 x B3..B6). CPU only; no inference.

Labels (qid-paired, dev 30 + dev_unans 10):
    P1      stored prompt-experiment result (read only, prompt root)
    A1_B3   stored verification-experiment result (read only, B3 root)
    A1_B4, A1_B5, A1_B6   new stores (experiments/repair_structure_experiment.py)

The standard tables, compatibility checks and official scoring are those of
experiments/verification_analysis.analyze (unchanged policy). This module adds:
    repair_detail            repair ability (11-2): kinds of change, repaired-plan execution,
                             post-repair error codes, kept/new errors, recovery per split
    validation_completeness  auxiliary (11-3): final validation status (re-validation if any, else
                             the initial one); numeric = runs whose final status is 'answered'
    factor_effects           B4-B3, B5-B3, B6-B3, B6-B4, B6-B5 differences (11-4); accuracy in %p
    repair_identity          independence on real runs: B3 vs B5 and B4 vs B6 repair model inputs,
                             B3 vs B4 and B5 vs B6 repair grammars, per repaired question
Denominators of 0 give None. No weights, scores or automatic winner.
"""

from collections import Counter
from pathlib import Path

from . import prompt_analysis as pa
from . import repair_structure_experiment as rse
from . import verification_analysis as va

SPLITS = va.SPLITS
CORRECT = va.CORRECT
# label: (earlier prompt-experiment label or None, agent, prompt_variant, verification_variant)
CATALOG = {'P1': ('P1', 'P1', None, None), 'A1_B3': (None, 'M', 'A1', 'B3'),
           **{label: (None, 'M', a, b) for label, (_, a, b) in rse.LABELS.items()}}
LABELS = tuple(CATALOG)
PAIRWISE = (('B3->B4', 'A1_B3', 'A1_B4'), ('B3->B5', 'A1_B3', 'A1_B5'), ('B3->B6', 'A1_B3', 'A1_B6'),
            ('B4->B6', 'A1_B4', 'A1_B6'), ('B5->B6', 'A1_B5', 'A1_B6'))
FACTORS = PAIRWISE
INTERPRETATION = {'B3->B4': 'H04 repair input deduplication (context effect)',
                  'B3->B5': 'H03 repair calculator grammar (constraint effect)',
                  'B3->B6': 'H03 + H04 combined',
                  'B4->B6': 'H03 effect with deduplicated input',
                  'B5->B6': 'H04 effect with calculator grammar'}
IDENTITY_PAIRS = (('B3 vs B4', 'A1_B3', 'A1_B4'), ('B3 vs B5', 'A1_B3', 'A1_B5'), ('B3 vs B6', 'A1_B3', 'A1_B6'))
# (name, base, other, compared field): what must be equal on real runs whenever both labels repaired.
REPAIR_IDENTITY = (('B3 vs B5 repair input', 'A1_B3', 'A1_B5', 'input'),
                   ('B4 vs B6 repair input', 'A1_B4', 'A1_B6', 'input'),
                   ('B3 vs B4 repair grammar', 'A1_B3', 'A1_B4', 'grammar'),
                   ('B5 vs B6 repair grammar', 'A1_B5', 'A1_B6', 'grammar'))
TRACKED_CODES = ('unsupported_operator', 'arity', 'value_mismatch')
NOTES = ['Exploratory dev 40-question study; one question = 2.5%p. Not comparable to MAIN/Eval results.',
         'P1 and A1_B3 are stored earlier results (read only). B4-B6 change only the one repair call.',
         'B4: repair model input without verified duplicates (agents/repair_input.py); B5: repair grammar with '
         'execute_plan operator enum and exact arity (plan repairs only); B6: both.',
         'Repair costs are the actual model input (B4/B6: deduplicated) and are included in all totals.',
         'validation_completeness: final validation = re-validation if present else initial validation; '
         'numeric = final status answered; insufficient_evidence answers stay partial and are counted apart.',
         'repair_plan_execution_* counts repaired plans only; switches to insufficient_evidence are counted apart.']


def _events(run, name):
    return [e for e in run['history'] if e['event'] == name]


def _codes(issues, status=None):
    return {i['code'] for i in issues or () if status is None or i.get('status', 'error') == status}


def repair_facts(run):
    """History-only facts of the one repair (None when no repair happened)."""
    history = run['history']
    cut = next((i for i, e in enumerate(history) if e['event'] == 'repair_llm'), None)
    if cut is None:
        return None
    after = history[cut:]
    llm = [e for e in history if e['event'] == 'llm']
    repair_llm = next((e for e in llm if e['attempt'] == 2), None)
    executions = [e for e in after if e['event'] == 'tool' and e['tool'] == 'execute_plan']
    execution = executions[0]['output'] if executions else None
    execution_codes = set()
    if isinstance(execution, dict):
        execution_codes |= _codes(execution.get('issues'))
        for step in execution.get('steps') or ():
            execution_codes |= _codes(step.get('issues'))
    validations = _events(run, 'automatic_validation')
    first = next((e for e in validations if e['repair'] == 0), None)
    recheck = next((e for e in validations if e['repair'] == 1), None)
    repair_plan = next((e['response'] for e in after if e['event'] == 'plan' and e.get('repair') == 1), None)
    built = next((e for e in history if e['event'] == 'repair_input'), None)
    if built is not None:
        model_input = built['messages']
    else:  # Existing repair: the conversation up to and including the repair request.
        messages = run['messages']
        end = next((i for i in range(len(messages) - 1, -1, -1)
                    if messages[i]['role'] == 'user' and messages[i]['content'].startswith('ONE REPAIR ONLY')), None)
        model_input = messages[:end + 1] if end is not None else None
    return dict(
        response_format=repair_llm.get('constrained_format') if repair_llm else None,
        model_input=model_input, input_removed=built['removed'] if built else None,
        input_characters_full=built['characters_full'] if built else None,
        input_characters=built['characters_input'] if built else (
            sum(len(m['content']) for m in model_input) if model_input else None),
        repair_kind=repair_plan['kind'] if repair_plan else None,
        executed=execution is not None, execution_ok=isinstance(execution, dict) and execution.get('status') == 'ok',
        execution_codes=sorted(execution_codes),
        initial_errors=sorted(_codes(first['report']['issues'], 'error')) if first else [],
        revalidation_errors=sorted(_codes(recheck['report']['issues'], 'error')) if recheck else None)


def _final_validation(row):
    if row.get('revalidation') not in (None, 'not_run'):
        return row['revalidation']
    if row.get('repaired'):
        return 'not_run'
    return row.get('initial_validation')


def extra_tables(scored, per_question, golds):
    m_labels = [label for label in scored if scored[label]['facts']]
    rows_by_label = {label: [r for r in per_question if r['label'] == label and r['completed']] for label in scored}
    repair = {label: {q: repair_facts(run) for q, run in scored[label]['runs'].items()} for label in m_labels}

    detail_rows, completeness_rows = [], []
    for label in m_labels:
        mine = rows_by_label[label]
        repaired = [r for r in mine if r.get('repaired')]
        facts = {r['qid']: repair[label][r['qid']] for r in repaired}
        plans = [f for f in facts.values() if f['repair_kind'] == 'plan']
        to_insufficient = [r for r in repaired if r.get('repair_kind') == 'insufficient_evidence'
                           and r.get('initial_kind') != 'insufficient_evidence']
        rechecked = [f for f in facts.values() if f['revalidation_errors'] is not None]
        post = {code: sum(code in set(f['execution_codes']) | set(f['revalidation_errors'] or ())
                          for f in facts.values()) for code in TRACKED_CODES}
        transitions = Counter(r['transition'] for r in repaired)
        row = dict(label=label, verification_variant=CATALOG[label][3], n=len(mine),
            initial_correct=sum(r['initial_correct'] for r in mine),
            initial_wrong=sum(not r['initial_correct'] for r in mine),
            **{f'initial_validation_{s}': sum(r['initial_validation'] == s for r in mine)
               for s in ('passed', 'partial', 'failed', 'not_run')},
            initial_calc_failed=sum(f['initial_calc_attempted'] and not f['initial_calc_success']
                                    for f in scored[label]['facts'].values()),
            repairs=len(repaired),
            repair_identical=sum(r['repair_change'] == 'identical' for r in repaired),
            repair_unit_only=sum(r['repair_change'] == 'unit_only' for r in repaired),
            repair_plan_or_operand_changed=sum(r['repair_change'] == 'plan_or_operand_changed' for r in repaired),
            repair_to_insufficient=len(to_insufficient),
            repair_no_valid_response=sum(r['repair_change'] == 'no_valid_repair_response' for r in repaired),
            repair_plan_responses=len(plans),
            repair_plan_execution_ok=sum(f['execution_ok'] for f in plans),
            repair_plan_execution_failed=sum(f['executed'] and not f['execution_ok'] for f in plans),
            **{f'revalidation_{s}': sum(r['revalidation'] == s for r in repaired)
               for s in ('passed', 'partial', 'failed', 'not_run')},
            **{f'post_repair_{code}': post[code] for code in TRACKED_CODES},
            repair_initial_error_kept=sum(bool(set(f['initial_errors']) & set(f['revalidation_errors']))
                                          for f in rechecked),
            repair_new_error=sum(bool(set(f['revalidation_errors']) - set(f['initial_errors'])) for f in rechecked),
            **{f'repaired_{t}': transitions[t] for t in ('W->C', 'C->W', 'W->W', 'C->C')})
        for split in SPLITS:
            wrong = [r for r in repaired if r['split'] == split and not r['initial_correct']]
            row[f'recovery_rate_{split}'] = pa._rate(sum(r['final_correct'] for r in wrong), len(wrong))
            row[f'repaired_initially_wrong_{split}'] = len(wrong)
        all_t = Counter(r['transition'] for r in mine)
        row['initial_correct_preserved_rate'] = pa._rate(all_t['C->C'], all_t['C->C'] + all_t['C->W'])
        costs = [scored[label]['facts'][q]['repair_cost'] for q in facts if scored[label]['facts'][q]['repair_cost']]
        for name in ('input_tokens', 'output_tokens', 'elapsed'):
            row['mean_repair_' + name], row['measured_repair_' + name] = pa._mean(c.get(name) for c in costs)
        row['mean_repair_input_characters'], _ = pa._mean(f['input_characters'] for f in facts.values())
        row['mean_repair_input_characters_removed'], _ = pa._mean(
            (f['input_characters_full'] - f['input_characters']) if f['input_characters_full'] is not None else None
            for f in facts.values())
        detail_rows.append(row)

        statuses = Counter((_final_validation(r), r['final_status'], r['final_correct']) for r in mine)
        numeric = [r for r in mine if r['final_status'] == 'answered']
        count = lambda status, correct=None: sum(
            _final_validation(r) == status and (correct is None or r['final_correct'] == correct) for r in numeric)
        passed, partial = count('passed'), count('partial')
        right = sum(r['final_correct'] for r in numeric)
        insufficient = [r for r in mine if r['final_status'] == 'insufficient_evidence']
        completeness_rows.append(dict(label=label, runs=len(mine),
            **{f'final_validation_{s}': sum(v for (st, _, _), v in statuses.items() if st == s)
               for s in ('passed', 'partial', 'failed', 'not_run')},
            numeric_answers=len(numeric), numeric_passed=passed, numeric_partial=partial,
            numeric_failed=count('failed'), numeric_not_run=count('not_run'),
            passed_share=pa._rate(passed, passed + partial),
            passed_precision=pa._rate(count('passed', True), passed),
            passed_recall=pa._rate(count('passed', True), right),
            partial_accuracy=pa._rate(count('partial', True), partial),
            wrong_pass_rate=pa._rate(count('passed', False), len(numeric) - right),
            insufficient_answers=len(insufficient),
            insufficient_partial=sum(_final_validation(r) == 'partial' for r in insufficient),
            insufficient_correct=sum(r['final_correct'] for r in insufficient)))

    metrics = {}
    for label in scored:
        summary, detail = scored[label]['final']
        runs = scored[label]['runs']
        split_acc = pa._accuracy_by_split(detail, golds)
        n = summary['n_total']
        entry = dict(final_accuracy=summary['accuracy_overall'], final_dev_accuracy=split_acc['dev'],
                     final_dev_unans_accuracy=split_acc['dev_unans'],
                     false_refusal_rate=summary['false_refusal']['rate'],
                     failure_rate=pa._rate(sum(r['result']['status'] == 'failed' for r in runs.values())
                                           + n - len(runs), n))
        for metric in ('total_latency', 'input_tokens', 'output_tokens', 'llm_calls', 'max_context_length',
                       'peak_vram'):
            entry['mean_' + metric], _ = pa._mean(r['metrics'][metric] for r in runs.values()
                                                  if pa._measured(r, metric))
        metrics[label] = entry
    for row in detail_rows:
        metrics[row['label']].update({k: row[k] for k in ('repairs', 'repaired_W->C', 'repaired_C->W',
            'revalidation_failed', 'post_repair_unsupported_operator', 'post_repair_arity',
            'mean_repair_input_tokens', 'mean_repair_elapsed')})
    for row in completeness_rows:
        metrics[row['label']].update(passed_share=row['passed_share'], passed_precision=row['passed_precision'])
    factor_rows = []
    for name, base, other in FACTORS:
        if base not in metrics or other not in metrics:
            continue
        row = dict(comparison=name, interpretation=INTERPRETATION[name], base=base, other=other)
        for key, value in metrics[other].items():
            left = metrics[base].get(key)
            diff = None if value is None or left is None else value - left
            if diff is not None and key.startswith('final_') and key.endswith('accuracy'):
                row[key + '_diff_pp'] = 100 * diff
            else:
                row[key + '_diff'] = diff
        factor_rows.append(row)

    identity_rows = []
    for name, base, other, field in REPAIR_IDENTITY:
        if base not in repair or other not in repair:
            continue
        both = sorted(q for q in set(repair[base]) & set(repair[other]) if repair[base][q] and repair[other][q])
        equal = 0
        for qid in both:
            left, right = repair[base][qid], repair[other][qid]
            same = (left['model_input'] == right['model_input'] if field == 'input'
                    else left['response_format'] == right['response_format'])
            equal += same
            identity_rows.append(dict(comparison=name, base=base, other=other, qid=qid, field=field, equal=same,
                                      base_value=left['response_format'] if field == 'grammar' else None,
                                      other_value=right['response_format'] if field == 'grammar' else None))
        only = sorted(q for q in set(repair[base]) | set(repair[other])
                      if bool(repair[base].get(q)) != bool(repair[other].get(q)))
        identity_rows.append(dict(comparison=name, base=base, other=other, qid='ALL', field=field,
                                  compared=len(both), equal=equal, repaired_in_one_only=';'.join(only)))
    return dict(repair_detail=detail_rows, validation_completeness=completeness_rows,
                factor_effects=factor_rows, repair_identity=identity_rows)


def analyze(repo, prompt_root, b3_root, root, answer_paths, output, *, labels=LABELS, allow_partial=False):
    """prompt_root: P1 (read only); b3_root: A1_B3 (read only); root: A1_B4..A1_B6."""
    return va.analyze(repo, prompt_root, root, answer_paths, Path(output), labels=tuple(labels),
                      allow_partial=allow_partial, catalog=CATALOG, roots={'A1_B3': b3_root},
                      pairwise=PAIRWISE, identity_pairs=IDENTITY_PAIRS, interpretation=INTERPRETATION,
                      notes=NOTES, extra_tables=extra_tables)
