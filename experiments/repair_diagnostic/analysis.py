"""Analysis CSVs of the repair diagnostic (CPU; reads the stores and the frozen data, evaluation file included).

Paired design: the same 60 error items appear under C0, R0, R1 and R2 (and 10 controls under C0 and CTRL).
Rows are 260 runs but NOT 260 independent observations; condition comparisons use per-item transitions
(C->C, C->W, W->C, W->W) with an exact McNemar test on the discordant pairs.
C0 differs from R0 in more than one way (own plan vs pre-generated injected plan, initial vs repair
prompt/grammar), so C0-vs-R differences are not attributed to a single cause.
"""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from . import data as D
from . import feedback as F
from . import runner as R
from . import scoring as SC

EXPECTED_DETECTION = dict(detected=13, undetected=47)    # Phase 1 result, recomputed and checked here
PAIRS = (('C0', 'R0'), ('R0', 'R1'), ('R1', 'R2'), ('C0', 'R2'))
README = __doc__


def detection(items):
    """Existing check_inputs on each injected plan vs its reference (evaluation only)."""
    table = {i.qid: F.detection(i) for i in items}
    errors = [i for i in items if i.group != 'control']
    counts = dict(detected=sum(table[i.qid]['detected_by_injection'] for i in errors),
                  undetected=sum(not table[i.qid]['detected_by_injection'] for i in errors))
    return table, counts


def _metrics(run):
    m = run['metrics']
    return dict(input_tokens=m['input_tokens'], output_tokens=m['output_tokens'], llm_latency=m['llm_latency'],
                tool_latency=m['tool_latency'], validation_latency=m['validation_latency'],
                total_latency=m['total_latency'], max_context_length=m['max_context_length'],
                peak_vram=m['peak_vram'], llm_calls=m['llm_calls'], tool_calls=m['tool_calls'])


def rows(items, records, detected):
    by_qid = {i.qid: i for i in items}
    out = []
    for (qid, condition, _), record in sorted(records.items()):
        item = by_qid[qid]
        d = record['diagnostic']
        run = record['run']
        base = dict(qid=qid, condition=condition, group=item.group, error_type=item.error['type'] if item.error else 'control',
                    detection=('control' if item.group == 'control' else
                               'detected' if detected[qid]['detected_by_injection'] else 'undetected'),
                    template=item.template, multi_step=item.multi_step, layout=item.layout,
                    status=run['result']['status'], termination_reason=run['termination_reason'],
                    **{'integrity_' + k: v for k, v in d['integrity'].items()}, **_metrics(run))
        repair_cost = next((e for e in run['history'] if e.get('event') == 'repair_cost'), None)
        base.update(setup_elapsed=(d.get('setup') or {}).get('elapsed'),
                    repair_elapsed=repair_cost['elapsed'] if repair_cost else None,
                    repair_input_tokens=repair_cost['input_tokens'] if repair_cost else None)
        if condition == 'C0':
            base.update(SC.score_initial(item, record))
        else:
            base.update(initial_status=d.get('initial_status'), would_repair_in_m=d.get('would_repair_in_m'),
                        **SC.score_repair(item, record))
        out.append(base)
    return out


def _rate(values):
    known = [v for v in values if v is not None]
    return (sum(bool(v) for v in known), len(known))


def summarize(rows_, keys, flags, labels=()):
    """count/denominator per flag for each group of `keys`; labels: (column, value) category counts."""
    groups = defaultdict(list)
    for r in rows_:
        groups[tuple(r[k] for k in keys)].append(r)
    table = []
    for group in sorted(groups, key=lambda g: tuple(map(str, g))):
        rs = groups[group]
        row = dict(zip(keys, group), n=len(rs))
        for flag in flags:
            hit, den = _rate([r.get(flag) for r in rs])
            row[flag] = hit
            row[flag + '_rate'] = round(hit / den, 4) if den else None
        for column, value in labels:
            row[f'{column}={value}'] = sum(r.get(column) == value for r in rs)
        table.append(row)
    return table


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 6)


def transitions(rows_, basis):
    by = {(r['qid'], r['condition']): r for r in rows_}
    error_qids = sorted({r['qid'] for r in rows_ if r['group'] != 'control'})
    out = []
    for a, b in PAIRS:
        counts = Counter()
        paired = 0
        for q in error_qids:
            if (q, a) in by and (q, b) in by:
                paired += 1
                x, y = by[(q, a)][basis], by[(q, b)][basis]
                counts[('C' if x else 'W') + '->' + ('C' if y else 'W')] += 1
        out.append(dict(basis=basis, first=a, second=b, paired_items=paired,
                        **{k: counts[k] for k in ('C->C', 'C->W', 'W->C', 'W->W')},
                        net=counts['W->C'] - counts['C->W'],
                        mcnemar_exact_p=mcnemar_exact(counts['C->W'], counts['W->C'])))
    return out


def cost(rows_):
    out = []
    for condition in R.CONDITIONS:
        rs = [r for r in rows_ if r['condition'] == condition]
        if not rs:
            continue
        row = dict(condition=condition, n=len(rs))
        for name in ('input_tokens', 'output_tokens', 'llm_latency', 'total_latency', 'setup_elapsed',
                     'repair_elapsed', 'tool_latency', 'validation_latency', 'max_context_length', 'peak_vram'):
            values = [r[name] for r in rs if r.get(name) is not None]
            row.update({f'{name}_mean': round(mean(values), 4) if values else None,
                        f'{name}_median': round(median(values), 4) if values else None,
                        f'{name}_max': max(values) if values else None})
        out.append(row)
    return out


def integrity_table(rows_, records, manifest):
    allowed = set(R.design_keys(manifest))
    out = []
    for condition in R.CONDITIONS:
        rs = [r for r in rows_ if r['condition'] == condition]
        reasons = Counter(r['termination_reason'] for r in rs)
        out.append(dict(condition=condition, expected=len(manifest['design'][condition]), stored=len(rs),
                        one_call=sum(r['integrity_one_call'] for r in rs),
                        constrained_format_ok=sum(r['integrity_constrained_format_ok'] for r in rs),
                        callbacks_match=sum(r['integrity_callbacks_match'] for r in rs),
                        calls_complete=sum(r['integrity_calls_complete'] for r in rs),
                        termination_reasons=json.dumps(dict(sorted(reasons.items())))))
    out.append(dict(condition='ALL', expected=len(allowed), stored=len(records),
                    missing=len(allowed - set(records)), unexpected=len(set(records) - allowed)))
    return out


REPAIR_FLAGS = ('parsed', 'executed', 'insufficient_switch', 'repeated_initial', 'error_form_removed',
                'form_removed_but_not_fixed', 'document_to_constant', 'manual_review', 'new_error_introduced',
                'candidate_answer_correct', 'accepted_answer_correct', 'correct_candidate_rejected')
FIX_LABELS = tuple(('injected_error_fixed', v) for v in ('yes', 'no', 'unverifiable')) + \
    tuple(('unit_status', v) for v in ('match', 'mismatch', 'missing', 'unverifiable')) + \
    tuple(('revalidation', v) for v in ('passed', 'partial', 'failed'))
C0_FLAGS = ('parsed', 'plan_generated', 'insufficient_switch', 'executed', 'evidence_ids_match',
            'document_operands_match', 'operators_match', 'operand_order_match', 'candidate_answer_correct')
C0_LABELS = tuple(('correspondence', v) for v in ('match', 'year_mismatch', 'item_mismatch', 'year_and_item_mismatch',
                                                    'not_located')) + \
    tuple(('unit_status', v) for v in ('match', 'mismatch', 'missing', 'unverifiable')) + \
    tuple(('check_status', v) for v in ('passed', 'partial', 'failed'))


def tables(items, records, manifest, detected):
    rs = rows(items, records, detected)
    repair = [r for r in rs if r['condition'] != 'C0']
    errors = [r for r in rs if r['group'] != 'control']
    c0 = [r for r in rs if r['condition'] == 'C0']
    both = ('candidate_answer_correct', 'accepted_answer_correct')
    return {
        'per_run': rs,
        'condition_summary': summarize(repair, ('condition',), REPAIR_FLAGS, FIX_LABELS) +
                             summarize(c0, ('condition',), C0_FLAGS + ('accepted_answer_correct',), C0_LABELS),
        'by_error_type': summarize([r for r in errors if r['condition'] != 'C0'], ('condition', 'error_type'),
                                   REPAIR_FLAGS, FIX_LABELS) +
                         summarize([r for r in c0], ('condition', 'error_type'), both),
        'by_detection': summarize(rs, ('condition', 'detection'), both + ('repeated_initial', 'error_form_removed'),
                                  tuple(('injected_error_fixed', v) for v in ('yes', 'no', 'unverifiable'))),
        'by_steps': summarize(rs, ('condition', 'multi_step'), both,
                              tuple(('injected_error_fixed', v) for v in ('yes', 'no', 'unverifiable'))),
        'by_layout': summarize(rs, ('condition', 'layout'), both,
                               tuple(('injected_error_fixed', v) for v in ('yes', 'no', 'unverifiable'))),
        'transitions': transitions(errors, 'candidate_answer_correct') + transitions(errors, 'accepted_answer_correct'),
        'control': summarize([r for r in rs if r['group'] == 'control'], ('condition',),
                             both + ('repeated_initial', 'control_preserved', 'control_damaged', 'new_error_introduced'),
                             tuple(('revalidation', v) for v in ('passed', 'partial', 'failed'))),
        'form_vs_fix': summarize([r for r in errors if r['condition'] != 'C0'], ('condition', 'error_type'),
                                 ('error_form_removed', 'form_removed_but_not_fixed', 'document_to_constant',
                                  'manual_review', 'new_error_introduced'),
                                 tuple(('injected_error_fixed', v) for v in ('yes', 'no', 'unverifiable'))),
        'candidate_vs_accepted': [dict(condition=c, n=len(sub),
                                       **{f'candidate_{a}_accepted_{b}': sum(
                                           (r['candidate_answer_correct'] is (a == 'correct')) and
                                           (r['accepted_answer_correct'] is (b == 'correct')) for r in sub)
                                          for a in ('correct', 'wrong') for b in ('correct', 'wrong')},
                                       revalidation_failed=sum(r.get('revalidation') == 'failed' for r in sub))
                                  for c in R.CONDITIONS for sub in [[r for r in rs if r['condition'] == c]] if sub],
        'c0_diagnostics': summarize(c0, ('error_type',), C0_FLAGS, C0_LABELS),
        'integrity': integrity_table(rs, records, manifest),
        'cost': cost(rs),
    }


def write_csv(path, table):
    fields = []
    for row in table:
        fields += [k for k in row if k not in fields]
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        for row in table:
            out.writerow(row)


def analyze(root, output, *, data_dir=D.DATA_DIR, expected_detection=EXPECTED_DETECTION, require_complete=True):
    """Write every CSV into a new directory `output` (never overwritten)."""
    items, manifest = D.load_items(data_dir)
    records = R.completed(root, manifest)
    if require_complete and len(records) != len(R.design_keys(manifest)):
        raise ValueError(f'{len(records)} of {len(R.design_keys(manifest))} design runs stored')
    detected, counts = detection(items)
    if expected_detection is not None and counts != expected_detection:
        raise ValueError(f'detection split {counts} differs from {expected_detection}')
    for (qid, condition, _), record in records.items():   # the stored initial check must be the recomputed one
        if condition != 'C0' and record['diagnostic']['initial_status'] != detected[qid]['status']:
            raise ValueError(f'{qid}/{condition}: stored initial check differs from the recomputed one')
    built = tables(items, records, manifest, detected)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, table in built.items():
        write_csv(output / f'{name}.csv', table)
    with (output / 'README.txt').open('x', encoding='utf-8') as stream:
        stream.write(README)
    return dict(output=str(output), runs=len(records), detection=counts, files=sorted(built))
