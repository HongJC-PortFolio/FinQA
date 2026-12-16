"""Evaluation of one run against evaluation-only item data (never shown to the model).

Separate questions per repair run (R0/R1/R2/CTRL):
  repeated_initial         - is the returned response identical to the pre-generated initial response?
  error_form_removed       - is the injected error's surface form gone (operator/order/value/conversion)?
  injected_error_fixed     - 'yes' | 'no' | 'unverifiable': is the injected root cause actually corrected
                             (the reference relationship is back), not merely changed into something else?
  new_error_introduced     - fixed, but the candidate answer is still wrong (another error was added);
                             for controls: the response changed and the answer became wrong
  candidate_answer_correct - execution result of the repaired response equals the expected answer
  accepted_answer_correct  - the same, but only when B5's policy accepts it (re-check not 'failed')
  unit_status              - 'match' | 'mismatch' | 'missing' | 'unverifiable' | None (no numeric answer)
Correctness compares values (1% relative, D04 first criterion; ratio/percent equivalence as D07), never JSON
equality: mathematically equivalent plans are correct. The official D04 scorer is not used or changed.
C0 (initial plan generation) gets descriptive plan diagnostics against the reference plan instead.
"""

import re
from collections import Counter

from agents.tools.numbers import canonical_unit, extract_numbers, same_number
from . import synthetic as S

TOLERANCE = 0.01
SCALES = ('thousand', 'million', 'billion')
VOCABULARY = sorted(S.REVENUE_ITEMS + S.COST_ITEMS + S.OTHER_ITEMS, key=len, reverse=True)


def _close(a, b, tol=TOLERANCE):
    if b == 0:
        return abs(a) <= 1e-9
    return abs(a - b) <= tol * abs(b)


def _number(value):
    return type(value) in (int, float)


def answer_correct(candidate, expected):
    if not candidate or candidate.get('status') != 'answered' or not _number(candidate.get('answer')):
        return False
    answer, unit = candidate['answer'], candidate.get('unit')
    if expected['kind'] == 'ratio':
        is_percent = unit is not None and canonical_unit(unit) == '%'
        return _close(answer / 100, expected['value']) if is_percent else _close(answer, expected['value'])
    return _close(answer, expected['value'])


def unit_status(candidate, expected):
    """Unit correctness, separate from the numeric judgement."""
    if not candidate or candidate.get('status') != 'answered' or not _number(candidate.get('answer')):
        return None
    unit = candidate.get('unit')
    tokens = canonical_unit(unit).split() if isinstance(unit, str) and unit.strip() else []
    if expected['kind'] == 'ratio':          # expected: a ratio (no unit) or the same value in percent
        return 'match' if not tokens or tokens == ['%'] else 'mismatch'
    if not tokens:
        return 'missing'
    scales = [t for t in tokens if t in SCALES]
    if not scales:
        if '%' in tokens:
            return 'mismatch'
        return 'missing' if all(t == '$' for t in tokens) else 'unverifiable'
    return 'match' if scales == [expected['unit']] else 'mismatch'


# ---------------------------------------------------------------- plan structure

def _steps(response):
    return (response or {}).get('plan', {}).get('steps', []) if (response or {}).get('kind') == 'plan' else []


def _signature(response):
    out = []
    for st in _steps(response):
        ops = tuple(('d', o.get('value')) if o.get('kind') == 'document' else
                    ('c', o.get('value')) if o.get('kind') == 'constant' else ('r',) for o in st.get('operands', []))
        out.append((st.get('operator'), ops))
    return out


def _operands(response, kind):
    if not response:
        return []
    if response.get('kind') == 'direct':
        operand = response['operand']
        return [operand] if operand.get('kind') == kind else []
    return [o for st in _steps(response) for o in st.get('operands', []) if o.get('kind') == kind]


def _has_value(values, value):
    return any(_number(v) and same_number(v, value) for v in values)


def _same_values(operands, reference):
    """Same document operands as a multiset (evidence ID and value)."""
    left = [(o.get('evidence_id'), o['value']) for o in operands]
    right = [(o.get('evidence_id'), o['value']) for o in reference]
    if len(left) != len(right):
        return False
    remaining = list(right)
    for eid, value in left:
        match = next((k for k, (e, v) in enumerate(remaining) if e == eid and same_number(v, value)), None)
        if match is None:
            return False
        remaining.pop(match)
    return True


def _injected_document_value(item):
    error = item.error
    if error['type'] == 'value_not_in_evidence':
        return error['injected']['value']
    st = item.initial_response['plan']['steps'][error['step_index']]
    return st['operands'][error['operand_index']]['value']


def _reference_document_value(item):
    error = item.error
    st = item.reference_response['plan']['steps'][error['step_index']]
    return st['operands'][error['operand_index']]


def _conversion_ok(signature):
    return any(op == 'divide' and ops[-1] == ('c', 1000) or op == 'multiply' and ('c', 0.001) in ops
               for op, ops in signature)


def error_form_removed(item, repaired):
    """The injected surface form is gone (Phase 1 'error_resolved'). Not evidence of a real fix."""
    error = item.error
    if error is None:
        return None
    if not repaired or repaired.get('kind') not in ('plan', 'direct'):
        return False
    t = error['type']
    if t in ('year_selection', 'item_selection', 'value_not_in_evidence'):
        injected = _injected_document_value(item)
        return not any(_close(o['value'], injected, 1e-12) for o in _operands(repaired, 'document'))
    if t in ('formula', 'operand_order') or (t == 'unit_scale' and error['mode'] != 'omitted'):
        bad = _signature(item.initial_response)[error['step_index']]
        return bad not in _signature(repaired)
    return _conversion_ok(_signature(repaired))                  # unit_scale / omitted


def document_to_constant(item, repaired):
    """A value the reference reads from a document is written as a constant in the repaired plan."""
    documents = [o['value'] for o in _operands(item.reference_response, 'document')]
    if item.error and item.error['type'] == 'value_not_in_evidence':
        documents.append(item.error['injected']['value'])
    return any(_has_value(documents, c['value']) for c in _operands(repaired, 'constant'))


def injected_error_fixed(item, repaired, candidate_correct):
    """'yes' | 'no' | 'unverifiable'. Replacing a wrong value/operator with another wrong one is 'no'."""
    error = item.error
    if error is None:
        return None
    if not repaired or repaired.get('kind') not in ('plan', 'direct') or document_to_constant(item, repaired):
        return 'no'
    if candidate_correct and _same_values(_operands(repaired, 'document'), _operands(item.reference_response, 'document')):
        return 'yes'          # equivalent plan on exactly the reference's document values (form may differ)
    if not error_form_removed(item, repaired):
        return 'no'
    signature, reference = _signature(repaired), _signature(item.reference_response)
    if signature == reference:
        return 'yes'
    t = error['type']
    if t in ('year_selection', 'item_selection', 'value_not_in_evidence'):
        wanted = _reference_document_value(item)
        restored = any(o.get('evidence_id') == wanted['evidence_id'] and same_number(o['value'], wanted['value'])
                       for o in _operands(repaired, 'document'))
        if restored:
            return 'yes'
        return 'unverifiable' if candidate_correct else 'no'
    if t in ('formula', 'operand_order'):
        if reference[error['step_index']] in signature:
            return 'yes'      # the reference relationship is back; a wrong answer then means a new error
        return 'unverifiable' if candidate_correct else 'no'
    if _conversion_ok(signature):                                   # unit_scale
        return 'yes' if candidate_correct else 'unverifiable'
    return 'unverifiable' if candidate_correct else 'no'


def score_repair(item, record):
    """One analysis row for an R0/R1/R2/CTRL run record (runner.py)."""
    d = record['diagnostic']
    outcome = d['outcome']
    repaired = outcome.get('response')
    candidate = outcome.get('candidate')
    accepted = record['run']['result']
    cand_ok = answer_correct(candidate, item.expected)
    acc_ok = answer_correct(accepted, item.expected)
    fixed = injected_error_fixed(item, repaired, cand_ok)
    changed = repaired != item.initial_response
    control = item.group == 'control'
    initially_correct = answer_correct(d.get('initial_answer'), item.expected)
    return dict(
        parsed=outcome.get('parsed'), response_kind=outcome.get('kind'),
        insufficient_switch=outcome.get('kind') == 'insufficient_evidence',
        executed=outcome.get('execution_status') == 'ok', revalidation=outcome.get('revalidation'),
        repeated_initial=repaired == item.initial_response,
        error_form_removed=error_form_removed(item, repaired),
        injected_error_fixed=fixed, document_to_constant=document_to_constant(item, repaired),
        manual_review=fixed == 'unverifiable' or document_to_constant(item, repaired),
        form_removed_but_not_fixed=(error_form_removed(item, repaired) is True and fixed != 'yes') if not control else None,
        new_error_introduced=((fixed == 'yes' and not cand_ok) if not control else (changed and not cand_ok)),
        candidate_answer_correct=cand_ok, accepted_answer_correct=acc_ok,
        correct_candidate_rejected=cand_ok and not acc_ok,
        unit_status=unit_status(candidate, item.expected),
        initially_correct=initially_correct,
        control_preserved=(acc_ok if control else None),
        control_damaged=((initially_correct and not acc_ok) if control else None),
        failure=outcome.get('failure'))


# ---------------------------------------------------------------- C0 plan diagnostics

def _cells(question):
    """(evidence_id, value) -> list of (item, year) located in the evidence, per layout (generator-specific)."""
    found = {}
    table = question.get('table') or []
    if table:
        header = table[0]['cells']
        rows_by_year = all(re.fullmatch(r'\d{4}', r['cells'][0]) for r in table[1:])
        for row in table[1:]:
            for k, cell in enumerate(row['cells'][1:], start=1):
                for n in extract_numbers(cell):
                    label = (header[k], row['cells'][0]) if rows_by_year else (row['cells'][0], header[k])
                    found.setdefault(row['id'], []).append((n.value, label[0], int(label[1])))
    for t in question.get('text') or []:
        item = next((v for v in VOCABULARY if v in t['sent']), None)
        if item is None:
            continue
        numbers = [n.value for n in extract_numbers(t['sent'])]
        years = [int(v) for v in numbers if float(v).is_integer() and 1900 <= v <= 2100]
        amounts = [v for v in numbers if not (float(v).is_integer() and 1900 <= v <= 2100)]
        if len(years) == len(amounts):            # k-th amount <-> k-th year in every sentence form used
            found.setdefault(t['id'], []).extend((a, item, y) for a, y in zip(amounts, years))
    return found


def _locate(cells, operand):
    hits = [(i, y) for v, i, y in cells.get(operand.get('evidence_id'), []) if same_number(v, operand['value'])]
    return hits[0] if len(hits) == 1 else None


def correspondence(item, response):
    """'match' | 'year_mismatch' | 'item_mismatch' | 'year_and_item_mismatch' | 'not_located' | None."""
    if not response or response.get('kind') not in ('plan', 'direct'):
        return None
    cells = _cells(item.question)
    mine = [_locate(cells, o) for o in _operands(response, 'document')]
    ref = Counter(_locate(cells, o) for o in _operands(item.reference_response, 'document'))
    if None in mine or None in ref:
        return 'not_located'
    extra = Counter(mine) - ref
    missing = ref - Counter(mine)
    if not extra and not missing:
        return 'match'
    kinds = set()
    for i, y in extra:
        if any(i == mi and y != my for mi, my in missing):
            kinds.add('year')
        elif any(y == my and i != mi for mi, my in missing):
            kinds.add('item')
        else:
            kinds.update(('year', 'item'))
    return {frozenset(['year']): 'year_mismatch', frozenset(['item']): 'item_mismatch'}.get(
        frozenset(kinds), 'year_and_item_mismatch')


def score_initial(item, record):
    """Descriptive C0 diagnostics. Not a measure of intrinsic comprehension (format/grammar/prompt bound)."""
    d = record['diagnostic']
    response = d.get('initial_response')
    candidate = d.get('initial_answer')
    reference = item.reference_response
    ok = answer_correct(candidate, item.expected)
    plan = response is not None and response.get('kind') == 'plan'
    ops, ref_ops = [st['operator'] for st in _steps(response)], [st['operator'] for st in _steps(reference)]
    docs = [o['value'] for o in _operands(response, 'document')]
    ref_docs = [o['value'] for o in _operands(reference, 'document')]
    same_docs = plan and len(docs) == len(ref_docs) and all(
        sum(same_number(a, b) for b in docs) == sum(same_number(a, b) for b in ref_docs) for a in ref_docs)
    order = None
    if plan and ops == ref_ops:
        order = all(Counter(map(repr, x)) != Counter(map(repr, y)) or x == y
                    for (_, x), (_, y) in zip(_signature(response), _signature(reference)))
    return dict(
        parsed=d.get('parsed'), response_kind=None if response is None else response.get('kind'),
        plan_generated=plan, insufficient_switch=response is not None and response.get('kind') == 'insufficient_evidence',
        executed=d.get('execution_status') == 'ok', check_status=d.get('initial_status'),
        evidence_ids_match=(sorted({o['evidence_id'] for o in _operands(response, 'document')}) ==
                            sorted({o['evidence_id'] for o in _operands(reference, 'document')})) if plan else None,
        document_operands_match=same_docs if plan else None,
        constants_used=len(_operands(response, 'constant')) if plan else None,
        correspondence=correspondence(item, response) if plan else None,
        operators_match=(ops == ref_ops) if plan else None,
        operand_order_match=order,
        candidate_answer_correct=ok, accepted_answer_correct=answer_correct(record['run']['result'], item.expected),
        unit_status=unit_status(candidate, item.expected),
        failure=d.get('failure'))
