"""B8 (opt-in, off by default): a missing thousand/million/billion conversion on the calculation path.

Raises scale_conversion_missing only when all of the following are established deterministically;
otherwise it adds nothing and the existing checks decide (partial stays partial):
  1. Required scale: the question names exactly one result scale in an explicit unit phrase
     ("in millions", "expressed in billions", "in thousands of dollars", "in $ millions") and names no
     other scale anywhere. "in millions of <something other than dollars>" is a composite unit: skipped.
  2. Source scale: every document operand on the path to the final result has one explicit scale,
     from its own literal ("$ 1,234 million") or from a table caption: the unit-only first cell of the
     header row that detect_general_header links to that row (both rows actually provided).
     Values whose own unit is not a plain currency/scale ("%", shares, composite) are not inferred.
  3. Path: from the last step back through result references only (steps not contributing to the final
     result are ignored). Allowed: add/subtract of amounts with the same scale; multiply/divide of one
     amount by a constant that is a power of 1000 (a scale conversion, either direction); divide of one
     amount by a small integer count (2-10, e.g. an average). Anything else (ratios, products of
     amounts, other constants or operators) stops the check.
  4. No scale conversion occurs on that path, and the source scale differs from the required scale.
A path that does contain a conversion is never judged here, whatever its direction or result.
The plan is never changed and no corrected value or plan is suggested.
"""

import re

from experiments.retrieval_improvement.additional_information import detect_general_header
from .models import Issue
from .numbers import canonical_unit, explicit_unit_label, extract_numbers, same_number

CODE = 'scale_conversion_missing'
EXPONENT = {'thousand': 1, 'million': 2, 'billion': 3}
NAMES = {1: 'thousand', 2: 'million', 3: 'billion'}
_CURRENCIES = frozenset(canonical_unit(c) for c in ('$', '€', '£', '¥', 'USD', 'EUR', 'GBP', 'JPY',
                                                    'dollars', 'euros', 'pounds', 'yen'))
_RESULT_PHRASE = re.compile(
    r'\b(?:in|into)\s+(?:(?:u\.?s\.?\s*)?\$\s*|(?:u\.?s\.?\s+)?dollars?\s+)?(thousands|millions|billions)\b'
    r'(?!\s+of\s+(?!(?:u\.?s\.?\s+)?dollars\b))', re.IGNORECASE)
_ANY_SCALE = re.compile(r'\b(thousands?|millions?|billions?)\b', re.IGNORECASE)
COUNT_DIVISORS = range(2, 11)


def required_scale(question):
    """Exponent of the one explicitly requested result scale, or None when absent/ambiguous."""
    phrases = {canonical_unit(m.group(1)) for m in _RESULT_PHRASE.finditer(question)}
    words = {canonical_unit(m.group(1)) for m in _ANY_SCALE.finditer(question)}
    if len(phrases) == 1 and words == phrases:
        return EXPONENT[next(iter(phrases))]
    return None


def _unit_scale(unit):
    """('scale', exponent) | ('plain', None) for no unit or currency only | None for anything else."""
    if unit is None:
        return 'plain', None
    tokens = canonical_unit(unit).split()
    scales = [t for t in tokens if t in EXPONENT]
    rest = [t for t in tokens if t not in EXPONENT]
    if any(t not in _CURRENCIES for t in rest) or len(scales) > 1:
        return None
    return ('scale', EXPONENT[scales[0]]) if scales else ('plain', None)


def _caption_scale(header_info, header, provided):
    if header is None or header.evidence_id not in provided or header_info['column_kinds'][:1] != ['unit']:
        return None
    label = explicit_unit_label(header.raw_content[0])
    kind = _unit_scale(label) if label else None
    return kind[1] if kind and kind[0] == 'scale' else None


def operand_scale(operand, evidence, provided, header_info, header):
    """Exponent of one document operand's explicit scale, or None when it cannot be established."""
    eid, value = operand.get('evidence_id'), operand.get('value')
    if eid not in evidence or eid not in provided or type(value) not in (int, float):
        return None
    content = evidence[eid].raw_content
    texts = content if isinstance(content, list) else [content]
    linked = header is not None and eid in header_info['linked_ids'] and header.evidence_id in provided
    caption = _caption_scale(header_info, header, provided) if linked else None
    scales = []
    for column, text in enumerate(texts):
        column_label = explicit_unit_label(header.raw_content[column]) if linked and column else None
        for number in extract_numbers(text):
            if not same_number(number.value, value):
                continue
            kind = _unit_scale(number.unit if number.unit is not None else column_label)
            if kind is None:
                return None
            scales.append(kind[1] if kind[0] == 'scale' else caption)
    if not scales or None in scales or len(set(scales)) != 1:
        return None
    return scales[0]


def _power_of_thousand(value):
    for n in (1, 2, 3):
        if same_number(value, 1000 ** n):
            return n
        if same_number(value, 1000 ** -n):
            return -n
    return None


def _trace(steps, sid, scale_of, seen):
    """(exponent, converted, evidence_ids, step_ids) of the result of step `sid`, or None."""
    step = steps.get(sid)
    if step is None or sid in seen:
        return None
    seen = seen | {sid}
    amounts, constants = [], []
    for operand in step.get('operands') or []:
        kind = operand.get('kind') if isinstance(operand, dict) else None
        if kind == 'document':
            exponent = scale_of(operand)
            if exponent is None:
                return None
            amounts.append((exponent, False, [operand['evidence_id']], []))
        elif kind == 'result':
            traced = _trace(steps, operand.get('step_id'), scale_of, seen)
            if traced is None:
                return None
            amounts.append(traced)
        elif kind == 'constant' and type(operand.get('value')) in (int, float):
            constants.append(operand['value'])
        else:
            return None
    operator = step.get('operator')
    evidence_ids = [e for a in amounts for e in a[2]]
    step_ids = [s for a in amounts for s in a[3]] + [sid]
    if operator in ('add', 'subtract') and not constants and len(amounts) == 2:
        if amounts[0][0] != amounts[1][0]:
            return None
        return amounts[0][0], amounts[0][1] or amounts[1][1], evidence_ids, step_ids
    if operator in ('multiply', 'divide') and len(amounts) == 1 and len(constants) == 1:
        if operator == 'divide' and step['operands'][0].get('kind') == 'constant':
            return None                                          # constant / amount is not an amount
        exponent, converted = amounts[0][0], amounts[0][1]
        shift = _power_of_thousand(constants[0])
        if shift is not None:
            exponent += shift if operator == 'divide' else -shift
            return exponent, True, evidence_ids, step_ids
        if operator == 'divide' and type(constants[0]) is int and constants[0] in COUNT_DIVISORS:
            return exponent, converted, evidence_ids, step_ids
    return None


def scale_conversion_issues(question, evidence, provided, steps, final_result):
    """[] or [one scale_conversion_missing Issue]. steps: raw plan steps in order."""
    if final_result is None or final_result.status != 'answered' or type(final_result.answer) not in (int, float):
        return []
    wanted = required_scale(question.question)
    if wanted is None or not steps:
        return []
    by_id = {s.get('step_id'): s for s in steps if isinstance(s, dict) and isinstance(s.get('step_id'), str)}
    last = steps[-1].get('step_id') if isinstance(steps[-1], dict) else None
    header_info = detect_general_header(question)
    header = evidence.get(header_info['candidate_id']) if header_info['detected'] else None
    traced = _trace(by_id, last, lambda o: operand_scale(o, evidence, provided, header_info, header), frozenset())
    if traced is None:
        return []
    exponent, converted, evidence_ids, step_ids = traced
    if converted or exponent == wanted:
        return []
    source = NAMES.get(exponent)
    return [Issue(code=CODE, step_id=last, evidence_id=evidence_ids[0] if evidence_ids else None,
                  message=(f'The question asks for the result in {NAMES[wanted]}s, the cited evidence values are '
                           f'stated in {source}s, and no scale conversion was found on the calculation path to the '
                           'final result.'),
                  details={'source_scale': source, 'required_scale': NAMES[wanted],
                           'evidence_ids': list(dict.fromkeys(evidence_ids)), 'path_steps': step_ids})]
