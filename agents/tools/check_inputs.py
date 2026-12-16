"""Deterministic mechanical checks, not an answer-correctness oracle."""

from collections.abc import Collection
import copy
from pydantic import ValidationError
from agents.schemas import AgentResult, CalculationPlan, QuestionInput, DocumentOperand
from experiments.retrieval.retrieval_methods import original_evidence
from experiments.retrieval_improvement.additional_information import detect_general_header
from .execute_plan import execute_plan, plan_data, verify_execution_record
from .models import CheckResult, Issue
from .numbers import canonical_unit, explicit_unit_label, extract_numbers, same_number, same_calculated_number


# Canonical currency/scale forms that numbers.canonical_unit() already produces from the parser's
# supported tokens ([$€£¥], USD/EUR/GBP/JPY, dollar(s)/euro(s)/pound(s)/yen; thousand/million/billion).
# No new alias is introduced here.
_CURRENCIES = frozenset(canonical_unit(c) for c in ('$', '€', '£', '¥', 'USD', 'EUR', 'GBP', 'JPY',
                                                    'dollars', 'euros', 'pounds', 'yen'))
_SCALES = frozenset(canonical_unit(s) for s in ('thousands', 'millions', 'billions'))


def _currency_omitted(expected, actual):
    """Opt-in follow-up experiment rule (B1/B2), off by default.

    True only when the verified unit is exactly '<currency> <scale>' and the submitted unit,
    canonicalized, is exactly that same scale with no currency and nothing else
    ('$ million' vs 'million'/'millions'). Everything else keeps the existing comparison.
    """
    if not isinstance(expected, str) or not isinstance(actual, str):
        return False
    parts = expected.split()
    if len(parts) != 2 or parts[0] not in _CURRENCIES or parts[1] not in _SCALES:
        return False
    return canonical_unit(actual) == parts[1]


def _currency_omitted_issue(expected, actual):
    return Issue(code='final_unit_unverifiable', status='unverifiable',
                 message='The final unit keeps the explicit scale but omits the currency; the currency is not inferred.',
                 details={'reason': 'currency_omitted', 'expected': expected, 'actual': actual})


def _units(operator, units, issue):
    """Conservative dimensional propagation; unknown is never dimensionless."""
    if any(unit is None for unit in units):
        issue('unit_unverifiable', 'Operand units or conversion intent are not explicit.', status='unverifiable')
        return None
    if operator in ('add', 'subtract', 'max', 'min', 'greater', 'less', 'equal'):
        if len(set(units)) != 1:
            issue('unit_mismatch', 'This operation requires matching explicit units.', details={'units': units})
            return None
        return 'boolean' if operator in ('greater', 'less', 'equal') else units[0]
    if operator == 'abs':
        return units[0]
    if operator == 'divide' and len(units) == 2 and units[0] == units[1]:
        return 'dimensionless'
    if operator == 'multiply' and all(unit == 'dimensionless' for unit in units):
        return 'dimensionless'
    if operator in ('sqrt', 'power', 'log') and all(unit == 'dimensionless' for unit in units):
        return 'dimensionless'
    if operator == 'log' or (operator == 'power' and units[-1] != 'dimensionless'):
        issue('unit_mismatch', 'Logarithm inputs and power exponents must be dimensionless.', details={'units': units})
        return None
    issue('conversion_unverifiable', 'Composite units or a conversion plan need explicit semantic interpretation; no automatic conversion is made.', status='unverifiable')
    return None



def _document_unit(operand, evidence, provided, header_info, header, issue, index=0):
    unit, failed = None, False
    eid, value = operand.get('evidence_id'), operand.get('value')
    if not isinstance(eid, str):
        return None, False  # Already reported by the input schema.
    if eid not in evidence:
        issue('unknown_evidence', 'Choose an existing original Evidence ID.', evidence_id=eid, operand_index=index)
        failed = True
    else:
        if eid not in provided:
            issue('evidence_not_provided', 'Retrieve this evidence before using its value.', evidence_id=eid, operand_index=index)
            failed = True
        content = evidence[eid].raw_content
        texts = content if isinstance(content, list) else [content]
        candidates = []
        for column, text in enumerate(texts):
            numbers = extract_numbers(text)
            if header is not None and eid in header_info['linked_ids']:
                label_unit = explicit_unit_label(header.raw_content[column])
                if label_unit:
                    if header.evidence_id in provided:
                        numbers = [n.model_copy(update={'unit': label_unit}) if n.unit is None else n for n in numbers]
                    elif any(n.unit is None for n in numbers):
                        issue('unit_context_not_provided', 'Retrieve the explicit unit header before relying on its unit.',
                              status='unverifiable', evidence_id=header.evidence_id, operand_index=index)
            candidates.extend(numbers)
        matches = [n for n in candidates if same_number(n.value, value)]
        if type(value) in (int, float) and not matches:
            issue('value_mismatch', 'The complete numeric literal does not match the selected value; percentages retain their displayed value.',
                evidence_id=eid, operand_index=index,
                details={'selected_value': value, 'candidates': [n.model_dump() for n in candidates]})
            failed = True
        elif matches:
            possible_units = {n.unit for n in matches}
            if len(possible_units) == 1:
                unit = next(iter(possible_units))
            else:
                issue('ambiguous_value_unit', 'Equal values occur with different or missing units; the row/sentence ID alone cannot disambiguate.',
                      status='unverifiable', evidence_id=eid, operand_index=index,
                      details={'matches': [n.model_dump() for n in matches]})
    return unit, failed


def _check_direct(question, evidence, provided, header_info, header, direct_operand, final_result,
                  currency_omission_partial=False):
    """Reuse literal/ID/unit checks without inventing a calculation or selectors."""
    issues = []
    def issue(code, message, **kwargs):
        issues.append(Issue(code=code, message=message, **kwargs))
    operand = final = None
    for cls, value, label in ((DocumentOperand, direct_operand, 'direct'), (AgentResult, final_result, 'final')):
        if value is not None:
            try:
                parsed = cls.model_validate(value.model_dump() if hasattr(value, 'model_dump') else value)
                if label == 'direct': operand = parsed
                else: final = parsed
            except ValidationError as exc:
                issue('invalid_' + label + '_schema', str(exc))
    for eid in sorted(provided-evidence.keys()):
        issue('unknown_provided_evidence', 'Delivery history contains an unknown original ID.', evidence_id=eid)
    if final:
        for eid in final.evidence_ids:
            if eid not in evidence or eid not in provided:
                issue('invalid_final_evidence', 'Final citations must name existing, provided evidence.', evidence_id=eid)
    units = []
    if operand:
        unit, _ = _document_unit(operand.model_dump(), evidence, provided, header_info, header, issue)
        units = [unit]
        if final and final.status == 'answered' and not same_number(operand.value, final.answer):
            issue('answer_mismatch', 'Final answer differs from the selected original value.',
                  details={'expected': operand.value, 'actual': final.answer})
    elif final and final.status == 'answered' and type(final.answer) in (int, float):
        mismatches = []
        for eid in dict.fromkeys(final.evidence_ids):
            found_issues = []
            def collect(code, message, **kwargs):
                found_issues.append(Issue(code=code, message=message, **kwargs))
            unit, bad = _document_unit({'evidence_id': eid, 'value': final.answer}, evidence, provided,
                                       header_info, header, collect)
            issues.extend(i for i in found_issues if i.code != 'value_mismatch')
            mismatches.extend(i for i in found_issues if i.code == 'value_mismatch')
            if not bad:
                units.append(unit)
        if not units:
            if final.evidence_ids:
                issues.extend(mismatches)
            else:
                issue('direct_source_unverifiable', 'No source IDs were supplied for this direct answer.', status='unverifiable')
    elif final and final.status == 'answered':
        issue('direct_boolean_unverifiable', 'yes/no semantics without a calculation cannot be certified.', status='unverifiable')
    if final is None:
        issue('final_not_supplied', 'No final output supplied for comparison.', status='unverifiable')
    elif final.status != 'answered':
        issue('nonanswer_unverifiable', 'Evidence sufficiency is not mechanically certified.', status='unverifiable')
    elif type(final.answer) in (int, float):
        if not units or None in units or len(set(units)) != 1:
            issue('final_unit_unverifiable', 'No single explicit source unit can be established.', status='unverifiable')
        elif currency_omission_partial and _currency_omitted(units[0], final.unit):
            issues.append(_currency_omitted_issue(units[0], final.unit))
        elif final.unit is None or canonical_unit(final.unit) != units[0]:
            issue('final_unit_mismatch', 'Final unit differs from the explicit source unit.', details={'expected': units[0], 'actual': final.unit})
    elif final.unit is not None:
        issue('final_unit_mismatch', 'yes/no answers must not carry a numeric unit.')
    return CheckResult(status='invalid' if any(i.status == 'error' for i in issues) else 'partial' if issues else 'valid',
        issues=issues, execution=None, repair_context={'qid': question.qid, 'question': question.question,
            'provided_evidence': [e.model_dump() for eid, e in evidence.items() if eid in provided],
            'plan': None, 'direct_operand': operand.model_dump() if operand else None,
            'final_result': final.model_dump() if final else None,
            'validation_scope': 'original numeric literals/IDs/explicit units only; no year/item semantic guarantee'})

def check_inputs(question: QuestionInput, plan: CalculationPlan | dict | None,
                 provided_evidence_ids: Collection[str], final_result: AgentResult | dict | None = None,
                 *, execution=None, direct_operand: DocumentOperand | dict | None = None,
                 currency_omission_partial: bool = False, scale_conversion_check: bool = False) -> CheckResult:
    """provided_evidence_ids must come from host-maintained delivery history, not LLM claims.

    currency_omission_partial is an opt-in for the M follow-up experiment (B1/B2) only; the
    default keeps the existing policy for every other caller (P1+B, M, tools).
    scale_conversion_check is an opt-in for the B8 follow-up only (agents/tools/scale_check.py): it
    may add one scale_conversion_missing error to a calculation check and never removes an issue.
    """
    question = QuestionInput.model_validate(question.model_dump())
    if isinstance(provided_evidence_ids, str) or not all(isinstance(e, str) for e in provided_evidence_ids):
        raise TypeError('provided_evidence_ids must be a host-owned collection of IDs')
    provided = set(provided_evidence_ids)
    evidence = {e.evidence_id: e for e in original_evidence(question)}
    header_info = detect_general_header(question)
    header = evidence.get(header_info['candidate_id']) if header_info['detected'] else None
    if plan is None:
        if execution is not None:
            raise ValueError('A direct check cannot reuse a calculation record.')
        return _check_direct(question, evidence, provided, header_info, header, direct_operand, final_result,
                             currency_omission_partial)
    if direct_operand is not None:
        raise ValueError('Choose calculation or direct verification, not both.')
    if execution is None:
        execution = execute_plan(plan)
    elif not verify_execution_record(plan, execution):
        raise ValueError('Execution record was not generated by this host for this exact plan, or was modified.')
    issues = list(execution.issues)
    raw = plan_data(plan)
    steps = raw.get('steps', []) if isinstance(raw, dict) and isinstance(raw.get('steps'), list) else []
    unit_results, invalid_provenance = {}, set()
    for eid in sorted(provided-evidence.keys()):
        issues.append(Issue(code='unknown_provided_evidence', evidence_id=eid, message='Delivery history contains an unknown original ID.'))
    for position, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        sid = step.get('step_id') if isinstance(step.get('step_id'), str) else f'@{position}'
        units = []
        failed = False

        def issue(code, message, **kwargs):
            issues.append(Issue(code=code, message=message, step_id=sid, **kwargs))

        operands = step.get('operands', [])
        if not isinstance(operands, list):
            continue
        for index, operand in enumerate(operands):
            unit = None
            if not isinstance(operand, dict):
                units.append(unit)
                continue
            kind = operand.get('kind')
            if kind == 'document':
                unit, bad = _document_unit(operand, evidence, provided, header_info, header, issue, index)
                failed |= bad
            elif kind == 'constant':
                issue('constant_provenance_unverifiable', 'A constant cannot prove a document value or conversion factor. Review its purpose; do not disguise document numbers as constants.',
                      status='unverifiable', operand_index=index, details={'value': operand.get('value')})
            elif kind == 'result':
                reference = operand.get('step_id')
                unit = unit_results.get(reference) if isinstance(reference, str) else None
                if isinstance(reference, str) and reference in invalid_provenance:
                    issue('dependency_validation_blocked', 'Referenced value failed evidence/unit validation; repair its source first.',
                          status='blocked', operand_index=index, details={'reference': reference})
                    failed = True
            units.append(unit)
        row = execution.steps[position] if position < len(execution.steps) else None
        start = len(issues)
        if row is not None and row.status == 'ok':
            unit_results[sid] = _units(step.get('operator'), units, issue)
        else:
            unit_results[sid] = None
            issue('step_validation_blocked', 'Execution failed or is blocked; result/unit propagation cannot be verified.', status='blocked')
            failed = True
        if failed or any(i.status == 'error' for i in issues[start:]):
            invalid_provenance.add(sid)

    final = None
    if final_result is None:
        issues.append(Issue(code='final_not_supplied', status='unverifiable', message='No final output supplied for comparison.'))
    else:
        try:
            final = AgentResult.model_validate(final_result.model_dump() if isinstance(final_result, AgentResult) else final_result)
        except ValidationError as exc:
            issues.append(Issue(code='invalid_final_schema', message='Final output does not match AgentResult.',
                details={'errors': exc.errors(include_input=False, include_context=False, include_url=False)}))
    if final is not None:
        for eid in final.evidence_ids:
            if eid not in evidence or eid not in provided:
                issues.append(Issue(code='invalid_final_evidence', evidence_id=eid,
                                    message='Final citations must name existing, provided evidence.'))
        if final.status != 'answered':
            issues.append(Issue(code='nonanswer_unverifiable', status='unverifiable',
                message='Cannot determine whether evidence is insufficient or failure is justified from arithmetic alone.'))
        elif execution.status != 'ok':
            issues.append(Issue(code='final_validation_blocked', status='blocked', message='Repair execution errors before comparing the final answer.'))
        else:
            expected = execution.result
            last_step = execution.steps[-1]
            last_id = last_step.step_id
            unit = unit_results.get(last_id)
            percent_matches = False
            if not isinstance(expected, str):
                try:
                    ratio_like = unit == 'dimensionless' or (unit is None and last_step.operator == 'divide')
                    if ratio_like and final.unit is not None and canonical_unit(final.unit) == '%':
                        percent_matches = same_calculated_number(expected * 100, final.answer)
                    elif unit == '%' and final.unit is None:
                        percent_matches = same_calculated_number(expected / 100, final.answer)
                except OverflowError:
                    pass
            agrees = final.answer == expected if isinstance(expected, str) else same_calculated_number(final.answer, expected)
            if not agrees and not percent_matches:
                issues.append(Issue(code='answer_mismatch', message='Final answer must match the last step result within strict floating representation tolerance, allowing valid ratio-percentage conversions without rounding.',
                                    details={'expected': expected, 'actual': final.answer}))
            if isinstance(expected, str):
                if final.unit is not None:
                    issues.append(Issue(code='final_unit_mismatch', message='yes/no answers must not carry a numeric unit.'))
            elif percent_matches and unit is not None:
                pass
            elif unit is None:
                issues.append(Issue(code='final_unit_unverifiable', status='unverifiable', message='Final unit or conversion cannot be derived from explicit operand units.'))
            elif unit == 'dimensionless':
                if final.unit is not None:
                    issues.append(Issue(code='final_unit_mismatch', message='An explicit conversion is needed before assigning this unit to a dimensionless ratio.'))
            elif currency_omission_partial and _currency_omitted(unit, final.unit):
                issues.append(_currency_omitted_issue(unit, final.unit))
            elif final.unit is None or canonical_unit(final.unit) != unit:
                issues.append(Issue(code='final_unit_mismatch', message='Final unit does not match the explicit result unit.', details={'expected': unit, 'actual': final.unit}))
            if scale_conversion_check:
                from .scale_check import scale_conversion_issues
                issues.extend(scale_conversion_issues(question, evidence, provided, steps, final))
    status = 'invalid' if any(i.status == 'error' for i in issues) else 'partial' if issues else 'valid'
    return CheckResult(status=status, issues=issues, execution=execution,
        repair_context={'qid': question.qid, 'question': question.question,
            'provided_evidence': [evidence[eid].model_dump() for eid in evidence if eid in provided],
            'plan': copy.deepcopy(raw), 'final_result': final.model_dump() if final else None,
            'validation_scope': 'mechanical checks only; semantic relevance, constant purpose and answer correctness are not certified'})
