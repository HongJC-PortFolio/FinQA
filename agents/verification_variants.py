"""M follow-up experiment: verifier (B1) and verifier + compromise repair prompt (B2).

Exploratory, opt-in conditions for M only. Nothing here changes P1, V3 P1+B or the default M:
- B1: existing M verification and repair, plus check_inputs(currency_omission_partial=True), i.e. an
  explicit '<currency> <scale>' result submitted with only the same scale becomes an unverifiable
  issue (partial) instead of final_unit_mismatch. The explanatory-parenthesis parser fix in
  agents/tools/numbers.py is shared code and is in effect for B1 and B2 (probe recorded below).
- B2: B1's verifier, and the repair instruction text replaced by compromise_repair_prompt.
  Repair trigger, one-repair limit, budget reservation, re-execution, re-check and failure
  policy are the existing verify_m/request_repair/close_repair.
B0 is not defined here: it is the stored result of the earlier prompt experiment.
"""

import hashlib

from .harness import dumps
from .tools.numbers import extract_numbers

VERIFICATION_VARIANTS = ('B1', 'B2')
CHECK_OPTIONS = {'currency_omission_partial': True}

# Added once per distinct error code that actually occurs (status='error' only).
REPAIR_GUIDANCE = {
    'unsupported_operator': ('Replace unsupported operators with equivalent operations using only the supported '
                             'calculator operators. Do not use operand kinds as operators.'),
    'arity': ('Each binary operation requires exactly two operands. Each unary operation requires exactly one operand. '
              'Decompose larger expressions into sequential steps without dropping required operands.'),
    'value_mismatch': ('Recheck both the numerical value and its evidence ID against the original supplied evidence. '
                       'Do not convert an unsupported document value into a constant to bypass evidence validation.'),
    'final_unit_mismatch': ('Check the relationship between the calculated value, its unit, and the requested output '
                            'unit. Keep the numerical value and unit consistent. Do not change a unit label if doing so '
                            'changes the meaning of the calculated quantity.'),
    'answer_mismatch': ('Check that the final answer matches the calculation result. Preserve numerical precision and '
                        'ensure consistent ratio-percentage representation.'),
}

GROUPS = (('error', 'ERRORS TO CORRECT'), ('blocked', 'BLOCKED CHECKS'), ('unverifiable', 'UNVERIFIABLE ITEMS'))

INTRO = ('ONE REPAIR ONLY\n\n'
         'Review the original question, supplied evidence, and reported errors.\n\n'
         'Preserve correct and relevant parts of the existing response.\n'
         'Correct the identified errors.\n')
RECONSTRUCT = {
    'plan': 'If the current approach is fundamentally incorrect, reconstruct the plan to address the original question.',
    # A direct target keeps the direct contract: no plan-only instruction.
    'direct': 'If the selected value does not address the original question, select the document value that does.',
}
EVIDENCE_RULES = ('Use only the evidence already supplied.\n'
                  'Do not search for new evidence, use outside knowledge, or invent missing values.\n')
CHECKS = {
    'plan': ('The response addresses the original question.', 'Document values match their evidence IDs.',
             'Operators and operand counts are valid when applicable.', 'References use earlier calculation steps.',
             'Numerical values and units are consistent.', 'Reported errors have been addressed.'),
    'direct': ('The response addresses the original question.', 'Document values match their evidence IDs.',
               'Numerical values and units are consistent.', 'Reported errors have been addressed.'),
}
OUTPUT_RULES = ('OUTPUT REQUIREMENTS\n\n'
                'Return the entire corrected response as one JSON object.\n'
                'Do not return a patch, explanations, or additional text.\n'
                'Follow the required response contract exactly.\n')


def _target_kind(target):
    return 'direct' if isinstance(target, dict) and target.get('kind') == 'direct' else 'plan'


def compromise_repair_prompt(session, report, target, response_schema, guidance=None):
    """B2 repair instruction; same call signature as verification._repair_prompt.

    Issues keep their full original dicts (code, status, step/operand/evidence, details) in report
    order within each status group; empty groups are omitted. The original question and evidence
    stay in session.messages and are not repeated.
    """
    from .verification import _repair_schema  # Lazy: verification imports plan_once.
    schema = _repair_schema(response_schema)
    kind = _target_kind(target)
    issues = report['issues']
    sections = []
    for status, title in GROUPS:
        lines = ['- ' + dumps(issue) for issue in issues if issue.get('status', 'error') == status]
        if lines:
            sections.append(title + '\n' + '\n'.join(lines))
    if not sections:
        sections.append('ERRORS TO CORRECT\n- No issue details supplied.')
    codes = list(dict.fromkeys(issue['code'] for issue in issues
                               if issue.get('status', 'error') == 'error' and issue['code'] in REPAIR_GUIDANCE))
    if codes:
        sections.append('CORRECTION GUIDANCE\n' + '\n'.join(f'- {code}: {REPAIR_GUIDANCE[code]}' for code in codes))
    fields = ', '.join(schema.get('properties', {})) or '(see schema)'
    required = ', '.join(schema.get('required', [])) or '(none)'
    return (INTRO + RECONSTRUCT[kind] + '\n\n' + EVIDENCE_RULES +
            'Available evidence IDs: ' + dumps(sorted(session.provided)) + '\n\n' +
            '\n\n'.join(sections) + '\n\n'
            'CURRENT RESPONSE\n' + dumps(target) + '\n\n'
            'FINAL CONSISTENCY CHECK\n\nBefore responding, check that:\n' +
            '\n'.join('- ' + line for line in CHECKS[kind]) + '\n\n' +
            OUTPUT_RULES + (guidance or '') +
            'Top-level fields: ' + fields + '. Required: ' + required + '.\n'
            'Contract (annotations removed; constraints retained):\n' + dumps(schema))


def repair_builder(variant):
    if variant not in VERIFICATION_VARIANTS:
        raise ValueError(f'unknown verification variant {variant!r}')
    return compromise_repair_prompt if variant == 'B2' else None


def parser_fix_applied():
    """Functional probe of the shared explanatory-parenthesis parser fix (numbers.py)."""
    found = extract_numbers('Price (approximately $ 1029 ) and (250) .')
    return [(n.value, n.unit) for n in found] == [(1029, '$'), (-250, None)]


class _SampleSession:
    provided = {'sample_row', 'sample_text'}


def _sample_prompts(variant):
    """Rendered repair text for fixed synthetic inputs (plan and direct targets)."""
    from .actions import DirectResponse, PlannedResponse
    from .verification import _repair_prompt
    issues = [dict(code=code, message='sample', status='error', step_id='s1', operand_index=0,
                   evidence_id='sample_row', details={}) for code in REPAIR_GUIDANCE]
    issues += [dict(code='other_error', message='sample', status='error', step_id=None, operand_index=None,
                    evidence_id=None, details={}),
               dict(code='step_validation_blocked', message='sample', status='blocked', step_id='s2',
                    operand_index=None, evidence_id=None, details={}),
               dict(code='constant_provenance_unverifiable', message='sample', status='unverifiable', step_id='s1',
                    operand_index=1, evidence_id=None, details={'value': 100})]
    build = repair_builder(variant) or _repair_prompt
    report = dict(issues=issues)
    plan_target = dict(kind='plan', plan=dict(steps=[]), unit=None)
    direct_target = dict(kind='direct', operand=dict(kind='document', evidence_id='sample_row', value=1), unit=None)
    return [build(_SampleSession(), report, plan_target, PlannedResponse.model_json_schema()),
            build(_SampleSession(), report, direct_target, DirectResponse.model_json_schema())]


def verification_definition(variant):
    """Static, reproducible description of a B condition; its hashes enter the store fingerprint."""
    if variant not in VERIFICATION_VARIANTS:
        raise ValueError(f'unknown verification variant {variant!r}')
    if not parser_fix_applied():
        raise ValueError('explanatory-parenthesis parser fix is not in effect; B1/B2 require it')
    samples = _sample_prompts(variant)
    return dict(variant=variant, check_options=dict(CHECK_OPTIONS),
                repair_prompt='compromise' if variant == 'B2' else 'existing',
                parser_fix='explanatory_parenthesis', parser_fix_applied=True,
                repair_guidance_sha256=hashlib.sha256(dumps(REPAIR_GUIDANCE).encode()).hexdigest(),
                repair_sample_sha256=hashlib.sha256(dumps(samples).encode()).hexdigest())
