"""M follow-up experiment: verifier (B1) and verifier + compromise repair prompt (B2).

Exploratory, opt-in conditions for M only. Nothing here changes P1, V3 P1+B or the default M:
- B1: existing M verification and repair, plus check_inputs(currency_omission_partial=True), i.e. an
  explicit '<currency> <scale>' result submitted with only the same scale becomes an unverifiable
  issue (partial) instead of final_unit_mismatch. The explanatory-parenthesis parser fix in
  agents/tools/numbers.py is shared code and is in effect for B1 and B2 (probe recorded below).
- B2: B1's verifier, and the repair instruction text replaced by compromise_repair_prompt.
  Repair trigger, one-repair limit, budget reservation, re-execution, re-check and failure
  policy are the existing verify_m/request_repair/close_repair.
- B3: B1's verifier and B1's repair prompt plus B3_GUIDANCE, and the repair contract widened only to
  "original kind OR insufficient_evidence" (plan -> plan|insufficient_evidence,
  direct -> direct|insufficient_evidence). The same union is used for the prompt contract, the
  XGrammar grammar (agents/constrained_decoding.py) and the Python kind check in verify_m.
- B4-B6 (repair structure 2x2, all on top of B3; B3's verifier, repair prompt, contract and kind check):
  B4 = H04 repair model input without verified duplicates (agents/repair_input.py),
  B5 = H03 repair grammar with execute_plan's operator enum and exact arity (plan repairs only;
  a direct target has no calculation step and keeps B3's grammar), B6 = B4 + B5 unchanged.
- B8: B5 unchanged plus one opt-in check_inputs rule, scale_conversion_missing (agents/tools/scale_check.py):
  a requested thousand/million/billion result scale that differs from the cited values' explicit scale
  with no conversion on the calculation path. Repair prompt, contract, grammar and policies are B5's.
  B7 (year correspondence, H08) is on hold and not defined.
- B9: B8 unchanged plus one repair-instruction supplement (REPRESENTATION_GUIDANCE), added only when the
  check report actually holds a scale_conversion_missing error: keep document operands as displayed and
  express conversions as calculator steps. No value, factor, formula or plan is given.
B0 is not defined here: it is the stored result of the earlier prompt experiment.
"""

import hashlib
from pathlib import Path
from typing import Annotated

from pydantic import Field, RootModel

from .actions import DirectResponse, InsufficientResponse, PlannedResponse
from .harness import dumps
from .tools.numbers import extract_numbers

VERIFICATION_VARIANTS = ('B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B8', 'B9')
# B3-family variant -> (H04 repair-input dedup, H03 calculator grammar). B8 = B5's repair structure.
REPAIR_STRUCTURE = {'B3': (False, False), 'B4': (True, False), 'B5': (False, True), 'B6': (True, True),
                    'B8': (False, True), 'B9': (False, True)}
CHECK_OPTIONS = {'currency_omission_partial': True}
# B8 = B5 + one opt-in check: a missing thousand/million/billion conversion (agents/tools/scale_check.py).
SCALE_CHECK_VARIANTS = ('B8', 'B9')


def check_options(variant):
    """Host-owned check_inputs options of a variant: B1-B6 exactly CHECK_OPTIONS; B8 adds the scale check."""
    options = dict(CHECK_OPTIONS)
    if variant in SCALE_CHECK_VARIANTS:
        options['scale_conversion_check'] = True
    return options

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


# ---------- B3: insufficient_evidence transition in the one repair ----------

class PlannedOrInsufficientResponse(RootModel[Annotated[PlannedResponse | InsufficientResponse,
                                                        Field(discriminator='kind')]]):
    """B3 repair contract for an initial plan response."""


class DirectOrInsufficientResponse(RootModel[Annotated[DirectResponse | InsufficientResponse,
                                                       Field(discriminator='kind')]]):
    """B3 repair contract for an initial direct response."""


# original kind -> (prompt contract model, XGrammar response_format name)
B3_CONTRACTS = {PlannedResponse: (PlannedOrInsufficientResponse, 'planned_or_insufficient_response'),
                DirectResponse: (DirectOrInsufficientResponse, 'direct_or_insufficient_response')}

B3_RECHECK = (
    'Recheck whether the previously supplied evidence contains the information required to answer the original '
    'question.\n'
    'If the required values are available, correct the existing response using that evidence.\n'
    'If the required values cannot be established from the supplied evidence, you may return: '
    '{"kind":"insufficient_evidence"}\n'
    'A calculation error, an unsupported operation, or difficulty constructing a plan does not by itself mean that '
    'evidence is insufficient.\n'
    'Do not guess missing values or use outside knowledge. Normal multi-step arithmetic and reverse calculations from '
    'documented values remain allowed.\n')
B3_SHAPES = {
    'plan': ('Choose exactly ONE of these two shapes and return only that JSON object:\n'
             '(1) The entire corrected calculation: {"kind":"plan","plan":{"steps":[...]},"unit":...}.\n'
             '(2) Only if the required values cannot be established from the supplied evidence: '
             '{"kind":"insufficient_evidence"} with no other key.\n'
             'Do not return a "direct" response.\n'),
    'direct': ('Choose exactly ONE of these two shapes and return only that JSON object:\n'
               '(1) The entire corrected direct response: {"kind":"direct","operand":{...},"unit":...}.\n'
               '(2) Only if the required values cannot be established from the supplied evidence: '
               '{"kind":"insufficient_evidence"} with no other key.\n'
               'Do not return a "plan" response.\n'),
}


def b3_guidance(target):
    return B3_RECHECK + B3_SHAPES[_target_kind(target)]


def b3_repair_prompt(session, report, target, response_schema, guidance=None):
    """B1's existing repair prompt; B3 text is inserted through its existing guidance slot only."""
    from .verification import _repair_prompt  # Lazy: verification imports plan_once.
    return _repair_prompt(session, report, target, response_schema, b3_guidance(target) + (guidance or ''))


# ---------- B9: representation supplement for a scale_conversion_missing repair ----------

REPRESENTATION_TRIGGER = 'scale_conversion_missing'
REPRESENTATION_GUIDANCE = ('REPRESENTATION OF CALCULATIONS\n'
                           'Keep document operands exactly as displayed in the cited evidence.\n'
                           'Do not use computed or converted values as document operands.\n'
                           'Represent calculations and unit conversions as explicit calculator steps.\n'
                           'Reference intermediate results through result operands.\n'
                           'Use constant operands for mathematical calculation factors.\n')
REPRESENTATION_VARIANTS = ('B9',)


def representation_triggered(report):
    return any(i.get('code') == REPRESENTATION_TRIGGER and i.get('status', 'error') == 'error'
               for i in report.get('issues', []))


def b9_repair_prompt(session, report, target, response_schema, guidance=None):
    """B3/B5/B8 repair prompt; REPRESENTATION_GUIDANCE only when the report holds the trigger error."""
    extra = REPRESENTATION_GUIDANCE if representation_triggered(report) else ''
    return b3_repair_prompt(session, report, target, response_schema, extra + (guidance or ''))


def b3_contract(original_kind):
    """(prompt contract model, response_format) for a B3 repair, or None for kinds that are never repaired."""
    return B3_CONTRACTS.get(original_kind)


def repair_builder(variant):
    if variant not in VERIFICATION_VARIANTS:
        raise ValueError(f'unknown verification variant {variant!r}')
    if variant in REPRESENTATION_VARIANTS:
        return b9_repair_prompt
    if variant in REPAIR_STRUCTURE:  # B4-B6 and B8 keep B3's repair instruction text unchanged.
        return b3_repair_prompt
    return {'B2': compromise_repair_prompt}.get(variant)


# ---------- B4-B6: repair structure (H04 input, H03 grammar) ----------

# original kind -> H03 grammar. Direct responses have no calculation step: B3's grammar is kept.
CALCULATOR_FORMATS = {PlannedResponse: 'planned_or_insufficient_response_arity'}


def repair_setup(variant, original_kind):
    """Everything verify_m varies for one repair of `original_kind` under `variant`.

    contract None keeps the existing contract/format/kind rule (B1/B2, or a kind never repaired).
    """
    builder = repair_builder(variant)
    setup = dict(prompt_builder=builder, contract=None, response_format=None, allowed_switch=None,
                 input_builder=None)
    if variant not in REPAIR_STRUCTURE:
        return setup
    dedup, calculator = REPAIR_STRUCTURE[variant]
    b3 = b3_contract(original_kind)
    if b3 is not None:
        contract, response_format = b3
        if calculator:
            response_format = CALCULATOR_FORMATS.get(original_kind, response_format)
        setup.update(contract=contract, response_format=response_format, allowed_switch=InsufficientResponse)
    if dedup:
        from .repair_input import deduplicated_repair_input
        setup['input_builder'] = deduplicated_repair_input
    return setup


def parser_fix_applied():
    """Functional probe of the shared explanatory-parenthesis parser fix (numbers.py)."""
    found = extract_numbers('Price (approximately $ 1029 ) and (250) .')
    return [(n.value, n.unit) for n in found] == [(1029, '$'), (-250, None)]


class _SampleSession:
    provided = {'sample_row', 'sample_text'}


def _sample_prompts(variant):
    """Rendered repair text for fixed synthetic inputs (plan and direct targets)."""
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
    schema = (lambda kind: B3_CONTRACTS[kind][0]) if variant in REPAIR_STRUCTURE else (lambda kind: kind)
    return [build(_SampleSession(), report, plan_target, schema(PlannedResponse).model_json_schema()),
            build(_SampleSession(), report, direct_target, schema(DirectResponse).model_json_schema())]


def verification_definition(variant):
    """Static, reproducible description of a B condition; its hashes enter the store fingerprint."""
    if variant not in VERIFICATION_VARIANTS:
        raise ValueError(f'unknown verification variant {variant!r}')
    if not parser_fix_applied():
        raise ValueError('explanatory-parenthesis parser fix is not in effect; B1/B2 require it')
    samples = _sample_prompts(variant)
    definition = dict(variant=variant, check_options=check_options(variant),
                      repair_prompt=('existing_plus_insufficient' if variant in REPAIR_STRUCTURE
                                     else {'B2': 'compromise'}.get(variant, 'existing')),
                      parser_fix='explanatory_parenthesis', parser_fix_applied=True,
                      repair_guidance_sha256=hashlib.sha256(dumps(REPAIR_GUIDANCE).encode()).hexdigest(),
                      repair_sample_sha256=hashlib.sha256(dumps(samples).encode()).hexdigest())
    if variant in REPAIR_STRUCTURE:  # Extra keys only for B3+, so stored B1/B2 definitions stay identical.
        from .constrained_decoding import calculator_arity, schema_json
        formats = {kind: repair_setup(variant, kind)['response_format'] for kind in B3_CONTRACTS}
        definition.update(
            repair_transitions={'plan': ['plan', 'insufficient_evidence'],
                                'direct': ['direct', 'insufficient_evidence']},
            repair_grammar_sha256={name: hashlib.sha256(schema_json(name).encode()).hexdigest()
                                   for name in formats.values()},
            repair_contract_sha256={name: hashlib.sha256(dumps(model.model_json_schema()).encode()).hexdigest()
                                    for model, name in B3_CONTRACTS.values()})
        if variant != 'B3':  # B4-B6 only, so the stored B3 definition stays identical.
            dedup, calculator = REPAIR_STRUCTURE[variant]
            from . import repair_input
            definition.update(
                repair_structure=dict(input_dedup=dedup, calculator_grammar=calculator),
                repair_formats={kind.__name__: name for kind, name in formats.items()},
                # Line endings normalized: the same source on Windows and Colab hashes identically.
                repair_input=(dict(builder=repair_input.VERSION, source_sha256=hashlib.sha256(
                    Path(repair_input.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest())
                    if dedup else None),
                repair_operator_arity=calculator_arity() if calculator else None)
    if variant in SCALE_CHECK_VARIANTS:  # B8 only, so every stored B1-B6 definition stays identical.
        from .tools import scale_check
        definition['scale_check'] = dict(code=scale_check.CODE, source_sha256=hashlib.sha256(
            Path(scale_check.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest())
    if variant in REPRESENTATION_VARIANTS:  # B9 only, so the stored B8 definition stays identical.
        definition['repair_supplement'] = dict(trigger=REPRESENTATION_TRIGGER, text=REPRESENTATION_GUIDANCE,
                                               sha256=hashlib.sha256(REPRESENTATION_GUIDANCE.encode()).hexdigest())
    return definition
