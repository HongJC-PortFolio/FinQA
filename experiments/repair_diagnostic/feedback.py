"""C0 / R0 / R1 / R2 / CTRL inputs on the existing M + B5 path (diagnostic experiment only).

Shared context (identical for every condition), built with the existing harness and tools:
  A1 planning messages (agents.prompt_variants.variant_messages) -> read_evidence of every original
  evidence ID (one observation; no search step).
C0 then asks the model for the initial plan (one call, existing 'plan_response' grammar).
R0/R1/R2/CTRL instead append the pre-generated initial response as the assistant turn (no model call),
run parse_response -> execute_node (execute_plan) -> validate_work (check_inputs with B5's CHECK_OPTIONS),
and make exactly one repair call through the existing request_repair with B5's contract and grammar.

Repair instruction: the B5 prompt (repair_setup('B5', kind), guidance=None as verify_m) with the fixed
NEUTRAL_REPLACEMENTS applied, so the text no longer asserts that the current response contains errors.
This is a diagnostic-only prompt; agents/verification.py and the operational B5 prompt are unchanged,
so diagnostic R0 is NOT identical to operational B5 repair. Condition-specific text is one block
inserted before 'CURRENT RESPONSE'; nothing else differs between R0, R1 and R2.
"""

import copy
import hashlib
import json
import time

from agents.harness import dumps, prepare
from agents.plan_once import PlanWork, complete, execute_node, parse_response, tool_call
from agents.prompt_variants import prompt_definition, variant_messages
from agents.schemas import QuestionInput
from agents.verification import validate_work
from agents.verification_variants import CHECK_OPTIONS, repair_setup, verification_definition
from experiments.retrieval.retrieval_methods import original_evidence

REPAIR_CONDITIONS = ('R0', 'R1', 'R2')
CONDITIONS = REPAIR_CONDITIONS          # Phase 1 name kept for the preview helpers
PROMPT_VARIANT = 'A1'
VERIFICATION_VARIANT = 'B5'
INITIAL_FORMAT = 'plan_response'        # existing initial-plan grammar (plan_node)

# (operational B5 text, diagnostic text). Each must occur exactly once in a B5 plan-repair prompt.
NEUTRAL_REPLACEMENTS = (
    ('ONE REPAIR ONLY\nCorrect the listed failures. Return the ENTIRE corrected response, not a patch or an explanation.',
     'ONE REVIEW ONLY\nReview the current calculation plan against the question, the supplied evidence and the '
     'feedback below. Preserve the plan if it is correct; otherwise correct the identified issues. '
     'Return the ENTIRE response, not a patch or an explanation.'),
    ('FAILURES AND AFFECTED FIELDS\n', 'AUTOMATIC CHECK FEEDBACK\n'),
    ('CURRENT TARGET (contains the errors; do not blindly repeat it)', 'CURRENT RESPONSE (to be reviewed)'),
    ('If the required values are available, correct the existing response using that evidence.',
     'If the required values are available, keep the existing response if it is correct; otherwise correct it '
     'using that evidence.'),
    ('(1) The entire corrected calculation:', '(1) The entire calculation, unchanged if correct, otherwise corrected:'),
    ('Return every step of a corrected plan in order;', 'Return every step of the plan in order;'),
)
ASSERTIVE_PHRASES = ('contains the errors', 'Correct the listed failures', 'corrected response', 'FAILURES AND',
                     'corrected calculation', 'a corrected plan', 'ONE REPAIR ONLY')
ANCHOR = '\n\nCURRENT RESPONSE ('
DIAGNOSTIC_HEADER = 'DIAGNOSTIC NOTE (additional review information; it does not give the corrected values)'


def raw_response(response):
    """Compact JSON in the key order the model writes (kind, plan/operand, unit)."""
    return json.dumps(response, ensure_ascii=False, separators=(',', ':'))


def neutralize(text):
    for old, new in NEUTRAL_REPLACEMENTS:
        if text.count(old) != 1:
            raise RuntimeError(f'B5 repair prompt changed: {old!r} occurs {text.count(old)} times')
        text = text.replace(old, new)
    return text


def diagnostic_block(item, condition):
    lines = {'R0': [], 'CTRL': [], 'R1': item.oracle_r1, 'R2': item.oracle_r2}[condition]
    return (DIAGNOSTIC_HEADER + '\n' + '\n'.join('- ' + line for line in lines)) if lines else ''


def prompt_builder(item, condition):
    """A request_repair prompt_builder: B5 text -> neutral text -> condition block before CURRENT RESPONSE."""
    block = diagnostic_block(item, condition)

    def build(session, report, target, response_schema, guidance=None):
        base = repair_setup(VERIFICATION_VARIANT, _kind(target))['prompt_builder'](
            session, report, target, response_schema, guidance)
        text = neutralize(base)
        if text.count(ANCHOR) != 1:
            raise RuntimeError('repair prompt anchor not found exactly once')
        if block:
            head, tail = text.split(ANCHOR)
            text = head + '\n\n' + block + ANCHOR + tail
        return text
    return build


def _kind(target):
    from agents.actions import DirectResponse, PlannedResponse
    return DirectResponse if isinstance(target, dict) and target.get('kind') == 'direct' else PlannedResponse


def new_session(item, engine=None, clock=time.perf_counter, options=None):
    """Shared start of every condition: A1 messages + one read_evidence of all original evidence.
    options: check_inputs options (default B5's CHECK_OPTIONS; the B8 follow-up passes check_options('B8'))."""
    question = QuestionInput.model_validate(item.question)
    session = prepare(question, engine, variant_messages(question, PROMPT_VARIANT), clock, (), True)
    session.check_options = dict(CHECK_OPTIONS if options is None else options)
    ids = [e.evidence_id for e in original_evidence(question)]
    tool_call(session, 'read_evidence', {'evidence_ids': ids})
    return session


def build_context(item, response=None, *, engine=None, clock=time.perf_counter, raw=None, options=None):
    """Session up to (not including) the repair instruction, with the pre-generated initial response.

    response defaults to the item's model-facing initial response; the evaluation-only reference
    response is passed only to separate injection-caused issues from pre-existing ones.
    raw: an exact stored model output to use instead (B8 follow-up: the model's own C0 output).
    """
    session = new_session(item, engine, clock, options)
    if raw is None:
        raw = raw_response(item.initial_response if response is None else response)
    # Stand-in for the initial model turn (no model call): appended as the assistant message the model
    # would have produced; provided evidence is released exactly as Session.call_llm does after a call.
    session.messages.append({'role': 'assistant', 'content': raw})
    session.provided.update(session.queued_evidence)
    session.queued_evidence.clear()
    session.record(dict(event='injected_initial', raw_response=raw))
    work = PlanWork(record_initial=True, verification_variant=VERIFICATION_VARIANT)
    state = {'session': session, 'work': work}
    work.response = parse_response(session, raw)
    if work.response is None:
        raise ValueError(f'{item.qid}: pre-generated response does not parse')
    execute_node(state)
    checked = validate_work(state)
    if checked is None:
        raise ValueError(f'{item.qid}: check_inputs did not run')
    return state, checked


def detection(item):
    """Existing check_inputs on the injected plan vs the same item's reference plan (evaluation only)."""
    _, (status, report) = build_context(item)
    _, (ref_status, ref_report) = build_context(item, item.reference_response)
    codes = sorted({i['code'] for i in report['issues'] if i['status'] == 'error'})
    ref_codes = sorted({i['code'] for i in ref_report['issues'] if i['status'] == 'error'})
    caused = sorted(set(codes) - set(ref_codes))
    return dict(status=status, error_codes=codes, reference_status=ref_status, reference_error_codes=ref_codes,
                injection_error_codes=caused, detected_by_injection=status == 'failed' and bool(caused))


def repair_request(state, item, condition):
    """Arguments verify_m would pass to request_repair, with the diagnostic prompt builder."""
    work = state['work']
    setup = repair_setup(VERIFICATION_VARIANT, type(work.response))
    return dict(target=work.response.model_dump(), response_schema=setup['contract'].model_json_schema(),
                llm_needed=1, tools_needed=2, response_format=setup['response_format'],
                prompt_builder=prompt_builder(item, condition))


def build_case(item, condition):
    """CPU preview of one repair condition's model input (what the runner sends). Returns (case, state)."""
    if condition not in REPAIR_CONDITIONS + ('CTRL',):
        raise ValueError(condition)
    state, (status, report) = build_context(item)
    session, work = state['session'], state['work']
    request = repair_request(state, item, condition)
    prompt = request['prompt_builder'](session, report, request['target'], request['response_schema'], None)
    base = repair_setup(VERIFICATION_VARIANT, type(work.response))['prompt_builder'](
        session, report, request['target'], request['response_schema'], None)
    messages = copy.deepcopy(session.messages) + [{'role': 'user', 'content': prompt}]
    return dict(qid=item.qid, condition=condition, messages=messages, operational_prompt=base,
                neutral_prompt=neutralize(base), prompt=prompt, diagnostic=diagnostic_block(item, condition),
                response_format=request['response_format'], contract=repair_setup(
                    VERIFICATION_VARIANT, type(work.response))['contract'].__name__,
                initial_status=status, initial_issue_codes=[i['code'] for i in report['issues']],
                initial_execution=work.execution.model_dump() if work.execution is not None else None,
                initial_answer=work.candidate.model_dump() if work.candidate is not None else None,
                would_repair_in_m=status == 'failed'), state


def post_repair(state, raw):
    """verify_m after the repair call: parse, kind rule, execute, re-check. Sets session.result only on
    the failures verify_m fails on; the caller applies the final acceptance (recheck failed -> failed)."""
    session, work = state['session'], state['work']
    original_kind = type(work.response)
    allowed = repair_setup(VERIFICATION_VARIANT, original_kind)['allowed_switch']
    response = parse_response(session, raw)
    if response is None:
        return dict(parsed=False, kind=None, response=None, execution_status=None, revalidation=None,
                    revalidation_issue_codes=None, candidate=None, failure=session.reason)
    if type(response) is not original_kind and type(response) is not allowed:
        session.fail('repair_execution_kind_changed')
        return dict(parsed=True, kind=response.kind, response=response.model_dump(), execution_status=None,
                    revalidation=None, revalidation_issue_codes=None, candidate=None, failure=session.reason)
    work.response = response
    execute_node(state)
    if session.result is not None:
        return dict(parsed=True, kind=response.kind, response=response.model_dump(), execution_status=None,
                    revalidation=None, revalidation_issue_codes=None, candidate=None, failure=session.reason)
    checked = validate_work(state)
    return dict(parsed=True, kind=response.kind, response=response.model_dump(),
                execution_status=work.execution.status if work.execution is not None else None,
                revalidation=checked[0] if checked else None,
                revalidation_issue_codes=[i['code'] for i in checked[1]['issues']] if checked else None,
                candidate=work.candidate.model_dump() if work.candidate is not None else None,
                failure=session.reason)


def accept(state, outcome):
    """B5 final policy after the repair (verify_m + complete): a re-check 'failed' fails the question
    (repair_validation_failed); otherwise the executed candidate is the result. Returns session.result."""
    session = state['session']
    if session.result is None:
        if outcome['revalidation'] == 'failed':
            session.fail('repair_validation_failed')
        else:
            complete(state)
    return session.result


def apply_repair(state, raw):
    """CPU stand-in for the repair model turn (tests): append the reply, then post_repair."""
    session = state['session']
    session.messages.append({'role': 'assistant', 'content': raw})
    session.repair_count = 1
    return post_repair(state, raw)


def definition():
    """Static description of the diagnostic prompts; enters the store fingerprint."""
    return dict(prompt_variant=PROMPT_VARIANT, prompt=prompt_definition(PROMPT_VARIANT),
                verification_variant=VERIFICATION_VARIANT, verification=verification_definition(VERIFICATION_VARIANT),
                initial_format=INITIAL_FORMAT, repair_format=repair_setup(
                    VERIFICATION_VARIANT, _kind({'kind': 'plan'}))['response_format'],
                neutral_replacements=[list(pair) for pair in NEUTRAL_REPLACEMENTS],
                neutral_replacements_sha256=hashlib.sha256(dumps(NEUTRAL_REPLACEMENTS).encode()).hexdigest(),
                diagnostic_header=DIAGNOSTIC_HEADER, evidence_delivery='read_evidence(all original IDs), no search')
