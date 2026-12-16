"""Shared deterministic B checks and one question-wide repair gate."""

import copy
from dataclasses import asdict
from .actions import PlanResponse, PlannedResponse, DirectResponse
from .harness import dumps
from .plan_once import tool_call


def _repair_schema(schema):
    """Remove explanatory annotations only; keep all structural constraints/defaults."""
    if isinstance(schema, list):
        return [_repair_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {}
    for name, value in schema.items():
        if name in ('title', 'description', '$comment', 'examples'):
            continue
        if name in ('properties', '$defs', 'definitions', 'patternProperties'):
            result[name] = {key: _repair_schema(item) for key, item in value.items()}
        elif name in ('default', 'const', 'enum'):
            result[name] = value
        else:
            result[name] = _repair_schema(value)
    return result


def _repair_prompt(session, report, target, response_schema, guidance=None):
    # Both B and M retain the original question, tool evidence and observations in
    # session.messages. provided is updated only after an actual model call.
    schema = _repair_schema(response_schema)
    failures = '\n'.join('- ' + dumps(issue) for issue in report['issues']) or '- No issue details supplied.'
    fields = ', '.join(schema.get('properties', {})) or '(see schema)'
    required = ', '.join(schema.get('required', [])) or '(none)'
    return (
        'ONE REPAIR ONLY\n'
        'Correct the listed failures. Return the ENTIRE corrected response, not a patch or an explanation.\n'
        'Use the original question and evidence already present in this conversation. '
        'Do not search, read more evidence, use outside knowledge, or invent missing values.\n'
        'Available evidence IDs: ' + dumps(sorted(session.provided)) + '\n\n'
        'FAILURES AND AFFECTED FIELDS\n'
        'Each item identifies its code, step/operand/evidence location when known, cause and details. '
        'Unverifiable/blocked items are limitations, not permission to guess.\n' + failures + '\n\n'
        'CURRENT TARGET (contains the errors; do not blindly repeat it)\n' + dumps(target) + '\n\n'
        'REQUIRED RESPONSE FORMAT\n' + (guidance or '') +
        'Top-level fields: ' + fields + '. Required: ' + required + '.\n'
        'Return one JSON object matching the contract below. No tool-action wrapper unless this contract requires it. '
        'Return every step of a corrected plan in order; result operands may reference earlier steps only. '
        'Keep the existing operand kinds, operator arities and answer/status constraints.\n'
        'Contract (annotations removed; constraints retained):\n' + dumps(schema))


def validate(session, *, plan=None, execution=None, final_result=None, direct_operand=None):
    arguments = dict(plan=plan.model_dump() if hasattr(plan, 'model_dump') else plan,
                     final_result=final_result.model_dump() if final_result is not None else None,
                     direct_operand=direct_operand.model_dump() if hasattr(direct_operand, 'model_dump') else direct_operand)
    report = tool_call(session, 'check_inputs', arguments, execution=execution)
    if report is None:
        return None
    status = {'valid': 'passed', 'invalid': 'failed', 'partial': 'partial'}[report['status']]
    session.record(dict(event='automatic_validation', status=status, report=report, repair=session.repair_count))
    return status, report


def request_repair(session, report, *, target, response_schema, llm_needed, tools_needed, response_format=None,
                   guidance=None, prompt_builder=None, input_builder=None):
    """Reserve all work needed to validate a repair, including the B final stage.

    prompt_builder replaces only the repair instruction text (M follow-up B2); None keeps
    the existing _repair_prompt. input_builder (M follow-up B4/B6) builds the model input of this
    call from the full conversation; the conversation itself is kept, and the actual input is
    recorded. Its build time falls inside the repair cost. Budget, history and cost tracking
    are otherwise unchanged.
    """
    if session.repair_count >= 1:
        session.fail('repair_limit_exhausted')
        return None
    if session.attempts + llm_needed > session.llm_limit or session.tool_calls + tools_needed > session.tool_limit:
        session.fail('repair_budget_exhausted')
        return None
    session.repair_count += 1
    session.repair_tracking = dict(call_index=len(session.accumulator.calls), tool_calls=session.tool_calls,
        tool_latency=session.tool_latency, validation_latency=session.validation_latency, started=session.clock())
    build = prompt_builder or _repair_prompt
    session.messages.append({'role': 'user', 'content': build(session, report, target, response_schema, guidance)})
    model_input = None
    if input_builder is not None:
        started = session.clock()
        model_input, removed = input_builder(session.messages)
        session.record(dict(event='repair_input', builder=getattr(input_builder, 'version', None),
            messages=copy.deepcopy(model_input), removed=removed,
            characters_full=sum(len(m['content']) for m in session.messages),
            characters_input=sum(len(m['content']) for m in model_input), build_latency=session.clock()-started))
    before = dict(calls=len(session.accumulator.calls), tools=session.tool_calls, time=session.clock())
    raw = session.call_llm(response_format=response_format, is_repair=True, messages=model_input)
    calls = session.accumulator.calls[before['calls']:]
    session.record(dict(event='repair_llm', target=target, issues=report['issues'],
        calls=[asdict(c) for c in calls], latency=session.clock()-before['time']))
    return raw


def close_repair(session):
    tracking = session.repair_tracking
    if tracking is None:
        return
    calls = session.accumulator.calls[tracking['call_index']:]
    session.record(dict(event='repair_cost', llm_calls=sum(c.model_called for c in calls),
        tool_calls=session.tool_calls-tracking['tool_calls'], input_tokens=sum(c.input_tokens or 0 for c in calls),
        output_tokens=sum(c.output_tokens or 0 for c in calls),
        output_tokens_unknown=sum(c.model_called and c.output_tokens is None for c in calls),
        llm_latency=sum(c.llm_latency for c in calls), tool_latency=session.tool_latency-tracking['tool_latency'],
        validation_latency=session.validation_latency-tracking['validation_latency'],
        elapsed=session.clock()-tracking['started']))
    session.repair_tracking = None


def validate_work(state):
    work, session = state['work'], state['session']
    return validate(session, plan=work.response.plan if isinstance(work.response, PlannedResponse) else None,
        execution=work.execution, final_result=work.candidate,
        direct_operand=work.response.operand if isinstance(work.response, DirectResponse) else None)
