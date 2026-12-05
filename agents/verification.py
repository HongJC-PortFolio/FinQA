"""Shared deterministic B checks and one question-wide repair gate."""

from dataclasses import asdict
from .actions import PlanResponse, PlannedResponse, DirectResponse
from .llm_engine import MAX_LLM_CALLS, MAX_TOOL_CALLS
from .harness import dumps
from .plan_once import tool_call
from experiments.retrieval.retrieval_methods import original_evidence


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


def request_repair(session, report, *, target, response_schema, llm_needed, tools_needed):
    """Reserve all work needed to validate a repair, including the B final stage."""
    if session.repair_count >= 1:
        session.fail('repair_limit_exhausted')
        return None
    if session.attempts + llm_needed > MAX_LLM_CALLS or session.tool_calls + tools_needed > MAX_TOOL_CALLS:
        session.fail('repair_budget_exhausted')
        return None
    session.repair_count += 1
    session.repair_tracking = dict(call_index=len(session.accumulator.calls), tool_calls=session.tool_calls,
        tool_latency=session.tool_latency, validation_latency=session.validation_latency, started=session.clock())
    payload = dict(question=session.question.question, qid=session.question.qid,
        evidence=[e.model_dump() for e in original_evidence(session.question) if e.evidence_id in session.provided],
        target=target, errors=report['issues'], response_schema=response_schema,
        instruction='This is the only automatic repair for this question. Correct the entire target. No searches or reads. Use only the evidence already provided. Return only the required JSON; no tools.')
    session.messages.append({'role': 'user', 'content': dumps({'repair_request': payload})})
    before = dict(calls=len(session.accumulator.calls), tools=session.tool_calls, time=session.clock())
    raw = session.call_llm()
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
