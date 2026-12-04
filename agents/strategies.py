"""P1+B and M share checks/repair; M reuses the plan-once A graph."""

from dataclasses import dataclass
import time
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langsmith import tracing_context
from .actions import FinalAction, PlanResponse, PlannedResponse, CheckArgs, parse_action
from .harness import Session, prepare, finish, memory_for
from .p1 import build_p1_messages, decide
from .plan_once import run_plan_once, execute_node, parse_response, tool_call
from .verification import validate, validate_work, request_repair, close_repair
from .output_parser import normalize_output, validate_schema


def verify_m(state):
    session, work = state['session'], state['work']
    checked = validate_work(state)
    if checked is None or checked[0] != 'failed':
        return state
    original_kind = type(work.response)
    raw = request_repair(session, checked[1], target=work.response.model_dump(),
        response_schema=original_kind.model_json_schema(), llm_needed=1, tools_needed=2)
    if raw is None:
        return state
    work.response = parse_response(session, raw)
    if work.response is None:
        return state
    if type(work.response) is not original_kind:
        session.fail('repair_execution_kind_changed')
        return state
    execute_node(state)
    if session.result is not None:
        return state
    checked = validate_work(state)
    if checked is not None and checked[0] == 'failed':
        session.fail('repair_validation_failed')
    close_repair(session)
    return state


def run_m(question, engine, *, experiment=True, memory_monitor=None, callbacks=(), clock=time.perf_counter):
    return run_plan_once(question, engine, verification_node=verify_m, experiment=experiment,
                         memory_monitor=memory_monitor, callbacks=callbacks, clock=clock)


@dataclass
class ReactWork:
    plan: dict | None = None
    execution: object = None


class BState(TypedDict):
    session: Session
    work: ReactWork


def final_check(state, candidate):
    session, work = state['session'], state['work']
    # A non-answer does not assert that the last numerical plan is its answer.
    use_plan = candidate.status == 'answered' and work.plan is not None
    return validate(session, plan=work.plan if use_plan else None,
                    execution=work.execution if use_plan else None, final_result=candidate)


def b_decide(state):
    session = state['session']
    decide(state)  # Preserve ordinary ReAct JSON/schema error behavior.
    if session.result is None or not (session.reason or '').startswith('llm_final_'):
        return state
    candidate = session.result
    session.result = None
    checked = final_check(state, candidate)
    if checked is None:
        return state
    if checked[0] == 'failed':
        raw = request_repair(session, checked[1], target={'plan': state['work'].plan, 'final_result': candidate.model_dump()},
            response_schema=FinalAction.model_json_schema(), llm_needed=1, tools_needed=1)
        if raw is None:
            return state
        started = session.clock()
        action, error = parse_action(raw, record=session.record)
        session.validation_latency += session.clock()-started
        if error or not isinstance(action, FinalAction):
            session.record(dict(event='repair_output_error', error=error, raw_response=raw))
            session.fail('repair_output_failure')
            return state
        candidate = action.result  # The LLM, never Python, replaces its final answer.
        checked = final_check(state, candidate)
        if checked is None:
            return state
        if checked[0] == 'failed':
            session.fail('repair_validation_failed')
            return state
        close_repair(session)
    session.result, session.reason = candidate, 'validated_final_' + candidate.status
    return state


def b_tool(state):
    session, work = state['session'], state['work']
    action = session.pending
    session.pending = None
    output = tool_call(session, action.tool, action.arguments)
    if output is None:
        return state
    if action.tool == 'check_inputs':
        work.plan, work.execution = action.arguments.get('plan'), session.last_checked_execution
        if output['status'] == 'invalid':
            # A voluntarily requested check must not become an uncounted repair path.
            raw = request_repair(session, output, target=action.arguments,
                response_schema=CheckArgs.model_json_schema(), llm_needed=2, tools_needed=2)
            if raw is None:
                return state
            started = session.clock()
            parsed = normalize_output(raw, profile='check_args', validator=lambda p: validate_schema(p, CheckArgs), record=session.record)
            session.validation_latency += session.clock()-started
            if parsed.error_code:
                session.record(dict(event='repair_output_error', code=parsed.error_code, message=parsed.message))
                session.fail('repair_output_failure')
                return state
            output = tool_call(session, 'check_inputs', parsed.value.model_dump())
            if output is None:
                return state
            work.plan = parsed.value.plan.model_dump() if parsed.value.plan is not None else None
            work.execution = session.last_checked_execution
            if output['status'] == 'invalid':
                session.fail('repair_validation_failed')
            close_repair(session)
        return state
    if action.tool != 'execute_plan':
        return state
    work.plan, work.execution = action.arguments['plan'], session.last_execution
    checked = validate(session, plan=work.plan, execution=work.execution)
    if checked is None or checked[0] != 'failed':
        return state
    raw = request_repair(session, checked[1], target={'plan': work.plan},
        response_schema=PlannedResponse.model_json_schema(), llm_needed=2, tools_needed=3)
    if raw is None:
        return state
    repaired = parse_response(session, raw)
    if repaired is None:
        return state
    if not isinstance(repaired, PlannedResponse):
        session.fail('repair_requires_entire_plan')
        return state
    work.plan = repaired.plan.model_dump()
    output = tool_call(session, 'execute_plan', {'plan': work.plan})
    if output is None:
        return state
    work.execution = session.last_execution
    checked = validate(session, plan=work.plan, execution=work.execution)
    if checked is not None and checked[0] == 'failed':
        session.fail('repair_validation_failed')
    close_repair(session)
    return state


def build_b_graph():
    graph = StateGraph(BState)
    graph.add_node('decide', b_decide)
    graph.add_node('tool', b_tool)
    graph.add_edge(START, 'decide')
    graph.add_conditional_edges('decide', lambda s: END if s['session'].result is not None else
                               'tool' if s['session'].pending is not None else 'decide')
    graph.add_conditional_edges('tool', lambda s: END if s['session'].result is not None else 'decide')
    return graph.compile()


def run_p1_b(question, engine, *, experiment=True, memory_monitor=None, callbacks=(), clock=time.perf_counter):
    started = clock()
    messages = build_p1_messages(question)
    messages[0]['content'] += '\nCalculation executions and final outputs are checked deterministically. There is at most one automatic repair for the entire question; no new search/read is allowed during that repair. Validation also consumes the shared tool budget.'
    session = prepare(question, engine, messages, clock, callbacks, experiment)
    monitor = memory_for(experiment, memory_monitor)
    monitor.start()
    try:
        with tracing_context(enabled=False):
            build_b_graph().invoke({'session': session, 'work': ReactWork()},
                                  config={'recursion_limit': 32, 'callbacks': session.manager})
    except Exception as exc:
        session.record(dict(event='system_error', code='harness_exception', message=str(exc)))
        session.fail('harness_exception')
    finally:
        outcome = finish(session, monitor, started)
    return outcome
