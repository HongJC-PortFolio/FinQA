"""P1+B and M share checks/repair; M reuses the plan-once A graph.

V3 P1+B: the ReAct phase is exactly P1 (same prompt, budget and graph steps). Only after
P1 commits to a final answer does B run once, mirroring M: check the final answer with the
last calculation, and on failure allow one repair (re-plan + re-execute, or a new final
answer), then re-check. The post-answer check has its own fixed budget so it can never
change the ReAct trajectory.
"""

from dataclasses import dataclass
import copy
import time
from typing import Annotated, Literal, TypedDict
from pydantic import Field, RootModel
from langgraph.graph import StateGraph, START, END
from langsmith import tracing_context
from .actions import FinalAction, PlanArgs, PlannedResponse, DirectResponse, InsufficientResponse, ToolAction, parse_action
from .harness import Session, prepare, finish, memory_for
from .p1 import build_p1_messages, decide
from .plan_once import run_plan_once, execute_node, parse_response, tool_call
from .schemas import SchemaModel
from .verification import validate, validate_work, request_repair, close_repair
from .tools.execute_plan import verify_execution_record


def verify_m(state):
    session, work = state['session'], state['work']
    checked = validate_work(state)
    if checked is None or checked[0] != 'failed':
        return state
    original_kind = type(work.response)
    repair_format = ('planned_response' if original_kind is PlannedResponse
                     else 'direct_response' if original_kind is DirectResponse
                     else 'plan_response')
    contract = original_kind
    builder = allowed_switch = input_builder = None
    if work.verification_variant is not None:  # M follow-up B1-B6; B1 keeps the existing prompt.
        from .verification_variants import repair_setup
        setup = repair_setup(work.verification_variant, original_kind)
        builder, input_builder = setup['prompt_builder'], setup['input_builder']
        if setup['contract'] is not None:  # B3+: same union for prompt contract and the kind check below;
            contract, repair_format = setup['contract'], setup['response_format']  # grammar = union or its
            allowed_switch = setup['allowed_switch']                               # H03 subset (B5/B6).
    raw = request_repair(session, checked[1], target=work.response.model_dump(),
        response_schema=contract.model_json_schema(), llm_needed=1, tools_needed=2,
        response_format=repair_format, prompt_builder=builder, input_builder=input_builder)
    if raw is None:
        return state
    work.response = parse_response(session, raw)
    if work.response is None:
        return state
    if type(work.response) is not original_kind and type(work.response) is not allowed_switch:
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


def run_m(question, engine, *, experiment=True, memory_monitor=None, callbacks=(), clock=time.perf_counter,
          prompt_variant=None, verification_variant=None):
    # prompt_variant (A0-A3) changes only the initial plan prompt; verification_variant (B1-B6) only the
    # check option and the one repair (agents/verification_variants.py). None keeps the existing M exactly.
    return run_plan_once(question, engine, verification_node=verify_m, experiment=experiment,
                         memory_monitor=memory_monitor, callbacks=callbacks, clock=clock,
                         prompt_variant=prompt_variant, verification_variant=verification_variant)


@dataclass
class ReactWork:
    """Last calculation pair seen during the ReAct phase (bookkeeping only)."""
    plan: dict | None = None
    execution: object = None


class BState(TypedDict):
    session: Session
    work: ReactWork


# Fixed budget of the post-answer check, granted on top of whatever the ReAct phase used:
# LLM = repair + final answer after a re-executed plan; tools = check + re-execute + re-check.
POST_CHECK_LLM_CALLS = 2
POST_CHECK_TOOL_CALLS = 3

# Dev smoke round 2: the model kept answering 75.34 for a 0.7534246575342466 result, so the exact-match
# check failed again after a correct re-plan. M never hits this (Python copies its result), so B is told once.
# Scoring tolerates unrounded answers (1% relative, percent conversion), so this cannot cost accuracy.
NO_ROUNDING_RULE = ('Copy the last executed result exactly as the answer, without rounding. Only if that result is a '
    'ratio (e.g. 0.7534246575342466) and the question asks for a percentage, answer the result x 100 '
    '(75.34246575342466) with unit "%", still without rounding.')

REPAIRED_PLAN_FINAL_NOTICE = ('The corrected plan was executed; its result is in the previous observation. '
    'This call permits only a final action. No tool may run. Return the final answer to the original question. '
    + NO_ROUNDING_RULE)


# B only (M's repair prompt is unchanged): the union contract has no top-level fields to list, and the real
# model merged both shapes into one object (execute_plan + result), which the strict parser rejects.
POST_CHECK_REPAIR_GUIDANCE = (
    'Choose exactly ONE of these two shapes and return only that JSON object:\n'
    '(1) Re-plan, when the calculation itself is wrong: '
    '{"action":"tool","tool":"execute_plan","arguments":{"plan":{"steps":[...]}}}. '
    'Only these three top-level keys; do NOT add result, calculation_summary or any other key. '
    'The host executes the plan, then asks you for the final answer in a separate call.\n'
    '(2) Corrected final answer, when the plan is right and only the answer value, unit, evidence IDs or status '
    'is wrong: {"action":"final","result":{...}}. Only these two top-level keys.\n'
    'For either shape: ' + NO_ROUNDING_RULE + '\n')


class ExecutePlanRepair(SchemaModel):
    action: Literal['tool']
    tool: Literal['execute_plan']
    arguments: PlanArgs


class PostCheckRepair(RootModel[Annotated[ExecutePlanRepair | FinalAction, Field(discriminator='action')]]):
    """Repair contract: re-plan (host re-executes, then the LLM answers) or a corrected final action."""


def remember_calculation(state, plan, execution):
    """Only a matching host record may replace the pair, including failed executions."""
    if plan is None:
        return True
    snapshot = copy.deepcopy(plan)
    if not verify_execution_record(snapshot, execution):
        state['session'].record(dict(event='system_error', code='calculation_record_mismatch'))
        state['session'].fail('calculation_record_mismatch')
        return False
    state['work'].plan, state['work'].execution = snapshot, execution
    return True


def track_calculation(state, action):
    """Passive bookkeeping after a P1 tool step; never fails or alters the trajectory."""
    if action.tool not in ('execute_plan', 'check_inputs'):
        return
    plan = action.arguments.get('plan')
    if plan is None:
        return
    session = state['session']
    execution = session.last_execution if action.tool == 'execute_plan' else session.last_checked_execution
    snapshot = copy.deepcopy(plan)
    if verify_execution_record(snapshot, execution):
        state['work'].plan, state['work'].execution = snapshot, execution


def final_check(state, candidate):
    session, work = state['session'], state['work']
    # A non-answer does not assert that the last numerical plan is its answer.
    use_plan = candidate.status == 'answered' and work.plan is not None
    return validate(session, plan=work.plan if use_plan else None,
                    execution=work.execution if use_plan else None, final_result=candidate)


def b_tool(state):
    """Identical to P1's tool node, plus passive calculation tracking."""
    session = state['session']
    action = session.pending
    session.observe(session.dispatch(action))
    session.pending = None
    track_calculation(state, action)
    return state


def _repair_output_failure(session, raw, error=None):
    session.record(dict(event='repair_output_error', error=error, raw_response=raw))
    session.fail('repair_output_failure')


def _final_after_replan(session):
    session.messages.append({'role': 'user', 'content': REPAIRED_PLAN_FINAL_NOTICE})
    raw = session.call_llm(response_format='final_action', is_repair=True)
    if raw is None:
        return None
    started = session.clock()
    action, error = parse_action(raw, record=session.record)
    session.validation_latency += session.clock()-started
    if error or not isinstance(action, FinalAction):
        _repair_output_failure(session, raw, error)
        return None
    return action


def _repair(state, candidate, report):
    """One repair, M-style: re-plan -> re-execute -> answer, or a corrected final answer."""
    session, work = state['session'], state['work']
    raw = request_repair(session, report, target={'plan': work.plan, 'final_result': candidate.model_dump()},
        response_schema=PostCheckRepair.model_json_schema(), llm_needed=POST_CHECK_LLM_CALLS,
        tools_needed=POST_CHECK_TOOL_CALLS - 1, response_format='action',
        guidance=POST_CHECK_REPAIR_GUIDANCE)
    if raw is None:
        return None
    started = session.clock()
    action, error = parse_action(raw, record=session.record)
    session.validation_latency += session.clock()-started
    if isinstance(action, ToolAction) and action.tool == 'execute_plan':
        plan = action.arguments['plan']
        if tool_call(session, 'execute_plan', {'plan': plan}) is None:
            return None
        if not remember_calculation(state, plan, session.last_execution):
            return None
        action = _final_after_replan(session)
        if action is None:
            return None
    elif error or not isinstance(action, FinalAction):
        _repair_output_failure(session, raw, error)
        return None
    candidate = action.result  # The LLM, never Python, writes the final answer.
    checked = final_check(state, candidate)
    if checked is None:
        return None
    if checked[0] == 'failed':
        session.fail('repair_validation_failed')
        return None
    close_repair(session)
    return candidate


def b_post_check(state):
    session = state['session']
    candidate = session.result
    session.result = None
    session.llm_limit = session.attempts + POST_CHECK_LLM_CALLS
    session.tool_limit = session.tool_calls + POST_CHECK_TOOL_CALLS
    session.record(dict(event='post_check_start', status=candidate.status,
                        llm_limit=session.llm_limit, tool_limit=session.tool_limit))
    checked = final_check(state, candidate)
    if checked is None:
        return state
    if checked[0] == 'failed':
        candidate = _repair(state, candidate, checked[1])
        if candidate is None:
            return state
    session.result, session.reason = candidate, 'validated_final_' + candidate.status
    return state


def route_decide(state):
    session = state['session']
    if session.result is not None:
        # Only an LLM final answer is checked; harness failures end exactly as in P1.
        return 'post_check' if (session.reason or '').startswith('llm_final_') else END
    return 'tool' if session.pending is not None else 'decide'


def build_b_graph():
    graph = StateGraph(BState)
    graph.add_node('decide', decide)
    graph.add_node('tool', b_tool)
    graph.add_node('post_check', b_post_check)
    graph.add_edge(START, 'decide')
    graph.add_conditional_edges('decide', route_decide, {'tool': 'tool', 'decide': 'decide', 'post_check': 'post_check', END: END})
    graph.add_edge('tool', 'decide')
    graph.add_edge('post_check', END)
    return graph.compile()


def run_p1_b(question, engine, *, experiment=True, memory_monitor=None, callbacks=(), clock=time.perf_counter):
    started = clock()
    # Same messages as P1: the check is invisible to the ReAct phase, like M's to P1+A.
    session = prepare(question, engine, build_p1_messages(question), clock, callbacks, experiment)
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
