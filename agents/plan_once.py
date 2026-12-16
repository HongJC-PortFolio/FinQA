"""Shared A/M plan-once path; numerical answers are assembled from execution."""

from dataclasses import dataclass
import time
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langsmith import tracing_context
from .actions import PlanResponse, PlannedResponse, DirectResponse, InsufficientResponse, ToolAction
from .harness import Session, dumps, prepare, finish, memory_for
from .output_parser import normalize_output, validate_schema
from .schemas import AgentResult
from .tools.models import ExecutionResult
from .prompt_policy import ANSWER_POLICY, PLAN_OUTPUT_RULES


def prompt_schema():
    """PlanResponse contract for the prompt: annotations removed, all constraints kept.

    Reuses the 4-2 annotation filter (title/description/$comment/examples only). Imported
    lazily because verification imports tool_call from this module.
    """
    from .verification import _repair_schema
    return _repair_schema(PlanResponse.model_json_schema())


def planning_messages(question):
    return [{'role': 'system', 'content': '''Use only the supplied document evidence. Do not estimate missing values
or use outside knowledge. Return one JSON response matching the schema. Build the entire
ordered CalculationPlan at once, or select a document value directly without unnecessary arithmetic,
or declare insufficient_evidence. Use existing binary add/subtract/multiply/divide/power/greater/less/
equal/max/min/log (argument, base), unary sqrt/abs. Comparisons yield yes/no.
Preserve displayed numbers and explicit units; plan conversions explicitly. Do not round intermediate results.
Python will execute the plan and assemble the final answer; do not generate a second final answer.
Schema: ''' + dumps(prompt_schema()) + '\n' + ANSWER_POLICY + '\n' + PLAN_OUTPUT_RULES}, {'role': 'user', 'content': question.question}]


def parse_response(session, raw):
    started = session.clock()
    parsed = normalize_output(raw, profile='plan', validator=lambda p: validate_schema(p, PlanResponse), record=session.record)
    session.validation_latency += session.clock() - started
    if parsed.error_code:
        session.record(dict(event='plan_output_error', code=parsed.error_code, message=parsed.message, incomplete=parsed.incomplete))
        session.fail(parsed.error_code)
        return None
    session.record(dict(event='plan', response=parsed.value.root.model_dump(), repair=session.repair_count))
    return parsed.value.root


def tool_call(session, name, arguments, *, execution=None):
    if session.tool_calls >= session.tool_limit:
        session.fail('required_tool_budget_exhausted')
        return None
    output = session.dispatch(ToolAction(action='tool', tool=name, arguments=arguments), host_execution=execution)
    session.observe(output)
    result = output.get('result')
    if output.get('error') or (isinstance(result, dict) and result.get('error')):
        session.fail('tool_execution_failure')
        return None
    return result


def assemble(response, execution=None):
    if isinstance(response, InsufficientResponse):
        return AgentResult(status='insufficient_evidence', answer=None)
    if isinstance(response, DirectResponse):
        return AgentResult(status='answered', answer=response.operand.value, unit=response.unit,
            evidence_ids=[response.operand.evidence_id],
            calculation_summary=dumps(dict(kind='direct', operand=response.operand.model_dump())))
    used = []
    for step, record in zip(response.plan.steps, execution.steps):
        if record.status == 'ok':
            for operand in step.operands:
                if operand.kind == 'document' and operand.evidence_id not in used:
                    used.append(operand.evidence_id)
    return AgentResult(status='answered' if execution.status == 'ok' else 'failed', answer=execution.result,
        unit=response.unit, evidence_ids=used,
        calculation_summary=dumps([r.model_dump() for r in execution.steps]))


@dataclass
class PlanWork:
    response: object = None
    execution: ExecutionResult | None = None
    candidate: AgentResult | None = None
    # Prompt-variant experiment only: log the pre-verification candidate. Off by default.
    record_initial: bool = False
    # M follow-up experiment only (agents/verification_variants.py: B1-B6). None = existing M.
    verification_variant: str | None = None


class PlanState(TypedDict):
    session: Session
    work: PlanWork


def retrieve(state):
    session = state['session']
    found = tool_call(session, 'search_evidence', {'query': session.question.question})
    if found is not None:
        tool_call(session, 'read_evidence', {'evidence_ids': [e['evidence_id'] for e in found]})
    return state


def plan_node(state):
    raw = state['session'].call_llm(response_format='plan_response')
    if raw is not None:
        state['work'].response = parse_response(state['session'], raw)
    return state


def execute_node(state):
    session, work = state['session'], state['work']
    work.execution = None
    if isinstance(work.response, PlannedResponse):
        output = tool_call(session, 'execute_plan', {'plan': work.response.plan.model_dump()})
        if output is None:
            return state
        work.execution = session.last_execution
    work.candidate = assemble(work.response, work.execution)
    if work.record_initial and session.repair_count == 0:
        # Snapshot before verification/repair; later events never modify this history entry.
        session.record(dict(event='initial_result', response_kind=work.response.kind,
            execution_status=work.execution.status if work.execution is not None else None,
            result=work.candidate.model_dump()))
    return state


def complete(state):
    session, work = state['session'], state['work']
    session.result = work.candidate
    session.reason = 'plan_execution_failed' if work.candidate.status == 'failed' else 'plan_once_' + work.candidate.status
    return state


def build_plan_graph(verification_node=None):
    graph = StateGraph(PlanState)
    graph.add_node('retrieve', retrieve)
    graph.add_node('plan', plan_node)
    graph.add_node('execute', execute_node)
    graph.add_node('complete', complete)
    graph.add_edge(START, 'retrieve')
    graph.add_conditional_edges('retrieve', lambda s: END if s['session'].result is not None else 'plan')
    graph.add_conditional_edges('plan', lambda s: END if s['session'].result is not None else 'execute')
    if verification_node is None:
        graph.add_conditional_edges('execute', lambda s: END if s['session'].result is not None else 'complete')
    else:
        graph.add_node('verify', verification_node)
        graph.add_conditional_edges('execute', lambda s: END if s['session'].result is not None else 'verify')
        graph.add_conditional_edges('verify', lambda s: END if s['session'].result is not None else 'complete')
    graph.add_edge('complete', END)
    return graph.compile()


def run_plan_once(question, engine, *, verification_node=None, experiment=True, memory_monitor=None,
                  callbacks=(), clock=time.perf_counter, prompt_variant=None, verification_variant=None):
    started = clock()
    if prompt_variant is None:
        messages = planning_messages(question)
    else:  # Exploratory initial-prompt experiment (agents/prompt_variants.py).
        from .prompt_variants import variant_messages
        messages = variant_messages(question, prompt_variant)
    if verification_variant is not None:
        from .verification_variants import VERIFICATION_VARIANTS, check_options
        if verification_variant not in VERIFICATION_VARIANTS or verification_node is None:
            raise ValueError('verification_variant requires M verification and one of ' + '/'.join(VERIFICATION_VARIANTS))
    session = prepare(question, engine, messages, clock, callbacks, experiment)
    if verification_variant is not None:
        # Host-owned option: never part of the LLM-visible messages or tool arguments.
        session.check_options = check_options(verification_variant)
    monitor = memory_for(experiment, memory_monitor)
    monitor.start()
    try:
        with tracing_context(enabled=False):
            build_plan_graph(verification_node).invoke(
                {'session': session, 'work': PlanWork(record_initial=prompt_variant is not None or verification_variant is not None,
                                                      verification_variant=verification_variant)},
                config={'recursion_limit': 16, 'callbacks': session.manager})
    except Exception as exc:
        session.record(dict(event='system_error', code='harness_exception', message=str(exc)))
        session.fail('harness_exception')
    finally:
        outcome = finish(session, monitor, started)
    return outcome


def run_p1_a(question, engine, *, experiment=True, memory_monitor=None, callbacks=(), clock=time.perf_counter):
    return run_plan_once(question, engine, experiment=experiment, memory_monitor=memory_monitor, callbacks=callbacks, clock=clock)
