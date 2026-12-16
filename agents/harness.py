"""Shared session, budgets, dispatch, metrics and local LangChain callbacks."""

import copy
from dataclasses import asdict, dataclass, field
import json
import time

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import CallbackManager
from langchain_core.outputs import Generation, LLMResult
from . import tools
from .gpu_memory import GpuMemoryMonitor, MemoryResult
from .llm_engine import MAX_LLM_CALLS, MAX_TOOL_CALLS
from .measurement import MetricsAccumulator
from .schemas import AgentResult, ExecutionMetrics, QuestionInput


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


class CallCounter(BaseCallbackHandler):
    """Starts count attempts; terminal events count actual Engine generate calls."""
    raise_error = True

    def __init__(self):
        self.attempts = self.llm_calls = self.tool_calls = 0
        self.input_tokens = self.output_tokens = 0
        self.llm_errors = self.tool_errors = 0

    def on_llm_start(self, serialized, prompts, **kwargs): self.attempts += len(prompts)

    def _record(self, response):
        data = response.llm_output
        self.llm_calls += int(data['model_called'])
        self.input_tokens += data['input_tokens'] or 0
        self.output_tokens += data['output_tokens'] or 0

    def on_llm_end(self, response, **kwargs): self._record(response)

    def on_llm_error(self, error, **kwargs):
        self.llm_errors += 1
        if kwargs.get('response') is not None: self._record(kwargs['response'])

    def on_tool_start(self, serialized, input_str, **kwargs): self.tool_calls += 1
    def on_tool_error(self, error, **kwargs): self.tool_errors += 1


@dataclass
class AgentRun:
    qid: str
    result: AgentResult
    termination_reason: str
    metrics: ExecutionMetrics
    coverage: dict
    memory: MemoryResult
    callback_counts: dict
    messages: list[dict]
    history: list[dict]
    provided_evidence_ids: list[str]

    def to_dict(self):
        return dict(qid=self.qid, result=self.result.model_dump(), termination_reason=self.termination_reason,
            metrics=self.metrics.model_dump(), coverage=self.coverage, memory=asdict(self.memory),
            callback_counts=self.callback_counts, messages=self.messages, history=self.history,
            provided_evidence_ids=self.provided_evidence_ids)


@dataclass
class Session:
    question: QuestionInput
    engine: object
    messages: list[dict]
    clock: object = time.perf_counter
    callbacks: list = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    provided: set[str] = field(default_factory=set)
    queued_evidence: set[str] = field(default_factory=set)
    accumulator: MetricsAccumulator = field(default_factory=MetricsAccumulator)
    attempts: int = 0
    tool_calls: int = 0
    tool_latency: float = 0.0
    validation_latency: float = 0.0
    result: AgentResult | None = None
    reason: str | None = None
    pending: object = None
    experiment: bool = True
    repair_count: int = 0
    last_execution: object = None
    last_checked_execution: object = None
    repair_tracking: dict | None = None
    # Per-question ceilings. Defaults are the shared 8/8 budget; only the V3 P1+B
    # post-answer check raises them, after the ReAct phase has finished.
    llm_limit: int = MAX_LLM_CALLS
    tool_limit: int = MAX_TOOL_CALLS
    # Host-set check_inputs options (M follow-up B1/B2 only). Empty keeps the existing checks.
    check_options: dict = field(default_factory=dict)

    def __post_init__(self):
        self.counter = CallCounter() if self.experiment else None
        # Explicit local manager. No tracing service or API client is configured.
        self.manager = CallbackManager([self.counter, *self.callbacks]) if self.experiment else None

    def record(self, event):
        if self.experiment:
            self.history.append(event)

    @property
    def final_only(self):
        return self.attempts >= self.llm_limit - 1 or self.tool_calls >= self.tool_limit

    def fail(self, reason):
        self.result = AgentResult(status='failed', answer=None)
        self.reason = reason

    def observe(self, value):
        self.messages.append({'role': 'user', 'content': dumps({'observation': value})})

    def call_llm(self, *, response_format: str | None = None, is_repair: bool = False, messages=None):
        # messages: the actual model input when it differs from the conversation (M follow-up B4/B6
        # repair only). The engine and callbacks receive it; self.messages stays the full history.
        if self.attempts >= self.llm_limit:
            self.fail('llm_budget_exhausted')
            return None
        self.attempts += 1
        model_input = self.messages if messages is None else messages
        engine_constrained = bool(getattr(self.engine, 'constrained_decoding', False))
        repair_constrained = bool(getattr(self.engine, 'constrained_repair', True))
        use_constraint = response_format is not None and engine_constrained and (not is_repair or repair_constrained)
        run = self.manager.on_llm_start({'name': 'QwenEngine'}, [dumps(model_input)])[0] if self.manager else None
        try:
            if use_constraint:
                generated = self.engine.generate(copy.deepcopy(model_input), response_format=response_format)
            else:
                generated = self.engine.generate(copy.deepcopy(model_input))
        except Exception as exc:
            # Unexpected adapter exception has unknown costs, not an invented call.
            if run: run.on_llm_error(exc)
            self.record(dict(event='system_error', code='engine_exception', message=str(exc), costs_unknown=True))
            self.fail('engine_exception')
            return None
        self.accumulator.add(generated.metrics)
        if generated.metrics.model_called:
            self.provided.update(self.queued_evidence)
            self.queued_evidence.clear()
        response = LLMResult(generations=[[Generation(text=generated.raw_response or '')]],
                             llm_output=asdict(generated.metrics))
        if generated.error and run:
            run.on_llm_error(RuntimeError(generated.error.message), response=response)
        elif run:
            run.on_llm_end(response)
        event = dict(event='llm', attempt=self.attempts, **asdict(generated))
        if use_constraint:
            event['constrained_format'] = response_format
        self.record(event)
        if generated.raw_response is not None:
            self.messages.append({'role': 'assistant', 'content': generated.raw_response})
        if generated.error:
            self.fail(generated.error.code)
            return None
        return generated.raw_response or ''

    def dispatch(self, action, *, host_execution=None):
        """Validated allowlisted call; no LLM-supplied question/delivery history."""
        if self.tool_calls >= self.tool_limit:
            return dict(error=dict(code='tool_budget_exhausted', message='No tool executed.'))
        name, args = action.tool, action.arguments
        self.tool_calls += 1
        run = self.manager.on_tool_start({'name': name}, dumps(args)) if self.manager else None
        started = self.clock()
        processed_count = None
        try:
            if name == 'search_evidence':
                evidence = tools.search_evidence(self.question, **args)
                output = [e.model_dump() for e in evidence]
                ids = {e.evidence_id for e in evidence}
            elif name == 'read_evidence':
                value = tools.read_evidence(self.question, **args)
                output = value.model_dump()
                if isinstance(value.evidence, list):
                    ids = {e.evidence_id for e in value.evidence}
                    processed_count = value.processed_count
                else:
                    ids = {e.evidence_id for e in [value.evidence, value.header, *value.context] if e is not None}
                    processed_count = 1
            elif name == 'execute_plan':
                self.last_execution = tools.execute_plan(**args)
                output, ids = self.last_execution.model_dump(), set()
            elif name == 'check_inputs':
                if host_execution is None and args.get('plan') is not None:
                    from .tools.execute_plan import verify_execution_record
                    for candidate in (self.last_execution, self.last_checked_execution):
                        if verify_execution_record(args['plan'], candidate):
                            host_execution = candidate
                            break
                trusted = {'execution': host_execution} if host_execution is not None else {}
                checked = tools.check_inputs(self.question, provided_evidence_ids=set(self.provided), **args, **trusted,
                                             **self.check_options)
                self.last_checked_execution = checked.execution
                output = checked.model_dump()
                ids = set()
            else:
                raise ValueError('Tool not allowlisted')
            elapsed = self.clock() - started
            if run: run.on_tool_end(output)
        except Exception as exc:
            elapsed = self.clock() - started
            output, ids = dict(error=dict(code='tool_exception', message=f'{type(exc).__name__}: {exc}')), set()
            if run: run.on_tool_error(exc)
        if name == 'check_inputs': self.validation_latency += elapsed
        else: self.tool_latency += elapsed
        self.record(dict(event='tool', tool=name, arguments=copy.deepcopy(args), output=output,
                         latency=elapsed, processed_evidence_count=processed_count))
        self.queued_evidence.update(ids)
        return dict(tool=name, result=output)


def finish(session, monitor, started):
    if session.repair_tracking is not None:
        from .verification import close_repair
        close_repair(session)
    memory = monitor.stop()
    result = session.result or AgentResult(status='failed', answer=None)
    metrics = session.accumulator.snapshot(total_latency=0.0, tool_latency=session.tool_latency,
        validation_latency=session.validation_latency, tool_calls=session.tool_calls, repair_count=session.repair_count, peak_vram=memory.peak_vram)
    counts = vars(session.counter).copy() if session.counter else {}
    if session.counter:
        counts['matches_engine_and_tools'] = (
            counts['llm_calls'] == metrics.llm_calls and counts['tool_calls'] == metrics.tool_calls
            and counts['attempts'] == session.attempts
            and counts['input_tokens'] == metrics.input_tokens and counts['output_tokens'] == metrics.output_tokens)
    coverage = session.accumulator.coverage()
    coverage['unreported_engine_attempts'] = session.attempts - coverage['attempts']
    coverage['calls_complete'] = coverage['unreported_engine_attempts'] == 0
    outcome = AgentRun(session.question.qid, result, session.reason or 'no_final_answer', metrics,
        coverage, memory, counts, copy.deepcopy(session.messages) if session.experiment else [],
        copy.deepcopy(session.history), sorted(session.provided))
    outcome.metrics = metrics.model_copy(update={'total_latency': session.clock() - started})
    return outcome


def prepare(question, engine, messages, clock, callbacks, experiment=True):
    return Session(QuestionInput.model_validate(question.model_dump()), engine, messages,
                   clock=clock, callbacks=list(callbacks), experiment=experiment)


class UnobservedMemory:
    def start(self): return self
    def stop(self): return MemoryResult(errors=['experiment memory sampling disabled'])


def memory_for(experiment, monitor):
    return (monitor if monitor is not None else GpuMemoryMonitor()) if experiment else UnobservedMemory()
