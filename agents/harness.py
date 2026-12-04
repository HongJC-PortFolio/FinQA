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

    def __post_init__(self):
        self.counter = CallCounter()
        # Explicit local manager. No tracing service or API client is configured.
        self.manager = CallbackManager([self.counter, *self.callbacks])

    @property
    def final_only(self):
        return self.attempts >= MAX_LLM_CALLS - 1 or self.tool_calls >= MAX_TOOL_CALLS

    def fail(self, reason):
        self.result = AgentResult(status='failed', answer=None)
        self.reason = reason

    def observe(self, value):
        self.messages.append({'role': 'user', 'content': dumps({'observation': value})})

    def call_llm(self):
        if self.attempts >= MAX_LLM_CALLS:
            self.fail('llm_budget_exhausted')
            return None
        self.attempts += 1
        run = self.manager.on_llm_start({'name': 'QwenEngine'}, [dumps(self.messages)])[0]
        try:
            generated = self.engine.generate(copy.deepcopy(self.messages))
        except Exception as exc:
            # Unexpected adapter exception has unknown costs, not an invented call.
            run.on_llm_error(exc)
            self.history.append(dict(event='system_error', code='engine_exception', message=str(exc), costs_unknown=True))
            self.fail('engine_exception')
            return None
        self.accumulator.add(generated.metrics)
        if generated.metrics.model_called:
            self.provided.update(self.queued_evidence)
            self.queued_evidence.clear()
        response = LLMResult(generations=[[Generation(text=generated.raw_response or '')]],
                             llm_output=asdict(generated.metrics))
        if generated.error:
            run.on_llm_error(RuntimeError(generated.error.message), response=response)
        else:
            run.on_llm_end(response)
        self.history.append(dict(event='llm', attempt=self.attempts, **asdict(generated)))
        if generated.raw_response is not None:
            self.messages.append({'role': 'assistant', 'content': generated.raw_response})
        if generated.error:
            self.fail(generated.error.code)
            return None
        return generated.raw_response or ''

    def dispatch(self, action):
        """Validated allowlisted call; no LLM-supplied question/delivery history."""
        if self.tool_calls >= MAX_TOOL_CALLS:
            return dict(error=dict(code='tool_budget_exhausted', message='No tool executed.'))
        name, args = action.tool, action.arguments
        self.tool_calls += 1
        run = self.manager.on_tool_start({'name': name}, dumps(args))
        started = self.clock()
        try:
            if name == 'search_evidence':
                evidence = tools.search_evidence(self.question, **args)
                output = [e.model_dump() for e in evidence]
                ids = {e.evidence_id for e in evidence}
            elif name == 'read_evidence':
                value = tools.read_evidence(self.question, **args)
                output = value.model_dump()
                ids = {e.evidence_id for e in [value.evidence, value.header, *value.context] if e is not None}
            elif name == 'execute_plan':
                output, ids = tools.execute_plan(**args).model_dump(), set()
            elif name == 'check_inputs':
                output = tools.check_inputs(self.question, provided_evidence_ids=set(self.provided), **args).model_dump()
                ids = set()
            else:
                raise ValueError('Tool not allowlisted')
            elapsed = self.clock() - started
            run.on_tool_end(output)
        except Exception as exc:
            elapsed = self.clock() - started
            output, ids = dict(error=dict(code='tool_exception', message=f'{type(exc).__name__}: {exc}')), set()
            run.on_tool_error(exc)
        if name == 'check_inputs': self.validation_latency += elapsed
        else: self.tool_latency += elapsed
        self.history.append(dict(event='tool', tool=name, arguments=copy.deepcopy(args), output=output, latency=elapsed))
        self.queued_evidence.update(ids)
        return dict(tool=name, result=output)


def finish(session, monitor, started):
    memory = monitor.stop()
    result = session.result or AgentResult(status='failed', answer=None)
    metrics = session.accumulator.snapshot(total_latency=0.0, tool_latency=session.tool_latency,
        validation_latency=session.validation_latency, tool_calls=session.tool_calls, repair_count=0, peak_vram=memory.peak_vram)
    counts = vars(session.counter).copy()
    counts['matches_engine_and_tools'] = (
        counts['llm_calls'] == metrics.llm_calls and counts['tool_calls'] == metrics.tool_calls
        and counts['attempts'] == session.attempts
        and counts['input_tokens'] == metrics.input_tokens and counts['output_tokens'] == metrics.output_tokens)
    coverage = session.accumulator.coverage()
    coverage['unreported_engine_attempts'] = session.attempts - coverage['attempts']
    coverage['calls_complete'] = coverage['unreported_engine_attempts'] == 0
    outcome = AgentRun(session.question.qid, result, session.reason or 'no_final_answer', metrics,
        coverage, memory, counts, copy.deepcopy(session.messages), copy.deepcopy(session.history), sorted(session.provided))
    outcome.metrics = metrics.model_copy(update={'total_latency': session.clock() - started})
    return outcome


def prepare(question, engine, messages, clock, callbacks):
    return Session(QuestionInput.model_validate(question.model_dump()), engine, messages,
                   clock=clock, callbacks=list(callbacks))
