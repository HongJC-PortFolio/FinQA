"""Call accounting and exclusive question-level measurements; no framework hooks."""

from dataclasses import dataclass, field
import math
from agents.schemas import ExecutionMetrics


@dataclass(frozen=True)
class CallMetrics:
    model_called: bool
    input_tokens: int | None
    output_tokens: int | None
    input_context_length: int | None
    llm_latency: float

    def __post_init__(self):
        if type(self.model_called) is not bool:
            raise ValueError('model_called must be boolean')
        for value in (self.input_tokens, self.output_tokens, self.input_context_length):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError('token counts must be nonnegative integers or None')
        if type(self.llm_latency) not in (int, float) or not math.isfinite(self.llm_latency) or self.llm_latency < 0:
            raise ValueError('latency must be finite and nonnegative')

    def callback_payload(self):
        """Plain adapter data for a future LangChain callback (not a second counter)."""
        return dict(llm_calls=int(self.model_called), token_usage={
            'prompt_tokens': self.input_tokens, 'completion_tokens': self.output_tokens},
            input_context_length=self.input_context_length, llm_latency=self.llm_latency)


@dataclass
class MetricsAccumulator:
    calls: list[CallMetrics] = field(default_factory=list)

    def add(self, call: CallMetrics):
        self.calls.append(call)

    def coverage(self):
        return dict(input_tokens_unknown=sum(c.input_tokens is None for c in self.calls),
                    output_tokens_unknown=sum(c.model_called and c.output_tokens is None for c in self.calls),
                    attempts=len(self.calls))

    def snapshot(self, *, total_latency: float, tool_latency: float, validation_latency: float,
                 tool_calls: int, repair_count: int, peak_vram: float | None) -> ExecutionMetrics:
        # Schema integer totals contain observed costs only; coverage must accompany
        # them when failures make token counts unavailable. Never invent token counts.
        return ExecutionMetrics(total_latency=total_latency,
            llm_latency=sum((c.llm_latency for c in self.calls), 0.0),
            tool_latency=tool_latency, validation_latency=validation_latency,
            llm_calls=sum(c.model_called for c in self.calls), tool_calls=tool_calls,
            input_tokens=sum(c.input_tokens or 0 for c in self.calls),
            output_tokens=sum(c.output_tokens or 0 for c in self.calls), peak_vram=peak_vram,
            max_context_length=max((c.input_context_length or 0 for c in self.calls), default=0),
            repair_count=repair_count)
