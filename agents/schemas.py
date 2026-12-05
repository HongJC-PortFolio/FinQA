"""Structural contracts only; no execution, extraction, or strategy-B checks.

Calculation plan field names are a provisional structured representation, not
an approved execution dialect. See docs/schemas.md for unresolved policies.
"""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Number = int | float
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]
Identifier = Annotated[str, Field(min_length=1)]


class TextEvidence(SchemaModel):
    id: str
    part: Literal["pre", "post"]
    sent: str


class TableEvidence(SchemaModel):
    id: str
    cells: list[str]


class QuestionInput(SchemaModel):
    qid: str
    question: str
    text: list[TextEvidence]
    table: list[TableEvidence]

    @model_validator(mode="after")
    def unique_evidence_ids(self) -> Self:
        ids = [item.id for item in [*self.text, *self.table]]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence IDs must be unique across text and table")
        return self


class Evidence(SchemaModel):
    evidence_id: str
    source_type: Literal["table", "text"]
    raw_content: str | list[str]

    @model_validator(mode="after")
    def matching_content_type(self) -> Self:
        expected = list if self.source_type == "table" else str
        if not isinstance(self.raw_content, expected):
            raise ValueError("table content must be cells; text content must be a sentence")
        return self


class DocumentOperand(SchemaModel):
    """Caller-supplied number and original row/sentence ID; no value matching.

    Cell/span selectors are deferred until reference syntax is agreed upon.
    """

    kind: Literal["document"]
    value: Number
    evidence_id: Identifier


class ConstantOperand(SchemaModel):
    """Represent a constant; structural acceptance does not authorize its use."""

    kind: Literal["constant"]
    value: Number


class ResultOperand(SchemaModel):
    kind: Literal["result"]
    step_id: Identifier


Operand = Annotated[
    DocumentOperand | ConstantOperand | ResultOperand,
    Field(discriminator="kind"),
]


class CalculationStep(SchemaModel):
    step_id: Identifier
    operator: Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]
    operands: Annotated[list[Operand], Field(min_length=1)]


class CalculationPlan(SchemaModel):
    steps: Annotated[list[CalculationStep], Field(min_length=1)]

    @model_validator(mode="after")
    def preceding_results_only(self) -> Self:
        seen: set[str] = set()
        for step in self.steps:
            if step.step_id in seen:
                raise ValueError("step IDs must be unique")
            for operand in step.operands:
                if isinstance(operand, ResultOperand) and operand.step_id not in seen:
                    raise ValueError("result references must target an earlier step")
            seen.add(step.step_id)
        return self


class AgentResult(SchemaModel):
    status: Literal["answered", "insufficient_evidence", "failed"]
    answer: Number | Literal["yes", "no"] | None
    unit: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    calculation_summary: str | None = None

    @model_validator(mode="after")
    def answer_matches_status(self) -> Self:
        if self.status == "answered" and self.answer is None:
            raise ValueError("answered requires a numeric or yes/no answer")
        if self.status != "answered" and self.answer is not None:
            raise ValueError("non-answered statuses require a null answer")
        return self


class ExecutionMetrics(SchemaModel):
    """Cumulative per-question measurements, including repair work.

    Latencies are seconds. llm/tool/validation latency are exclusive categories:
    validation work is excluded from tool_latency, including validation called
    through a tool. total_latency is elapsed wall time, not their enforced sum.
    peak_vram is MB; null means unavailable or no GPU, distinct from measured 0.
    Counters are required so missing instrumentation is not silently zeroed.
    repair_count is not capped here; strategy B owns its one-repair policy.
    """

    total_latency: NonNegativeFloat
    llm_latency: NonNegativeFloat
    tool_latency: NonNegativeFloat
    validation_latency: NonNegativeFloat
    llm_calls: NonNegativeInt
    tool_calls: NonNegativeInt
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    peak_vram: NonNegativeFloat | None
    max_context_length: NonNegativeInt
    repair_count: NonNegativeInt
