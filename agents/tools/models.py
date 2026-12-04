"""Tool responses, separate from the existing input contracts."""

from typing import Literal
import math
from pydantic import Field, field_validator, PrivateAttr
from agents.schemas import Evidence, Number, SchemaModel


def diagnostic_snapshot(value):
    """Keep invalid numeric input recognizable in standards-compliant JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return {'invalid_number': str(value)}
    if isinstance(value, int) and value.bit_length() > 4096:
        return {'oversized_integer_bits': value.bit_length()}
    if isinstance(value, dict):
        return {k: diagnostic_snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostic_snapshot(v) for v in value]
    return value


class Issue(SchemaModel):
    code: str
    message: str
    status: Literal['error', 'unverifiable', 'blocked'] = 'error'
    step_id: str | None = None
    operand_index: int | None = None
    evidence_id: str | None = None
    details: dict = Field(default_factory=dict)

    @field_validator('details', mode='before')
    @classmethod
    def safe_details(cls, value):
        return diagnostic_snapshot(value)


class ParsedNumber(SchemaModel):
    raw: str
    value: Number
    unit: str | None = None


class UnitObservation(SchemaModel):
    evidence_id: str
    raw: str
    unit: str


class ReadResult(SchemaModel):
    evidence: Evidence | None = None
    header: Evidence | None = None
    context: list[Evidence] = Field(default_factory=list)
    units: list[UnitObservation] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)


class BatchReadItem(SchemaModel):
    requested_id: str
    evidence_id: str | None = None
    header_id: str | None = None
    context_ids: list[str] = Field(default_factory=list)
    column_bindings: list[dict] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)


class BatchReadResult(SchemaModel):
    requested_ids: list[str]
    processed_count: int
    evidence: list[Evidence]
    items: list[BatchReadItem]
    units: list[UnitObservation]


class StepResult(SchemaModel):
    step_id: str
    operator: str
    inputs: list[Number | str | None] = Field(default_factory=list)
    status: Literal['ok', 'error', 'blocked']
    result: Number | Literal['yes', 'no'] | None = None
    issues: list[Issue] = Field(default_factory=list)


class ExecutionResult(SchemaModel):
    _receipt: str | None = PrivateAttr(default=None)

    def __eq__(self, other):
        # Receipt is process-local provenance, not part of the public JSON value.
        if not isinstance(other, ExecutionResult):
            return NotImplemented
        return self.model_dump() == other.model_dump()
    status: Literal['ok', 'error']
    result: Number | Literal['yes', 'no'] | None = None
    steps: list[StepResult] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)


class CheckResult(SchemaModel):
    status: Literal['valid', 'invalid', 'partial']
    issues: list[Issue]
    execution: ExecutionResult | None
    repair_context: dict

    @field_validator('repair_context', mode='before')
    @classmethod
    def safe_context(cls, value):
        return diagnostic_snapshot(value)
