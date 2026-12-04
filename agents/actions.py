"""Shared prompt-JSON action contract, separate from existing schemas."""

from typing import Annotated, Literal
from pydantic import Field, RootModel, model_validator
from .schemas import SchemaModel, CalculationPlan, AgentResult, DocumentOperand
from .output_parser import ParseResult, normalize_output, validate_schema


class SearchArgs(SchemaModel):
    query: str | None = None


class ReadArgs(SchemaModel):
    evidence_id: str | None = None
    evidence_ids: list[str] | None = None

    @model_validator(mode='after')
    def one_mode(self):
        if (self.evidence_id is None) == (self.evidence_ids is None):
            raise ValueError('Supply exactly one of evidence_id and evidence_ids.')
        return self


class PlanArgs(SchemaModel):
    plan: CalculationPlan


class CheckArgs(SchemaModel):
    plan: CalculationPlan | None = None
    direct_operand: DocumentOperand | None = None
    final_result: AgentResult | None = None

    @model_validator(mode='after')
    def check_mode(self):
        if self.plan is not None and self.direct_operand is not None:
            raise ValueError('Choose plan or direct_operand, not both.')
        if self.plan is None and self.direct_operand is None and self.final_result is None:
            raise ValueError('Supply a plan, direct operand, or final result.')
        return self


class ToolAction(SchemaModel):
    action: Literal['tool']
    tool: Literal['search_evidence', 'read_evidence', 'execute_plan', 'check_inputs']
    arguments: dict


class FinalAction(SchemaModel):
    action: Literal['final']
    result: AgentResult


class Action(RootModel[Annotated[ToolAction | FinalAction, Field(discriminator='action')]]):
    pass


ARGUMENT_SCHEMAS = dict(search_evidence=SearchArgs, read_evidence=ReadArgs,
                        execute_plan=PlanArgs, check_inputs=CheckArgs)


class PlannedResponse(SchemaModel):
    kind: Literal['plan']
    plan: CalculationPlan
    unit: str | None = None


class DirectResponse(SchemaModel):
    kind: Literal['direct']
    operand: DocumentOperand
    unit: str | None = None


class InsufficientResponse(SchemaModel):
    kind: Literal['insufficient_evidence']


class PlanResponse(RootModel[Annotated[PlannedResponse | DirectResponse | InsufficientResponse, Field(discriminator='kind')]]):
    pass


def _validate_action(parsed):
    parsed = validate_schema(parsed, Action)
    if parsed.error_code:
        return parsed
    if isinstance(parsed.value.root, ToolAction):
        action = parsed.value.root
        arguments = validate_schema(ParseResult(parsed.raw_response, data=action.arguments), ARGUMENT_SCHEMAS[action.tool])
        if arguments.error_code:
            return ParseResult(parsed.raw_response, data=parsed.data, error_code='invalid_tool_arguments',
                               message=arguments.message, category='schema')
    return parsed


def parse_action(raw: str, *, record=None):
    parsed = normalize_output(raw, profile='action', validator=_validate_action, record=record)
    if parsed.error_code:
        error = dict(code=parsed.error_code, message=parsed.message, incomplete=parsed.incomplete)
        if parsed.error_code == 'invalid_tool_arguments':
            error['tool'] = parsed.data['tool']
        return None, error
    action = parsed.value.root
    if isinstance(action, ToolAction):
        arguments = validate_schema(ParseResult(raw, data=action.arguments), ARGUMENT_SCHEMAS[action.tool])
        if arguments.error_code:
            return None, dict(code='invalid_tool_arguments', tool=action.tool, message=arguments.message)
        # Normalized defaults only; numerical values and plans are not repaired.
        action.arguments = arguments.value.model_dump()
    return action, None
