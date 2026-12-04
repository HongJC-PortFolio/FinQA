"""Shared prompt-JSON action contract, separate from existing schemas."""

from typing import Annotated, Literal
from pydantic import Field, RootModel
from .schemas import SchemaModel, CalculationPlan, AgentResult
from .output_parser import ParseResult, parse_json, validate_schema


class SearchArgs(SchemaModel):
    query: str | None = None


class ReadArgs(SchemaModel):
    evidence_id: str


class PlanArgs(SchemaModel):
    plan: CalculationPlan


class CheckArgs(PlanArgs):
    final_result: AgentResult | None = None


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


def parse_action(raw: str):
    parsed = validate_schema(parse_json(raw), Action)
    if parsed.error_code:
        return None, dict(code=parsed.error_code, message=parsed.message, incomplete=parsed.incomplete)
    action = parsed.value.root
    if isinstance(action, ToolAction):
        arguments = validate_schema(ParseResult(raw, data=action.arguments), ARGUMENT_SCHEMAS[action.tool])
        if arguments.error_code:
            return None, dict(code='invalid_tool_arguments', tool=action.tool, message=arguments.message)
        # Normalized defaults only; numerical values and plans are not repaired.
        action.arguments = arguments.value.model_dump()
    return action, None
