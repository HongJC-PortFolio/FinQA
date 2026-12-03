"""Strict JSON parsing separate from structural Pydantic validation."""

from dataclasses import dataclass
import json
import re
from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class ParseResult:
    raw_response: str
    data: object = None
    value: BaseModel | None = None
    error_code: str | None = None
    message: str | None = None
    incomplete: bool = False
    category: str = 'output_format'


def _incomplete(text):
    stack, quoted, escaped = [], False, False
    for char in text:
        if quoted:
            if escaped: escaped = False
            elif char == '\\': escaped = True
            elif char == '"': quoted = False
        elif char == '"': quoted = True
        elif char in '[{': stack.append(char)
        elif char in ']}':
            if not stack or stack.pop() != ( '[' if char == ']' else '{'):
                return False
    return not text or quoted or bool(stack)


def _pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f'duplicate JSON key: {key}')
        value[key] = item
    return value


def parse_json(raw_response: str) -> ParseResult:
    text = raw_response.strip()
    if text.startswith('```'):
        fenced = re.fullmatch(r'```(?:json)?\s*\n(.*?)\n```', text, re.DOTALL | re.IGNORECASE)
        if not fenced:
            return ParseResult(raw_response, error_code='json_parse_failure', message='Expected one complete JSON code block without surrounding text.', incomplete=text.count('```') == 1)
        text = fenced[1].strip()
    try:
        data = json.loads(text, object_pairs_hook=_pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'nonfinite JSON number: {value}')))
        # JSON's exponent syntax can overflow Python float even without NaN tokens.
        import math
        def finite(value):
            if isinstance(value, float) and not math.isfinite(value): raise ValueError('nonfinite JSON number')
            if isinstance(value, dict):
                for v in value.values(): finite(v)
            if isinstance(value, list):
                for v in value: finite(v)
        finite(data)
        return ParseResult(raw_response, data=data)
    except (ValueError, RecursionError) as exc:
        return ParseResult(raw_response, error_code='json_parse_failure', message=str(exc), incomplete=_incomplete(text))


def validate_schema(parsed: ParseResult, schema: type[BaseModel]) -> ParseResult:
    if parsed.error_code:
        return parsed
    try:
        value = schema.model_validate(parsed.data)
        return ParseResult(parsed.raw_response, data=parsed.data, value=value)
    except ValidationError as exc:
        return ParseResult(parsed.raw_response, data=parsed.data, error_code='schema_validation_failure',
                           message=str(exc), category='schema')
