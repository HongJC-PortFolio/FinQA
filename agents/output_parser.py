"""Strict JSON parsing separate from structural Pydantic validation."""

from dataclasses import dataclass
import copy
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
    elif re.search(r'\n[ \t]*```$', text):
        text = text.rsplit('\n', 1)[0].rstrip()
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


def _format_candidate(data, profile):
    """Only envelope aliases. Never traverse or edit plans, operands or answers."""
    value, rules = copy.deepcopy(data), []
    wrapper = None
    if not isinstance(value, dict):
        return value, rules
    wrappers = {'action': ('Action', 'toolAction', 'ToolAction', 'finalAction', 'FinalAction'),
                'plan': ('PlanResponse',)}.get(profile, ())
    if len(value) == 1 and next(iter(value)) in wrappers and isinstance(next(iter(value.values())), dict):
        name = next(iter(value))
        wrapper = name
        value = value[name]
        rules.append('unwrap:' + name)
    if profile == 'action':
        if set(value) == {'AgentResult'} and isinstance(value['AgentResult'], dict):
            value = {'action': 'final', 'result': value['AgentResult']}
            rules.append('AgentResult:final_envelope')
        elif 'status' in value and 'answer' in value and set(value) <= {
                'status', 'answer', 'unit', 'evidence_ids', 'calculation_summary'}:
            value = {'action': 'final', 'result': value}
            rules.append('AgentResult:final_envelope')
        else:
            for source, target in (('tool_name', 'tool'), ('args', 'arguments')):
                if source in value and target not in value:
                    value[target] = value.pop(source)
                    rules.append(source + ':' + target)
            name = value.get('tool')
            if name in ('search_evidence', 'read_evidence', 'execute_plan', 'check_inputs') and 'arguments' in value:
                if value.get('action') in (name, 'tool_call'):
                    value['action'] = 'tool'
                    rules.append('action:tool')
            if value.get('action') == 'final_answer' and 'result' in value:
                value['action'] = 'final'
                rules.append('action:final')
        expected = {'toolAction': 'tool', 'ToolAction': 'tool',
                    'finalAction': 'final', 'FinalAction': 'final'}.get(wrapper)
        if expected is not None and value.get('action') != expected:
            return copy.deepcopy(data), []  # Conflicting wrapper meaning is ambiguous.
    elif profile == 'plan':
        if 'CalculationPlan' in value and 'plan' not in value and set(value) <= {'CalculationPlan', 'unit'}:
            value['plan'] = value.pop('CalculationPlan')
            rules.append('CalculationPlan:plan')
        if set(value) == {'steps'}:
            value = {'kind': 'plan', 'plan': value}
            rules.append('CalculationPlan:plan_envelope')
        elif 'plan' in value and set(value) <= {'plan', 'unit'}:
            value['kind'] = 'plan'
            rules.append('plan:kind_plan')
        elif 'type' in value and 'kind' not in value and value['type'] in ('plan', 'direct', 'insufficient_evidence'):
            value['kind'] = value.pop('type')
            rules.append('type:kind')
    return value, rules


def normalize_output(raw, *, profile, validator, record=None):
    """Strict-first, one bounded envelope conversion, then identical strict validation.

    validator also checks tool argument schemas for ReAct. Failed candidates never
    become executable values; their attempted transformation remains auditable.
    """
    parsed = parse_json(raw)
    result = validator(parsed)
    candidate, rules = parsed.data, []
    if result.error_code and not parsed.error_code:
        candidate, rules = _format_candidate(parsed.data, profile)
        if rules:
            result = validator(ParseResult(raw, data=candidate))
    normalized = json.dumps(candidate, ensure_ascii=False, separators=(',', ':'), allow_nan=False) if rules else raw
    if record is not None:
        record(dict(event='output_normalization', profile=profile, raw_response=raw,
            normalized_response=normalized, rules=rules, success=result.error_code is None,
            applied=bool(rules) and result.error_code is None, error_code=result.error_code))
    return result
