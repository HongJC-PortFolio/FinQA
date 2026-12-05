"""Fixed arithmetic interpreter. No code evaluation or operation registration."""

import math
import hashlib
import hmac
import json
import secrets
from pydantic import ValidationError
from agents.schemas import CalculationPlan, CalculationStep, ResultOperand
from .models import ExecutionResult, Issue, StepResult, diagnostic_snapshot

_RECEIPT_KEY = secrets.token_bytes(32)


def _receipt(plan, result):
    payload = json.dumps(diagnostic_snapshot({'plan': plan_data(plan), 'execution': result.model_dump()}),
                         sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hmac.new(_RECEIPT_KEY, payload.encode('utf-8'), hashlib.sha256).hexdigest()


def verify_execution_record(plan, result):
    """Process-local host receipt; JSON reconstruction or mutation loses trust."""
    return (isinstance(result, ExecutionResult) and result._receipt is not None
            and hmac.compare_digest(result._receipt, _receipt(plan, result)))


_ARITY = {name: 2 for name in ('add', 'subtract', 'multiply', 'divide', 'power',
                              'greater', 'less', 'equal', 'max', 'min', 'log')}
_ARITY.update(sqrt=1, abs=1)
MAX_INTEGER_BITS = 4096  # Resource bound, not rounding or a financial rule.


def plan_data(plan):
    return plan.model_dump() if isinstance(plan, CalculationPlan) else plan


def validated_steps(plan):
    """Validate steps separately to retain independent errors in malformed plans."""
    raw = plan_data(plan)
    issues, steps = [], []
    if not isinstance(raw, dict) or set(raw) != {'steps'} or not isinstance(raw.get('steps'), list) or not raw['steps']:
        return [], [Issue(code='invalid_plan', message='Expected only a nonempty steps list.')]
    for index, data in enumerate(raw['steps']):
        try:
            steps.append(CalculationStep.model_validate(data))
        except ValidationError as exc:
            sid = data.get('step_id') if isinstance(data, dict) and isinstance(data.get('step_id'), str) else f'@{index}'
            steps.append(None)
            for error in exc.errors(include_input=False, include_context=False, include_url=False):
                issues.append(Issue(code='invalid_step_schema', step_id=sid,
                    message=error['msg'], details={'step_index': index, 'location': list(error['loc'])}))
    return steps, issues


def _finite(value):
    if type(value) not in (int, float):
        raise TypeError('Only numeric inputs are allowed; yes/no cannot be used as numbers.')
    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
        raise OverflowError('integer exceeds the 4096-bit resource bound')
    if isinstance(value, float) and not math.isfinite(value):
        raise OverflowError('nonfinite number')
    return value


def _calculate(operator, values):
    a = values[0]
    b = values[1] if len(values) == 2 else None
    if operator == 'add': return a + b
    if operator == 'subtract': return a - b
    if operator == 'multiply': return a * b
    if operator == 'divide': return a / b
    if operator == 'power':
        if a < 0 and not float(b).is_integer():
            raise ValueError('negative base with nonintegral exponent')
        if type(a) is int and type(b) is int and b > 0 and abs(a) > 1:
            if b > MAX_INTEGER_BITS or b * math.log2(abs(a)) > MAX_INTEGER_BITS:
                raise OverflowError('power exceeds the integer resource bound')
        return a ** b
    if operator == 'greater': return 'yes' if a > b else 'no'
    if operator == 'less': return 'yes' if a < b else 'no'
    if operator == 'equal': return 'yes' if a == b else 'no'
    if operator == 'max': return max(a, b)
    if operator == 'min': return min(a, b)
    if operator == 'log':
        if a <= 0 or b <= 0 or b == 1:
            raise ValueError('log requires argument > 0 and base > 0, base != 1')
        return math.log(a, b)
    if operator == 'sqrt': return math.sqrt(a)
    if operator == 'abs': return abs(a)
    raise ValueError('unsupported operator')


def execute_plan(plan: CalculationPlan | dict) -> ExecutionResult:
    steps, issues = validated_steps(plan)
    rows, seen, results = [], set(), {}
    for position, step in enumerate(steps):
        if step is None:
            errors = [i for i in issues if i.details.get('step_index') == position]
            sid = errors[0].step_id
            rows.append(StepResult(step_id=sid, operator='', status='error', issues=errors))
            seen.add(sid)
            continue
        errors, inputs = [], []
        if step.step_id in seen:
            errors.append(Issue(code='duplicate_step', step_id=step.step_id, message='Use a unique step ID.'))
        if step.operator not in _ARITY:
            errors.append(Issue(code='unsupported_operator', step_id=step.step_id,
                                message='Choose a supported fixed operation.', details={'allowed': list(_ARITY)}))
        elif len(step.operands) != _ARITY[step.operator]:
            errors.append(Issue(code='arity', step_id=step.step_id, message='Wrong operand count.',
                                details={'expected': _ARITY[step.operator], 'actual': len(step.operands)}))
        for index, operand in enumerate(step.operands):
            if isinstance(operand, ResultOperand):
                value = results.get(operand.step_id)
                if operand.step_id not in seen:
                    errors.append(Issue(code='invalid_reference', step_id=step.step_id, operand_index=index,
                        message='Reference must name a unique earlier step.', details={'reference': operand.step_id}))
                elif operand.step_id not in results:
                    errors.append(Issue(code='dependency_failed', status='blocked', step_id=step.step_id, operand_index=index,
                        message='Referenced step failed; repair that step before checking this input.', details={'reference': operand.step_id}))
            else:
                value = operand.value
            inputs.append(value)
            if value is not None:
                try:
                    _finite(value)
                except (TypeError, OverflowError) as exc:
                    errors.append(Issue(code='nonnumeric_input' if isinstance(exc, TypeError) else 'numeric_limit',
                        step_id=step.step_id, operand_index=index, message=str(exc)))
                    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
                        inputs[-1] = None
                        errors[-1].details = {'oversized_integer_bits': value.bit_length()}
        seen.add(step.step_id)
        result = None
        # Detect independently knowable domain errors even if another input is
        # blocked. Never execute the operation with missing or nonnumeric inputs.
        if step.operator == 'divide' and len(inputs) == 2 and type(inputs[1]) in (int, float) and inputs[1] == 0:
            errors.append(Issue(code='division_by_zero', step_id=step.step_id, message='Divisor must not be zero.'))
        if step.operator == 'sqrt' and len(inputs) == 1 and type(inputs[0]) in (int, float) and inputs[0] < 0:
            errors.append(Issue(code='domain_error', step_id=step.step_id, message='sqrt requires a nonnegative input.'))
        if step.operator == 'log' and len(inputs) == 2:
            for index, value in enumerate(inputs):
                if type(value) in (int, float) and (value <= 0 or (index == 1 and value == 1)):
                    errors.append(Issue(code='domain_error', step_id=step.step_id, operand_index=index,
                                        message='log requires argument > 0 and base > 0, base != 1.'))
        if not errors:
            try:
                result = _calculate(step.operator, inputs)
                if result not in ('yes', 'no'):
                    _finite(result)
            except (ZeroDivisionError, ValueError, OverflowError, TypeError) as exc:
                code = ('division_by_zero' if isinstance(exc, ZeroDivisionError) else
                        'overflow' if isinstance(exc, OverflowError) else 'domain_error')
                errors.append(Issue(code=code, step_id=step.step_id, message=str(exc)))
                result = None
        if not errors:
            results[step.step_id] = result
        else:
            # Duplicate IDs cannot leave an older successful value accessible.
            results.pop(step.step_id, None)
        status = 'error' if any(e.status == 'error' for e in errors) else 'blocked' if errors else 'ok'
        rows.append(StepResult(step_id=step.step_id, operator=step.operator, inputs=inputs,
                               status=status, result=result, issues=errors))
        issues.extend(errors)
    outcome = ExecutionResult(status='error' if issues else 'ok',
        result=rows[-1].result if rows and not issues else None, steps=rows, issues=issues)
    outcome._receipt = _receipt(plan, outcome)
    return outcome
