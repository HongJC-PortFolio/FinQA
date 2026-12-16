"""Generation-time JSON Schema constraints and lazy XGrammar integration.

Module import stays pure-stdlib (no torch/transformers/xgrammar imports) so CPU
offline tests and D12 unconstrained paths never pull GPU/grammar dependencies.

Option B (v1-strict-schema) constraint scope:
- JSON conditions only (P1, P1+A, P1+B, M); P0 remains plain text.
- ToolAction.arguments is expanded into a per-tool discriminated union matching
  agents.actions.ARGUMENT_SCHEMAS.
- CalculationStep matches v1 agents.schemas.CalculationStep exactly:
  operator pattern ^[A-Za-z][A-Za-z0-9_]*$ and operands minItems=1 (no
  execute_plan operator enum or arity restrictions, keeping execution/repair
  error boundaries identical to v1). Exception: the M follow-up B5/B6 repair grammar
  (CALCULATOR_SCHEMA_NAMES) adds the execute_plan operator enum and exact arity for
  that one repair call only.
- Cross-field structural invariants already enforced by v1 Pydantic validators
  (ReadArgs one_mode, CheckArgs check_mode, AgentResult answer_matches_status)
  are encoded in JSON Schema; stateful/semantic checks (e.g.
  preceding_results_only) remain in the existing strict post-generation
  validators.
"""

from __future__ import annotations

import copy
import json
import time

OPERATOR_PATTERN = r'^[A-Za-z][A-Za-z0-9_]*$'

SCHEMA_NAMES = (
    'action',
    'final_action',
    'plan_response',
    'planned_response',
    'direct_response',
    'plan_args',
    'check_args',
    # M follow-up B3 repair only (agents/verification_variants.py): the original response kind or
    # insufficient_evidence. Existing grammars above are unchanged.
    'planned_or_insufficient_response',
    'direct_or_insufficient_response',
    # M follow-up B5/B6 repair only (H03): the B3 plan union with execute_plan's fixed operators and
    # their exact operand counts. Initial generation and every grammar above are unchanged.
    'planned_or_insufficient_response_arity',
)
# The grammars used by every condition before B3; analysis compares these across stores.
BASE_SCHEMA_NAMES = SCHEMA_NAMES[:7]
CALCULATOR_SCHEMA_NAMES = ('planned_or_insufficient_response_arity',)
_ARITY_STEP_NAMES = {2: 'BinaryCalculatorStep', 1: 'UnaryCalculatorStep'}

CONSTRAINED_SCHEMA_VERSION = 'v1-strict-schema'


def _shared_defs() -> dict:
    nullable_str = {'anyOf': [{'type': 'string'}, {'type': 'null'}]}
    non_empty_str = {'type': 'string', 'minLength': 1}
    str_list = {'type': 'array', 'items': {'type': 'string'}}

    document_operand = {
        'type': 'object',
        'properties': {
            'kind': {'const': 'document'},
            'value': {'type': 'number'},
            'evidence_id': {'$ref': '#/$defs/NonEmptyString'},
        },
        'required': ['kind', 'value', 'evidence_id'],
        'additionalProperties': False,
    }
    constant_operand = {
        'type': 'object',
        'properties': {
            'kind': {'const': 'constant'},
            'value': {'type': 'number'},
        },
        'required': ['kind', 'value'],
        'additionalProperties': False,
    }
    result_operand = {
        'type': 'object',
        'properties': {
            'kind': {'const': 'result'},
            'step_id': {'$ref': '#/$defs/NonEmptyString'},
        },
        'required': ['kind', 'step_id'],
        'additionalProperties': False,
    }
    operand = {
        'anyOf': [
            {'$ref': '#/$defs/DocumentOperand'},
            {'$ref': '#/$defs/ConstantOperand'},
            {'$ref': '#/$defs/ResultOperand'},
        ]
    }
    calculation_step = {
        'type': 'object',
        'properties': {
            'step_id': {'$ref': '#/$defs/NonEmptyString'},
            'operator': {
                'type': 'string',
                'pattern': OPERATOR_PATTERN,
            },
            'operands': {
                'type': 'array',
                'prefixItems': [{'$ref': '#/$defs/Operand'}],
                'items': {'$ref': '#/$defs/Operand'},
                'minItems': 1,
            },
        },
        'required': ['step_id', 'operator', 'operands'],
        'additionalProperties': False,
    }
    calculation_plan = {
        'type': 'object',
        'properties': {
            'steps': {
                'type': 'array',
                'prefixItems': [{'$ref': '#/$defs/CalculationStep'}],
                'items': {'$ref': '#/$defs/CalculationStep'},
                'minItems': 1,
            }
        },
        'required': ['steps'],
        'additionalProperties': False,
    }

    answered_result = {
        'type': 'object',
        'properties': {
            'status': {'const': 'answered'},
            'answer': {'anyOf': [{'type': 'number'}, {'enum': ['yes', 'no']}]},
            'unit': {'$ref': '#/$defs/NullableString'},
            'evidence_ids': {'$ref': '#/$defs/StringList'},
            'calculation_summary': {'$ref': '#/$defs/NullableString'},
        },
        'required': ['status', 'answer'],
        'additionalProperties': False,
    }
    non_answered_result = {
        'type': 'object',
        'properties': {
            'status': {'enum': ['insufficient_evidence', 'failed']},
            'answer': {'type': 'null'},
            'unit': {'$ref': '#/$defs/NullableString'},
            'evidence_ids': {'$ref': '#/$defs/StringList'},
            'calculation_summary': {'$ref': '#/$defs/NullableString'},
        },
        'required': ['status', 'answer'],
        'additionalProperties': False,
    }
    agent_result = {
        'anyOf': [
            {'$ref': '#/$defs/AnsweredAgentResult'},
            {'$ref': '#/$defs/NonAnsweredAgentResult'},
        ]
    }

    search_args = {
        'type': 'object',
        'properties': {
            'query': {'$ref': '#/$defs/NullableString'},
        },
        'additionalProperties': False,
    }
    read_args_single = {
        'type': 'object',
        'properties': {
            'evidence_id': {'type': 'string'},
            'evidence_ids': {'type': 'null'},
        },
        'required': ['evidence_id'],
        'additionalProperties': False,
    }
    read_args_batch = {
        'type': 'object',
        'properties': {
            'evidence_id': {'type': 'null'},
            'evidence_ids': {'$ref': '#/$defs/StringList'},
        },
        'required': ['evidence_ids'],
        'additionalProperties': False,
    }
    read_args = {
        'anyOf': [
            {'$ref': '#/$defs/ReadArgsSingle'},
            {'$ref': '#/$defs/ReadArgsBatch'},
        ]
    }
    plan_args = {
        'type': 'object',
        'properties': {
            'plan': {'$ref': '#/$defs/CalculationPlan'},
        },
        'required': ['plan'],
        'additionalProperties': False,
    }
    nullable_agent_result = {
        'anyOf': [
            {'$ref': '#/$defs/AgentResult'},
            {'type': 'null'},
        ]
    }
    check_args_plan = {
        'type': 'object',
        'properties': {
            'plan': {'$ref': '#/$defs/CalculationPlan'},
            'direct_operand': {'type': 'null'},
            'final_result': {'$ref': '#/$defs/NullableAgentResult'},
        },
        'required': ['plan'],
        'additionalProperties': False,
    }
    check_args_direct = {
        'type': 'object',
        'properties': {
            'plan': {'type': 'null'},
            'direct_operand': {'$ref': '#/$defs/DocumentOperand'},
            'final_result': {'$ref': '#/$defs/NullableAgentResult'},
        },
        'required': ['direct_operand'],
        'additionalProperties': False,
    }
    check_args_final = {
        'type': 'object',
        'properties': {
            'plan': {'type': 'null'},
            'direct_operand': {'type': 'null'},
            'final_result': {'$ref': '#/$defs/AgentResult'},
        },
        'required': ['final_result'],
        'additionalProperties': False,
    }
    check_args = {
        'anyOf': [
            {'$ref': '#/$defs/CheckArgsPlan'},
            {'$ref': '#/$defs/CheckArgsDirect'},
            {'$ref': '#/$defs/CheckArgsFinal'},
        ]
    }

    search_tool_action = {
        'type': 'object',
        'properties': {
            'action': {'const': 'tool'},
            'tool': {'const': 'search_evidence'},
            'arguments': {'$ref': '#/$defs/SearchArgs'},
        },
        'required': ['action', 'tool', 'arguments'],
        'additionalProperties': False,
    }
    read_tool_action = {
        'type': 'object',
        'properties': {
            'action': {'const': 'tool'},
            'tool': {'const': 'read_evidence'},
            'arguments': {'$ref': '#/$defs/ReadArgs'},
        },
        'required': ['action', 'tool', 'arguments'],
        'additionalProperties': False,
    }
    execute_plan_tool_action = {
        'type': 'object',
        'properties': {
            'action': {'const': 'tool'},
            'tool': {'const': 'execute_plan'},
            'arguments': {'$ref': '#/$defs/PlanArgs'},
        },
        'required': ['action', 'tool', 'arguments'],
        'additionalProperties': False,
    }
    check_inputs_tool_action = {
        'type': 'object',
        'properties': {
            'action': {'const': 'tool'},
            'tool': {'const': 'check_inputs'},
            'arguments': {'$ref': '#/$defs/CheckArgs'},
        },
        'required': ['action', 'tool', 'arguments'],
        'additionalProperties': False,
    }
    final_action = {
        'type': 'object',
        'properties': {
            'action': {'const': 'final'},
            'result': {'$ref': '#/$defs/AgentResult'},
        },
        'required': ['action', 'result'],
        'additionalProperties': False,
    }

    planned_response = {
        'type': 'object',
        'properties': {
            'kind': {'const': 'plan'},
            'plan': {'$ref': '#/$defs/CalculationPlan'},
            'unit': {'$ref': '#/$defs/NullableString'},
        },
        'required': ['kind', 'plan'],
        'additionalProperties': False,
    }
    direct_response = {
        'type': 'object',
        'properties': {
            'kind': {'const': 'direct'},
            'operand': {'$ref': '#/$defs/DocumentOperand'},
            'unit': {'$ref': '#/$defs/NullableString'},
        },
        'required': ['kind', 'operand'],
        'additionalProperties': False,
    }
    insufficient_response = {
        'type': 'object',
        'properties': {
            'kind': {'const': 'insufficient_evidence'},
        },
        'required': ['kind'],
        'additionalProperties': False,
    }

    return {
        'NonEmptyString': non_empty_str,
        'NullableString': nullable_str,
        'StringList': str_list,
        'DocumentOperand': document_operand,
        'ConstantOperand': constant_operand,
        'ResultOperand': result_operand,
        'Operand': operand,
        'CalculationStep': calculation_step,
        'CalculationPlan': calculation_plan,
        'AnsweredAgentResult': answered_result,
        'NonAnsweredAgentResult': non_answered_result,
        'AgentResult': agent_result,
        'NullableAgentResult': nullable_agent_result,
        'SearchArgs': search_args,
        'ReadArgsSingle': read_args_single,
        'ReadArgsBatch': read_args_batch,
        'ReadArgs': read_args,
        'PlanArgs': plan_args,
        'CheckArgsPlan': check_args_plan,
        'CheckArgsDirect': check_args_direct,
        'CheckArgsFinal': check_args_final,
        'CheckArgs': check_args,
        'SearchToolAction': search_tool_action,
        'ReadToolAction': read_tool_action,
        'ExecutePlanToolAction': execute_plan_tool_action,
        'CheckInputsToolAction': check_inputs_tool_action,
        'FinalAction': final_action,
        'PlannedResponse': planned_response,
        'DirectResponse': direct_response,
        'InsufficientResponse': insufficient_response,
    }


def calculator_arity() -> dict:
    """execute_plan's operator -> operand count table (the single source; imported lazily so this
    module's import stays stdlib-only)."""
    from agents.tools.execute_plan import _ARITY
    return dict(_ARITY)


def _calculator_defs() -> dict:
    """H03 repair-only definitions: one step shape per operand count, operator limited to that count.

    Operands keep the existing Operand definition and the existing prefixItems/items form; only the
    operator enum and minItems == maxItems == arity are added. Plan/response wrappers mirror
    CalculationPlan and PlannedResponse exactly except for the step reference.
    """
    by_count = {}
    for operator, count in calculator_arity().items():
        by_count.setdefault(count, []).append(operator)
    if set(by_count) - set(_ARITY_STEP_NAMES):
        raise ValueError(f'unsupported calculator arity {sorted(by_count)}')
    defs = {}
    for count, name in _ARITY_STEP_NAMES.items():
        defs[name] = {
            'type': 'object',
            'properties': {
                'step_id': {'$ref': '#/$defs/NonEmptyString'},
                'operator': {'enum': by_count[count]},
                'operands': {
                    'type': 'array',
                    'prefixItems': [{'$ref': '#/$defs/Operand'}],
                    'items': {'$ref': '#/$defs/Operand'},
                    'minItems': count,
                    'maxItems': count,
                },
            },
            'required': ['step_id', 'operator', 'operands'],
            'additionalProperties': False,
        }
    defs['CalculatorStep'] = {'anyOf': [{'$ref': f'#/$defs/{name}'} for name in _ARITY_STEP_NAMES.values()]}
    defs['CalculatorPlan'] = {
        'type': 'object',
        'properties': {
            'steps': {
                'type': 'array',
                'prefixItems': [{'$ref': '#/$defs/CalculatorStep'}],
                'items': {'$ref': '#/$defs/CalculatorStep'},
                'minItems': 1,
            }
        },
        'required': ['steps'],
        'additionalProperties': False,
    }
    defs['CalculatorPlannedResponse'] = {
        'type': 'object',
        'properties': {
            'kind': {'const': 'plan'},
            'plan': {'$ref': '#/$defs/CalculatorPlan'},
            'unit': {'$ref': '#/$defs/NullableString'},
        },
        'required': ['kind', 'plan'],
        'additionalProperties': False,
    }
    return defs


def _collect_refs(node, seen: set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get('$ref')
        if isinstance(ref, str) and ref.startswith('#/$defs/'):
            seen.add(ref[len('#/$defs/'):])
        for value in node.values():
            _collect_refs(value, seen)
    elif isinstance(node, list):
        for item in node:
            _collect_refs(item, seen)


def _prune_defs(root: dict, all_defs: dict) -> dict:
    needed: set[str] = set()
    _collect_refs(root, needed)
    queue = list(needed)
    while queue:
        name = queue.pop()
        child_refs: set[str] = set()
        _collect_refs(all_defs[name], child_refs)
        for ref in child_refs:
            if ref not in needed:
                needed.add(ref)
                queue.append(ref)
    result = copy.deepcopy(root)
    if needed:
        result['$defs'] = {name: copy.deepcopy(all_defs[name]) for name in all_defs if name in needed}
    return result


def build_generation_schema(name: str) -> dict:
    """Return a self-contained Draft 2020-12 JSON Schema for a generation contract."""
    if name not in SCHEMA_NAMES:
        raise ValueError(f'Unknown constrained schema name: {name!r}')
    defs = _shared_defs()
    if name in CALCULATOR_SCHEMA_NAMES:  # Added only here, so every other grammar stays byte-identical.
        defs.update(_calculator_defs())
    roots = {
        'action': {
            'anyOf': [
                {'$ref': '#/$defs/SearchToolAction'},
                {'$ref': '#/$defs/ReadToolAction'},
                {'$ref': '#/$defs/ExecutePlanToolAction'},
                {'$ref': '#/$defs/CheckInputsToolAction'},
                {'$ref': '#/$defs/FinalAction'},
            ]
        },
        'final_action': defs['FinalAction'],
        'plan_response': {
            'anyOf': [
                {'$ref': '#/$defs/PlannedResponse'},
                {'$ref': '#/$defs/DirectResponse'},
                {'$ref': '#/$defs/InsufficientResponse'},
            ]
        },
        'planned_response': defs['PlannedResponse'],
        'direct_response': defs['DirectResponse'],
        'planned_or_insufficient_response': {
            'anyOf': [
                {'$ref': '#/$defs/PlannedResponse'},
                {'$ref': '#/$defs/InsufficientResponse'},
            ]
        },
        'direct_or_insufficient_response': {
            'anyOf': [
                {'$ref': '#/$defs/DirectResponse'},
                {'$ref': '#/$defs/InsufficientResponse'},
            ]
        },
        'plan_args': defs['PlanArgs'],
        'check_args': defs['CheckArgs'],
    }
    if name in CALCULATOR_SCHEMA_NAMES:
        roots[name] = {
            'anyOf': [
                {'$ref': '#/$defs/CalculatorPlannedResponse'},
                {'$ref': '#/$defs/InsufficientResponse'},
            ]
        }
    return _prune_defs(roots[name], defs)


def schema_json(name: str) -> str:
    return json.dumps(build_generation_schema(name), ensure_ascii=False, separators=(',', ':'))


def resolve_vocab_size(model) -> int | None:
    """Read padded lm_head vocab_size from model.config (critical for Qwen2.5)."""
    config = getattr(model, 'config', None)
    vocab_size = getattr(config, 'vocab_size', None)
    if type(vocab_size) is int and vocab_size > 0:
        return vocab_size
    return None


class XGrammarConstraintBackend:
    """Compiles all generation schemas once and creates fresh HF LogitsProcessors."""

    def __init__(
        self,
        tokenizer,
        model,
        *,
        any_whitespace: bool = True,
        strict_mode: bool = True,
        xgrammar_module=None,
        clock=time.perf_counter,
    ):
        if xgrammar_module is None:
            import xgrammar as xgrammar_module
        self._xgr = xgrammar_module
        self.any_whitespace = bool(any_whitespace)
        self.strict_mode = bool(strict_mode)
        self.vocab_size = resolve_vocab_size(model)

        started = clock()
        kwargs = {'vocab_size': self.vocab_size} if self.vocab_size is not None else {}
        self.tokenizer_info = self._xgr.TokenizerInfo.from_huggingface(tokenizer, **kwargs)
        self.compiler = self._xgr.GrammarCompiler(self.tokenizer_info)
        self._compiled: dict[str, object] = {}
        for name in SCHEMA_NAMES:
            self._compiled[name] = self.compiler.compile_json_schema(
                schema_json(name),
                any_whitespace=self.any_whitespace,
                strict_mode=self.strict_mode,
            )
        self.compile_seconds = max(0.0, clock() - started)

    def make_logits_processor(self, schema_name: str):
        if schema_name not in self._compiled:
            raise ValueError(f'Unknown constrained schema name: {schema_name!r}')
        return self._xgr.contrib.hf.LogitsProcessor(self._compiled[schema_name])

    def metadata(self) -> dict:
        return dict(
            backend='xgrammar',
            schema_version=CONSTRAINED_SCHEMA_VERSION,
            schemas=list(SCHEMA_NAMES),
            vocab_size=self.vocab_size,
            any_whitespace=self.any_whitespace,
            strict_mode=self.strict_mode,
            compile_seconds=round(self.compile_seconds, 4),
        )
