"""M repair-structure follow-up (A1 x B4/B5/B6): H04 repair input, H03 repair grammar, independence,
runner/storage and analysis. Synthetic data and fake engines only."""

import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import unittest
from unittest.mock import patch

from langchain_core.callbacks import BaseCallbackHandler

from agents.actions import DirectResponse, PlannedResponse
from agents.constrained_decoding import (BASE_SCHEMA_NAMES, CALCULATOR_SCHEMA_NAMES, SCHEMA_NAMES,
                                         build_generation_schema, calculator_arity, schema_json)
from agents.gpu_memory import GpuMemoryMonitor
from agents.harness import dumps
from agents.llm_engine import GenerationResult
from agents.measurement import CallMetrics
from agents.output_parser import ParseResult, validate_schema
from agents.repair_input import deduplicated_repair_input
from agents.strategies import run_m, run_p1_b
from agents.tools.execute_plan import _ARITY, execute_plan
from agents import verification_variants as vv
from experiments import prompt_experiment as pe
from experiments import repair_structure_analysis as rsa
from experiments import repair_structure_experiment as rse
from experiments import verification_experiment as ve
from experiments.runner_config import RunnerConfig
from experiments.runner_storage import read_store
from test_baselines import Clock, NoCuda, final, plan, step, tool
from test_experiment_runner import Runtime
from test_strategies import planned
import test_prompt_experiment as tpe
from test_verification_experiment import (BAD_PLAN, INSUFFICIENT, SUBTRACT, FormatEngine, d, direct_json, invoke,
                                          money_question)

B3_FAMILY = ('B3', 'B4', 'B5', 'B6')
# sha256(schema_json(name)) of every grammar before this change (commit 0dc039b / a4e71ed).
EXISTING_GRAMMARS = {
    'action': '00179d8ded3976f0be6bcefaab58acd727a5b42a2790f0f18444da841e6de8ec',
    'final_action': '6dc6bb5df4bbd4d5e13f2e91ae8461d2d4f7884f496a4d26d6590675d294b9b8',
    'plan_response': '9a019f285fb06c9fa8d8fdc3e5b65d61dd865fb1088bf66091c6b07c2a6a251e',
    'planned_response': 'ed2d5fbe3f680ab1336eb1fd11272d51825855cc7b8b37ebfebab29986a47f21',
    'direct_response': 'c2adc62e457ffdfe30b6a93760fe3b252651cad3591f43c6e3ac4da80753e54a',
    'plan_args': 'f802d6ee15e9c3fe3409d7824829ad2e1d049542f84baf3b7da0e388abe59999',
    'check_args': 'e1def7e712f1a4737ae121a00484d293e0be5643619ef88daf834025f71674d9',
    'planned_or_insufficient_response': '44630b5323aa98b35fbcc5c7472c79142ce1f468855bacdea323f15a6e3e306b',
    'direct_or_insufficient_response': '66ef3d849f4e1904e1eb4e247742ae3a053815e876822747793f56e359f36cf4',
}
ARITY_GRAMMAR = 'planned_or_insufficient_response_arity'


def m(variant):
    return lambda *a, **k: run_m(*a, prompt_variant='A1', verification_variant=variant, **k)


class MeasuringEngine(FormatEngine):
    """Constrained fake engine whose reported input size is the size of the input it actually received."""

    def generate(self, messages, *, response_format=None):
        self.formats.append(response_format)
        self.inputs.append(copy.deepcopy(messages))
        self.clock.value += 1
        size = len(dumps(messages))
        return GenerationResult(self.outputs.pop(0), CallMetrics(True, size, 3, size, 1.0))


class Capture(BaseCallbackHandler):
    def __init__(self):
        self.prompts = []

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.prompts.append(prompts[0])


def run_with(function, outputs, engine_class=MeasuringEngine, callbacks=()):
    clock = Clock()
    engine = engine_class(outputs, clock)
    result = function(money_question(), engine, experiment=True, memory_monitor=GpuMemoryMonitor(cuda=NoCuda()),
                      clock=clock, callbacks=callbacks)
    return result, engine


def before_repair(run):
    """History before the repair call (its input record, model call and repair events excluded)."""
    cut = next((i for i, e in enumerate(run.history) if e['event'] in ('repair_input', 'repair_llm')
                or (e['event'] == 'llm' and e['attempt'] >= 2)), len(run.history))
    return run.history[:cut]


# ---------- a small validator for the JSON Schema subset the grammars use ----------

def conforms(schema, value, defs=None):
    defs = schema.get('$defs', defs) if defs is None else defs
    if '$ref' in schema:
        return conforms(defs[schema['$ref'].rsplit('/', 1)[1]], value, defs)
    if 'anyOf' in schema:
        return any(conforms(option, value, defs) for option in schema['anyOf'])
    if 'const' in schema and value != schema['const']:
        return False
    if 'enum' in schema and value not in schema['enum']:
        return False
    kind = schema.get('type')
    if kind == 'object':
        if not isinstance(value, dict) or not set(schema.get('required', ())) <= set(value):
            return False
        properties = schema.get('properties', {})
        if schema.get('additionalProperties') is False and set(value) - set(properties):
            return False
        return all(conforms(properties[k], v, defs) for k, v in value.items() if k in properties)
    if kind == 'array':
        if not isinstance(value, list):
            return False
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', len(value)):
            return False
        prefix = schema.get('prefixItems', [])
        return all(conforms(prefix[i] if i < len(prefix) else schema['items'], v, defs) for i, v in enumerate(value))
    if kind == 'string':
        return (isinstance(value, str) and len(value) >= schema.get('minLength', 0)
                and ('pattern' not in schema or re.search(schema['pattern'], value) is not None))
    if kind == 'number':
        return type(value) in (int, float)
    if kind == 'null':
        return value is None
    return kind is None


def operands(count):
    return [d(120), d(100), d(80), dict(kind='constant', value=2)][:count] if count <= 4 else [d(1)] * count


def planned_payload(*steps, unit='$'):
    return dict(kind='plan', plan=dict(steps=list(steps)), unit=unit)


class CalculatorGrammarTests(unittest.TestCase):
    """H03: B5/B6 repair grammar = B3 plan union restricted to execute_plan's operators and arities."""

    grammar = build_generation_schema(ARITY_GRAMMAR)

    def accepted(self, payload):
        return conforms(self.grammar, payload)

    def test_existing_grammars_unchanged_and_names(self):
        self.assertEqual(SCHEMA_NAMES[:len(EXISTING_GRAMMARS)], tuple(EXISTING_GRAMMARS))
        self.assertEqual(SCHEMA_NAMES[len(EXISTING_GRAMMARS):], CALCULATOR_SCHEMA_NAMES)
        self.assertEqual(BASE_SCHEMA_NAMES, SCHEMA_NAMES[:7])
        for name, digest in EXISTING_GRAMMARS.items():
            self.assertEqual(hashlib.sha256(schema_json(name).encode()).hexdigest(), digest, name)
            self.assertNotIn('Calculator', schema_json(name))

    def test_operator_table_is_execute_plan(self):
        self.assertEqual(calculator_arity(), dict(_ARITY))
        defs = self.grammar['$defs']
        for name, count in (('BinaryCalculatorStep', 2), ('UnaryCalculatorStep', 1)):
            props = defs[name]['properties']
            self.assertEqual(props['operator']['enum'], [op for op, n in _ARITY.items() if n == count])
            self.assertEqual((props['operands']['minItems'], props['operands']['maxItems']), (count, count))
            # The operand definition is the existing one.
            self.assertEqual(props['operands']['items'], {'$ref': '#/$defs/Operand'})
        base = build_generation_schema('planned_or_insufficient_response')['$defs']
        for shared in ('Operand', 'DocumentOperand', 'ConstantOperand', 'ResultOperand', 'InsufficientResponse',
                       'NonEmptyString', 'NullableString'):
            self.assertEqual(defs[shared], base[shared], shared)
        # Wrappers mirror the existing ones except for the step reference.
        mirror = lambda x: json.loads(json.dumps(x).replace('Calculator', 'Calculation'))
        self.assertEqual(mirror(defs['CalculatorPlan']), base['CalculationPlan'])
        self.assertEqual(json.loads(json.dumps(defs['CalculatorPlannedResponse']).replace('CalculatorPlan',
                                                                                           'CalculationPlan')),
                         base['PlannedResponse'])

    def test_every_operator_exact_arity_only(self):
        for operator, count in _ARITY.items():
            for size in range(0, 5):
                with self.subTest(operator=operator, size=size):
                    payload = planned_payload(dict(step_id='s1', operator=operator, operands=operands(size)))
                    self.assertEqual(self.accepted(payload), size == count)
        for operator in ('percent', 'sum', 'average', 'Add', 'document', 'result'):
            self.assertFalse(self.accepted(planned_payload(step('s1', operator, d(1), d(2)))), operator)
        self.assertFalse(self.accepted(planned_payload(step('s1', 'sqrt', d(1), d(2)))))
        self.assertFalse(self.accepted(planned_payload(step('s1', 'abs', d(1), d(2)))))
        self.assertFalse(self.accepted(planned_payload(step('s1', 'add', d(1)))))
        self.assertFalse(self.accepted(planned_payload(step('s1', 'add', d(1), d(2), d(3)))))

    def test_shapes_contract_and_subset_of_existing_contract(self):
        multi = planned_payload(step('s1', 'subtract', d(120), d(100)),
                                step('s2', 'divide', dict(kind='result', step_id='s1'), d(100)),
                                step('s3', 'abs', dict(kind='result', step_id='s2')),
                                step('s4', 'multiply', dict(kind='result', step_id='s3'), dict(kind='constant', value=100)),
                                unit='%')
        good = [multi, json.loads(INSUFFICIENT), planned_payload(step('s1', 'sqrt', d(4)), unit=None)]
        bad = [json.loads(direct_json(1, '$')), dict(multi, extra=1), dict(kind='insufficient_evidence', unit='$'),
               planned_payload(dict(step_id='s1', operator='add', operands=[d(1), dict(kind='document', value=2)])),
               planned_payload()]
        b3 = build_generation_schema('planned_or_insufficient_response')
        contract = vv.b3_contract(PlannedResponse)[0]
        for payload in good:
            self.assertTrue(self.accepted(payload), payload)
            self.assertTrue(conforms(b3, payload))  # Subset of the B3 grammar...
            self.assertFalse(validate_schema(ParseResult('', data=payload), contract).error_code)  # ...and contract.
            if payload['kind'] == 'plan':
                result = execute_plan(payload['plan'])
                self.assertFalse({i.code for s in result.steps for i in s.issues} & {'unsupported_operator', 'arity'})
        for payload in bad:
            self.assertFalse(self.accepted(payload), payload)
        # Strictly narrower than the B3 grammar: these are B3-valid but rejected here.
        for payload in (planned_payload(step('s1', 'percent', d(120), d(100))),
                        planned_payload(step('s1', 'add', d(1), d(2), d(3)))):
            self.assertTrue(conforms(b3, payload))
            self.assertFalse(self.accepted(payload))


@unittest.skipUnless(__import__('importlib').util.find_spec('xgrammar') is not None, 'xgrammar not installed')
class CalculatorXGrammarTests(unittest.TestCase):
    """Real XGrammar check (Colab notebook 19 runs the same cases before the experiment)."""

    def test_xgrammar_enforces_operator_and_arity(self):
        import xgrammar as xgr
        vocab = [chr(i) for i in range(128)] + ['<eos>']
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[128]))
        compiled = compiler.compile_json_schema(schema_json(ARITY_GRAMMAR), any_whitespace=True, strict_mode=True)
        for payload, expected in calculator_cases():
            matcher = xgr.GrammarMatcher(compiled)
            text = json.dumps(payload, separators=(',', ':'))
            accepted = matcher.accept_string(text) and (matcher.is_terminated() or matcher.accept_token(128))
            self.assertEqual(bool(accepted), expected, text)


def calculator_cases():
    """(payload, accepted?) shared by the CPU-skipped XGrammar test and the Colab pre-check."""
    cases = [(json.loads(INSUFFICIENT), True), (json.loads(direct_json(1, '$')), False)]
    for operator, count in _ARITY.items():
        for size in (count - 1, count, count + 1):
            if size >= 0:
                cases.append((planned_payload(dict(step_id='s1', operator=operator, operands=operands(size))),
                              size == count))
    cases.append((planned_payload(step('s1', 'percent', d(1), d(2))), False))
    return cases


class RepairFormatTests(unittest.TestCase):
    def test_formats_per_variant(self):
        expected = {'B3': ('planned_or_insufficient_response', 'direct_or_insufficient_response'),
                    'B4': ('planned_or_insufficient_response', 'direct_or_insufficient_response'),
                    'B5': (ARITY_GRAMMAR, 'direct_or_insufficient_response'),
                    'B6': (ARITY_GRAMMAR, 'direct_or_insufficient_response')}
        for variant, (plan_format, direct_format) in expected.items():
            _, engine = run_with(m(variant), [BAD_PLAN, planned(plan(*SUBTRACT), '$ million')])
            self.assertEqual(engine.formats, ['plan_response', plan_format])  # Initial grammar never changes.
            _, engine = run_with(m(variant), [direct_json(999, '$ million'), direct_json(100, '$ million')])
            self.assertEqual(engine.formats, ['plan_response', direct_format])
        for variant in ('B1', 'B2'):
            _, engine = run_with(m(variant), [BAD_PLAN, planned(plan(*SUBTRACT), '$ million')])
            self.assertEqual(engine.formats, ['plan_response', 'planned_response'])
        _, engine = run_with(run_m, [BAD_PLAN, planned(plan(*SUBTRACT), '$ million')])
        self.assertEqual(engine.formats, ['plan_response', 'planned_response'])

    def test_transitions_kept_and_no_python_auto_fix(self):
        for variant in B3_FAMILY:
            with self.subTest(variant=variant):
                run, _ = run_with(m(variant), [BAD_PLAN, INSUFFICIENT])
                self.assertEqual((run.result.status, run.metrics.llm_calls), ('insufficient_evidence', 2))
                run, _ = run_with(m(variant), [BAD_PLAN, direct_json(100, '$ million')])
                self.assertEqual(run.termination_reason, 'repair_execution_kind_changed')
                run, _ = run_with(m(variant), [direct_json(999, '$ million'), planned(plan(*SUBTRACT), '$ million')])
                self.assertEqual(run.termination_reason, 'repair_execution_kind_changed')
                # An output outside the grammar (only a fake engine can produce it) is not repaired by Python.
                wrong = planned(plan(step('s1', 'add', d(120))), '$ million')
                run, _ = run_with(m(variant), [BAD_PLAN, wrong])
                repaired = [e for e in run.history if e['event'] == 'plan' and e['repair'] == 1][0]['response']
                self.assertEqual(repaired, json.loads(wrong))
                executions = [e for e in run.history if e['event'] == 'tool' and e['tool'] == 'execute_plan']
                codes = {i['code'] for s in executions[-1]['output']['steps'] for i in s['issues']}
                self.assertIn('arity', codes)
                self.assertEqual((run.result.status, run.termination_reason), ('failed', 'repair_validation_failed'))
                run, engine = run_with(m(variant), [INSUFFICIENT])
                self.assertEqual((len(engine.inputs), run.metrics.repair_count), (1, 0))


class RepairInputTests(unittest.TestCase):
    """H04: B4/B6 rebuild only the repair call's model input; history and the conversation are kept."""

    def test_b3_b5_send_the_full_conversation(self):
        for variant in ('B3', 'B5'):
            run, engine = run_with(m(variant), [BAD_PLAN, planned(plan(*SUBTRACT), '$ million')])
            self.assertFalse(any(e['event'] == 'repair_input' for e in run.history))
            self.assertEqual(engine.inputs[1], run.messages[:len(engine.inputs[1])])
            self.assertTrue(engine.inputs[1][-1]['content'].startswith('ONE REPAIR ONLY'))

    def test_dedup_only_verified_duplicates(self):
        for initial in (BAD_PLAN, direct_json(999, '$ million')):
            script = [initial, INSUFFICIENT]
            b3, e3 = run_with(m('B3'), script)
            b4, e4 = run_with(m('B4'), script)
            full, sent = e3.inputs[1], e4.inputs[1]
            self.assertEqual(b4.messages, b3.messages)  # Stored conversation identical to B3.
            self.assertEqual([x['role'] for x in sent], [x['role'] for x in full])
            observation = lambda msg: json.loads(msg['content'])['observation'] if msg['content'].startswith(
                '{"observation"') else None
            changed = [i for i, (a, b) in enumerate(zip(full, sent)) if a != b]
            self.assertEqual({observation(full[i])['tool'] for i in changed}, {'search_evidence', 'check_inputs'})
            self.assertEqual(sent[-1], full[-1])  # The B3 repair request is unchanged.
            self.assertEqual(sent[0], full[0])
            event = next(e for e in b4.history if e['event'] == 'repair_input')
            self.assertEqual(event['messages'], sent)  # Actual input recorded.
            self.assertEqual(event['characters_input'], sum(len(x['content']) for x in sent))
            self.assertLess(event['characters_input'], event['characters_full'])
            # Every removed value is still present verbatim in the kept input.
            report = observation(full[changed[-1]])['result']
            reduced = observation(sent[changed[-1]])['result']
            kept_text = ''.join(x['content'] for i, x in enumerate(sent) if i not in changed)
            self.assertNotIn('issues', reduced)
            for issue in report['issues']:
                self.assertIn(dumps(issue), sent[-1]['content'])
            self.assertNotIn('question', reduced['repair_context'])
            self.assertIn(report['repair_context']['question'], [x['content'] for x in sent])
            self.assertNotIn('provided_evidence', reduced['repair_context'])
            read = next(observation(x)['result'] for x in sent if observation(x) and observation(x)['tool'] ==
                        'read_evidence')
            self.assertEqual(read, next(observation(x)['result'] for x in full if observation(x) and
                                        observation(x)['tool'] == 'read_evidence'))
            for item in report['repair_context']['provided_evidence']:
                self.assertIn(item, read['evidence'])
            self.assertTrue(read['units'] and read['items'])  # Units and column bindings stay in the read output.
            for kept in ('status', 'qid', 'validation_scope', 'final_result'):
                self.assertEqual(reduced.get(kept, reduced['repair_context'].get(kept)),
                                 report.get(kept, report['repair_context'].get(kept)))
            if initial is BAD_PLAN:
                self.assertNotIn('execution', reduced)
                self.assertIn(dumps(report['execution']), kept_text)
                self.assertNotIn('plan', reduced['repair_context'])
            search = next(observation(x)['result'] for x in sent if observation(x) and
                          observation(x)['tool'] == 'search_evidence')
            original = next(observation(x)['result'] for x in full if observation(x) and
                            observation(x)['tool'] == 'search_evidence')
            self.assertEqual([s['evidence_id'] for s in search], [s['evidence_id'] for s in original])
            self.assertTrue(all(set(s) == {'evidence_id', 'source_type'} for s in search))
            for path in (r['path'] for r in event['removed']):
                self.assertRegex(path, r'^(result\[\d+\]:-raw_content|result\.issues|result\.execution|'
                                       r'result\.repair_context\.(question|plan|provided_evidence\[\d+\]))$')

    def synthetic(self):
        evidence = [dict(evidence_id='table_1', source_type='table', raw_content=['Revenue', '100']),
                    dict(evidence_id='table_2', source_type='table', raw_content=['Revenue', '100'])]
        issue = dict(code='value_mismatch', message='m', status='error', step_id='s1', operand_index=0,
                     evidence_id='table_1', details={'candidates': [100]})
        report = dict(status='invalid', issues=[issue], execution=None,
                      repair_context=dict(qid='x', question='Q?', provided_evidence=copy.deepcopy(evidence),
                                          plan=None, final_result=None, validation_scope='s'))
        obs = lambda tool, result: dict(role='user', content=dumps({'observation': dict(tool=tool, result=result)}))
        return [dict(role='system', content='sys'), dict(role='user', content='Q?'),
                obs('search_evidence', copy.deepcopy(evidence)),
                obs('read_evidence', dict(evidence=evidence[:1], items=[], units=[])),
                dict(role='assistant', content='{}'), obs('check_inputs', report),
                dict(role='user', content='ONE REPAIR ONLY\n- ' + dumps(issue))], issue

    def test_unconfirmed_values_are_kept(self):
        messages, issue = self.synthetic()
        original = copy.deepcopy(messages)
        sent, removed = deduplicated_repair_input(messages)
        self.assertEqual(messages, original)  # Input never mutated.
        report = json.loads(sent[5]['content'])['observation']['result']
        # table_2 has the same raw content as table_1 but is not in the read output: kept in both places.
        self.assertEqual(report['repair_context']['provided_evidence'], [original_evidence('table_2', messages)])
        search = json.loads(sent[2]['content'])['observation']['result']
        self.assertEqual(search[1], original_evidence('table_2', messages))
        self.assertEqual(search[0], dict(evidence_id='table_1', source_type='table'))
        self.assertNotIn('issues', report)
        # An issue that the repair request does not repeat keeps the whole issue list.
        messages[-1]['content'] = 'ONE REPAIR ONLY\n- ' + dumps(dict(issue, step_id='s2'))
        sent, _ = deduplicated_repair_input(messages)
        self.assertEqual(json.loads(sent[5]['content'])['observation']['result']['issues'], [issue])
        # A changed evidence record (same ID, different content) is kept.
        messages, _ = self.synthetic()
        payload = json.loads(messages[5]['content'])
        payload['observation']['result']['repair_context']['provided_evidence'][0]['raw_content'] = ['Revenue', '101']
        messages[5]['content'] = dumps(payload)
        sent, _ = deduplicated_repair_input(messages)
        kept = json.loads(sent[5]['content'])['observation']['result']['repair_context']['provided_evidence']
        self.assertEqual([e['raw_content'] for e in kept], [['Revenue', '101'], ['Revenue', '100']])
        self.assertTrue(all(r['characters'] > 0 for r in removed))

    def test_measurement_uses_actual_input(self):
        for variant in ('B4', 'B6'):
            capture = Capture()
            run, engine = run_with(m(variant), [BAD_PLAN, INSUFFICIENT], callbacks=[capture])
            b3, e3 = run_with(m('B3'), [BAD_PLAN, INSUFFICIENT])
            self.assertEqual(capture.prompts, [dumps(x) for x in engine.inputs])  # Callbacks see the real input.
            calls = [e for e in run.history if e['event'] == 'llm']
            self.assertEqual([c['metrics']['input_tokens'] for c in calls], [len(dumps(x)) for x in engine.inputs])
            self.assertEqual(run.metrics.input_tokens, sum(len(dumps(x)) for x in engine.inputs))
            self.assertEqual(run.metrics.max_context_length, max(len(dumps(x)) for x in engine.inputs))
            self.assertLess(run.metrics.input_tokens, b3.metrics.input_tokens)
            self.assertTrue(run.callback_counts['matches_engine_and_tools'])
            cost = next(e for e in run.history if e['event'] == 'repair_cost')
            event = next(e for e in run.history if e['event'] == 'repair_input')
            self.assertEqual(cost['input_tokens'], len(dumps(engine.inputs[1])))
            self.assertGreater(event['build_latency'], 0)
            self.assertGreaterEqual(cost['elapsed'], event['build_latency'] + cost['llm_latency'])

    def test_p1b_and_default_m_unchanged(self):
        script = [tool('read_evidence', evidence_id='table_20'), final(100, unit='million', evidence_ids=['table_20']),
                  final(100, unit='$ million', evidence_ids=['table_20'])]
        run, engine = run_with(run_p1_b, script, engine_class=FormatEngine)
        self.assertTrue(any(e['event'] == 'repair_llm' for e in run.history))
        self.assertFalse(any(e['event'] == 'repair_input' for e in run.history))
        self.assertEqual(engine.inputs[-1], run.messages[:len(engine.inputs[-1])])
        run, engine = run_with(run_m, [BAD_PLAN, planned(plan(*SUBTRACT), '$ million')], engine_class=FormatEngine)
        self.assertFalse(any(e['event'] == 'repair_input' for e in run.history))
        self.assertEqual(engine.inputs[1], run.messages[:len(engine.inputs[1])])


def original_evidence(evidence_id, messages):
    search = json.loads(messages[2]['content'])['observation']['result']
    return next(e for e in search if e['evidence_id'] == evidence_id)


class IndependenceTests(unittest.TestCase):
    SCRIPTS = ([BAD_PLAN, planned(plan(*SUBTRACT), '$ million')], [direct_json(999, '$ million'), INSUFFICIENT],
               [BAD_PLAN, INSUFFICIENT], [planned(plan(*SUBTRACT), 'million')], [INSUFFICIENT])

    def test_initial_stage_identical_b3_to_b6(self):
        for script in self.SCRIPTS:
            runs = {v: run_with(m(v), script) for v in B3_FAMILY}
            base_run, base_engine = runs['B3']
            for variant, (run, engine) in runs.items():
                self.assertEqual(engine.inputs[0], base_engine.inputs[0], variant)
                self.assertEqual(engine.formats[0], 'plan_response')
                self.assertEqual(before_repair(run), before_repair(base_run), variant)
                self.assertLessEqual(run.metrics.llm_calls, 2)
                self.assertLessEqual(run.metrics.repair_count, 1)
                tools = [e['tool'] for e in run.history if e['event'] == 'tool']
                self.assertEqual(tools.count('search_evidence') + tools.count('read_evidence'), 2)

    def test_factor_pairs(self):
        for script in self.SCRIPTS[:3]:
            engines = {v: run_with(m(v), script)[1] for v in B3_FAMILY}
            self.assertEqual(engines['B3'].inputs[1], engines['B5'].inputs[1])  # Same repair input.
            self.assertEqual(engines['B4'].inputs[1], engines['B6'].inputs[1])
            self.assertNotEqual(engines['B3'].inputs[1], engines['B4'].inputs[1])
            self.assertEqual(engines['B3'].formats, engines['B4'].formats)  # Same repair grammar.
            self.assertEqual(engines['B5'].formats, engines['B6'].formats)

    def test_definitions(self):
        b3 = vv.verification_definition('B3')
        added = {'repair_structure', 'repair_formats', 'repair_input', 'repair_operator_arity'}
        self.assertFalse(added & set(b3))
        for variant, (dedup, calculator) in (('B4', (True, False)), ('B5', (False, True)), ('B6', (True, True))):
            definition = vv.verification_definition(variant)
            self.assertEqual(set(definition) - set(b3), added)
            same = {k: v for k, v in definition.items() if k in b3 and k not in ('variant', 'repair_grammar_sha256')}
            self.assertEqual(same, {k: v for k, v in b3.items() if k in same})  # Prompt/contract/checks = B3.
            self.assertEqual(definition['repair_structure'], dict(input_dedup=dedup, calculator_grammar=calculator))
            self.assertEqual(definition['repair_operator_arity'], dict(_ARITY) if calculator else None)
            self.assertEqual(definition['repair_input'] is not None, dedup)
            grammars = set(definition['repair_grammar_sha256'])
            self.assertEqual(ARITY_GRAMMAR in grammars, calculator)
            self.assertIn('direct_or_insufficient_response', grammars)
        self.assertNotEqual(vv.verification_definition('B4'), vv.verification_definition('B6'))


class StoreAndAnalysisTests(unittest.TestCase):
    setUp = tpe.ExperimentStoreTests.setUp
    tearDown = tpe.ExperimentStoreTests.tearDown

    @property
    def b3_root(self):
        return Path(self.temp.name) / 'drive' / 'verification_experiment'

    @property
    def new_root(self):
        return Path(self.temp.name) / 'drive' / 'repair_structure_experiment'

    def run_new(self, labels=tuple(rse.LABELS), *, shard='shard-one', engine=None, **kwargs):
        engine = engine or rse.SharedEngine(lambda **kw: tpe.ScriptedEngine())
        with patch.object(pe, 'RUNTIME_SHARD', shard):
            reports = rse.run_all(self.repo, self.new_root, labels=labels, splits=tuple(rse.SPLITS),
                                  revision='test-revision', engine_factory=engine, runtime=Runtime(),
                                  provenance_factory=tpe.provenance, **kwargs)
        return reports, engine

    def test_stores_definitions_resume_and_mismatch(self):
        reports, engine = self.run_new()
        self.assertEqual((engine.loads, len(reports), sum(r['executed'] for r in reports)), (1, 6, 21))
        for label, (condition, prompt, verification) in rse.LABELS.items():
            for split in rse.SPLITS:
                manifest, _, records = read_store(self.new_root / label / split / 'shard-one')
                common = manifest['common']
                self.assertEqual((common['settings']['conditions'], common['settings']['prompt_variant'],
                                  common['settings']['verification_variant']), ([condition], prompt, verification))
                self.assertEqual(common['verification'], vv.verification_definition(verification))
                for record in records.values():
                    self.assertLessEqual(record['run']['metrics']['llm_calls'], 2)
                    self.assertTrue(record['run']['callback_counts']['matches_engine_and_tools'])
        repairs = [(msgs, fmt) for msgs, fmt in engine.engine.calls if 'ONE REPAIR ONLY' in msgs[-1]['content']]
        self.assertIn(ARITY_GRAMMAR, {fmt for _, fmt in repairs})
        self.assertTrue(all(r['error'] is None and r['missing'] == [] for r in rse.status(self.repo, self.new_root)))
        reports, engine = self.run_new(shard='shard-two', resume=True)
        self.assertEqual((sum(r['executed'] for r in reports), engine.loads), (0, 0))
        with self.assertRaises(FileExistsError):
            self.run_new(labels=('A1_B4',), shard='shard-three')
        shutil.copytree(self.new_root / 'A1_B4' / 'dev' / 'shard-one', self.new_root / 'A1_B5' / 'dev' / 'shard-x')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            rse.completed(self.new_root, 'A1_B5', 'dev')
        with self.assertRaises(KeyError):  # The verification runner does not know these labels.
            ve.completed(self.new_root, 'A1_B4', 'dev')
        config = rse.store_config(self.repo, self.new_root / 'x', 'A1_B6', 'dev', revision='r')
        self.assertEqual(RunnerConfig.model_validate(config).common()['verification_variant'], 'B6')
        self.assertEqual(list(rse.definitions()), list(rse.LABELS))

    def test_analysis_reuses_p1_b3_and_reports_factors(self):
        with patch.object(pe, 'RUNTIME_SHARD', 'shard-one'):
            pe.run_all(self.repo, self.root, labels=('P1',), splits=tuple(pe.SPLITS), revision='test-revision',
                       engine_factory=pe.SharedEngine(lambda **kw: tpe.ScriptedEngine()), runtime=Runtime(),
                       provenance_factory=tpe.provenance)
            ve.run_all(self.repo, self.b3_root, labels=('A1_B3',), splits=tuple(ve.SPLITS), revision='test-revision',
                       engine_factory=ve.SharedEngine(lambda **kw: tpe.ScriptedEngine()), runtime=Runtime(),
                       provenance_factory=tpe.provenance)
        self.run_new()
        out = Path(self.temp.name) / 'analysis'
        tables = rsa.analyze(self.repo, self.root, self.b3_root, self.new_root, self.answers, out)
        final = {r['label']: r for r in tables['final_performance']}
        self.assertEqual(list(final), list(rsa.LABELS))
        self.assertEqual([final[l]['reused'] for l in rsa.LABELS], [True, False, False, False, False])
        self.assertEqual([r['comparison'] for r in tables['pairwise']], [p[0] for p in rsa.PAIRWISE])
        self.assertEqual(tables['pairwise'][0]['interpretation'], rsa.INTERPRETATION['B3->B4'])
        self.assertEqual(len(tables['vs_p1']), 4)
        self.assertTrue(all(r['compatible'] for r in tables['compatibility']))
        identity = [r for r in tables['initial_identity'] if r['qid'] == 'ALL']
        self.assertEqual([r['comparison'] for r in identity], ['B3 vs B4', 'B3 vs B5', 'B3 vs B6'])
        self.assertTrue(all(r['raw_response_equal'] == r['compared'] == 7 for r in identity))
        summary = {r['comparison']: r for r in tables['repair_identity'] if r['qid'] == 'ALL'}
        self.assertEqual(list(summary), [x[0] for x in rsa.REPAIR_IDENTITY])
        for row in summary.values():
            self.assertEqual(row['equal'], row['compared'])
            self.assertEqual(row['compared'], 3)  # Q2, Q4 (direct) and Q3 (plan) are repaired in every label.
        detail = {r['label']: r for r in tables['repair_detail']}
        self.assertEqual(set(detail), {'A1_B3', 'A1_B4', 'A1_B5', 'A1_B6'})
        for label, row in detail.items():
            self.assertEqual((row['repairs'], row['repair_plan_responses'], row['repair_plan_execution_ok']), (3, 1, 1))
            self.assertEqual(row['post_repair_unsupported_operator'] + row['post_repair_arity'], 0)
            self.assertEqual(row['repaired_W->C'] + row['repaired_W->W'] + row['repaired_C->W'] + row['repaired_C->C'],
                             3)
        self.assertIsNone(detail['A1_B3']['mean_repair_input_characters_removed'])
        self.assertGreater(detail['A1_B4']['mean_repair_input_characters_removed'], 0)
        self.assertLess(detail['A1_B4']['mean_repair_input_tokens'], 10 ** 9)
        completeness = {r['label']: r for r in tables['validation_completeness']}
        for row in completeness.values():
            self.assertEqual(row['runs'], 7)
            self.assertEqual(row['numeric_passed'] + row['numeric_partial'] + row['numeric_failed']
                             + row['numeric_not_run'], row['numeric_answers'])
            if row['numeric_passed'] == 0:
                self.assertIsNone(row['passed_precision'])
        factors = {r['comparison']: r for r in tables['factor_effects']}
        self.assertEqual(list(factors), [p[0] for p in rsa.FACTORS])
        self.assertIn('final_accuracy_diff_pp', factors['B3->B4'])
        for name in ('repair_detail', 'validation_completeness', 'factor_effects', 'repair_identity',
                     'final_performance', 'pairwise', 'per_question'):
            self.assertTrue((out / f'{name}.csv').exists(), name)
        analysis = json.loads((out / 'analysis.json').read_text(encoding='utf-8'))
        self.assertEqual(analysis['roots'], {'A1_B3': str(self.b3_root)})
        # Earlier stores were only read.
        self.assertEqual(len(list((self.b3_root / 'A1_B3' / 'dev').iterdir())), 1)


class NotebookTests(unittest.TestCase):
    def test_repair_structure_notebooks_compile_without_outputs(self):
        root = Path(__file__).resolve().parents[1]
        files = sorted((root / 'notebooks').glob('*_Repair_Structure_*.ipynb'))
        self.assertEqual([f.name[:2] for f in files], ['19', '20'])
        for file in files:
            nb = json.loads(file.read_text(encoding='utf-8'))
            for cell in nb['cells']:
                self.assertFalse(cell.get('outputs'))
                if cell['cell_type'] == 'code':
                    compile(''.join(cell['source']).replace('!', '#!'), str(file), 'exec')
