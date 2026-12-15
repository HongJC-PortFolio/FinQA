"""Initial-plan prompt experiment (P1 vs M-A0..A3): synthetic data, fake engine, CPU only."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from agents.harness import dumps
from agents.llm_engine import GENERATION_SETTINGS, GenerationResult
from agents.measurement import CallMetrics
from agents.model_loader import MODEL_ID
from agents.p1 import build_p1_messages, run_p1
from agents.plan_once import planning_messages, prompt_schema
from agents.prompt_policy import PLAN_EXAMPLES, PLAN_OUTPUT_RULES, REACT_OUTPUT_RULES
from agents import prompt_variants as pv
from agents.strategies import run_m
from experiments import prompt_experiment as pe
from experiments.prompt_analysis import analyze, run_summary
from experiments.runner_config import RunnerConfig
from experiments.runner_storage import read_store
from test_baselines import question, final, tool, plan, step, doc, const
from test_experiment_runner import Runtime
from test_strategies import invoke, planned, direct

VARIANT_TEXT = {'A1': pv.A1_INSTRUCTION, 'A3': pv.A3_INSTRUCTION}


def system(variant):
    return pv.variant_messages(question(), variant)[0]['content']


class PromptVariantTests(unittest.TestCase):
    def test_a0_is_exactly_existing_m_prompt(self):
        self.assertEqual(pv.variant_messages(question(), 'A0'), planning_messages(question()))
        default, engine_default = invoke(run_m, [direct()])
        a0, engine_a0 = invoke(lambda *a, **k: run_m(*a, prompt_variant='A0', **k), [direct()])
        self.assertEqual(engine_default.inputs, engine_a0.inputs)
        self.assertEqual(default.result, a0.result)

    def test_a1_a3_only_append_their_instruction(self):
        base = system('A0')
        for variant, text in VARIANT_TEXT.items():
            with self.subTest(variant=variant):
                self.assertEqual(system(variant), base + '\n\n' + text)
                for other, other_text in VARIANT_TEXT.items():
                    if other != variant:
                        self.assertNotIn(other_text, system(variant))
                self.assertNotIn('Example 1', system(variant))
        for line in ('Each binary operator requires exactly two operands.',
                     'Each unary operator requires exactly one operand.',
                     'constant operands only for mathematical constants or required calculation factors'):
            self.assertIn(line, pv.A1_INSTRUCTION)
        self.assertIn('5. Check that the planned operations are executable.', pv.A3_INSTRUCTION)
        self.assertIn('Do not include additional explanations.', pv.A3_INSTRUCTION)

    def test_a2_reuses_existing_examples_without_duplication(self):
        a2 = system('A2')
        self.assertEqual(a2.replace(pv.A2_OUTPUT_RULES, PLAN_OUTPUT_RULES), system('A0'))
        self.assertNotIn(PLAN_OUTPUT_RULES, a2)
        lines = [json.dumps(e, separators=(',', ':')) for e in PLAN_EXAMPLES]
        for line in lines:
            self.assertEqual(a2.count(line), 1)
        # Exactly the four existing JSON examples: no new or duplicated output example.
        json_lines = [l for l in pv.A2_OUTPUT_RULES.splitlines() if l.startswith('{"kind"')]
        self.assertEqual(json_lines, lines)
        self.assertIn('Example 1\nQuestion: What is half of the reported value?\nEvidence:\n'
                      'example_row: Reported value = 24\nExpected response:\n' + lines[0], a2)
        self.assertIn('Example 2\nQuestion: What is the average of the two reported values?\nEvidence:\n'
                      'example_row: First value = 24\nexample_text: Second value = 6\nExpected response:\n' + lines[1], a2)
        self.assertNotIn('Example 3', a2)
        for text in VARIANT_TEXT.values():
            self.assertNotIn(text, a2)

    def test_a2_example_evidence_matches_existing_json(self):
        single, multi = (e['response']['plan']['steps'] for e in pv.A2_EXAMPLES)
        self.assertEqual(single, PLAN_EXAMPLES[0]['plan']['steps'])
        self.assertEqual(multi, PLAN_EXAMPLES[1]['plan']['steps'])
        self.assertEqual([(o['evidence_id'], o['value']) for o in single[0]['operands'] if o['kind'] == 'document'],
                         [('example_row', 24)])
        self.assertEqual([(o['evidence_id'], o['value']) for o in multi[0]['operands']],
                         [('example_row', 24), ('example_text', 6)])
        self.assertEqual((single[0]['operator'], multi[0]['operator'], multi[1]['operator']), ('divide', 'add', 'divide'))
        for example in pv.A2_EXAMPLES:
            for line in example['evidence']:
                eid, value = line.split(': ')
                self.assertTrue(value.endswith(' = 24') or value.endswith(' = 6'))
                self.assertIn(eid, ('example_row', 'example_text'))

    def test_contract_schema_policy_kept_and_no_dataset_content(self):
        for variant in pv.PROMPT_VARIANTS:
            content = system(variant)
            self.assertIn('Schema: ' + dumps(prompt_schema()) + '\n', content)
            self.assertIn('Output contract: top-level kind is "plan", "direct", or "insufficient_evidence".', content)
            definition = pv.prompt_definition(variant)
            self.assertEqual(definition['system_prompt'], content)
            self.assertEqual(definition['system_prompt_sha256'], hashlib.sha256(content.encode()).hexdigest())
        self.assertEqual(len({pv.prompt_definition(v)['system_prompt_sha256'] for v in pv.PROMPT_VARIANTS}), 4)
        # Added text carries no dataset question IDs, answers or scoring metadata.
        for added in (pv.A1_INSTRUCTION, pv.A3_INSTRUCTION, pv.A2_OUTPUT_RULES):
            for forbidden in ('D0', 'E0', 'exe_ans', 'answer_text', 'is_percent', 'gold', 'revenue', '%'):
                self.assertNotIn(forbidden, added)
        with self.assertRaises(ValueError):
            pv.variant_messages(question(), 'A4')

    def test_p1_and_react_prompts_unchanged(self):
        content = build_p1_messages(question())[0]['content']
        for text in (*VARIANT_TEXT.values(), 'Example 1', 'Other format examples'):
            self.assertNotIn(text, content)
            self.assertNotIn(text, REACT_OUTPUT_RULES)
        script = [tool('read_evidence', evidence_id='table_20'), final(100, unit='$', evidence_ids=['table_20'])]
        result, engine = invoke(run_p1, script)
        self.assertEqual(engine.inputs[0], build_p1_messages(question()))

    def test_repair_prompt_unchanged_and_history_kept(self):
        script = [direct(999), direct(100)]
        default, engine_default = invoke(run_m, script)
        for variant in pv.PROMPT_VARIANTS:
            with self.subTest(variant=variant):
                result, engine = invoke(lambda *a, **k: run_m(*a, prompt_variant=variant, **k), script)
                self.assertEqual(len(engine.inputs), 2)
                self.assertEqual(engine.inputs[1][-1], engine_default.inputs[1][-1])
                self.assertEqual(engine.inputs[1][1:], engine_default.inputs[1][1:])
                self.assertEqual(engine.inputs[1][0]['content'], system(variant))
                self.assertEqual(result.result, default.result)


class InitialRecordTests(unittest.TestCase):
    def run_variant(self, script, variant='A1'):
        return invoke(lambda *a, **k: run_m(*a, prompt_variant=variant, **k), script)

    def test_default_paths_record_nothing_new(self):
        result, _ = invoke(run_m, [direct(999), direct(100)])
        self.assertFalse([e for e in result.history if e['event'] == 'initial_result'])

    def test_variant_history_equals_default_plus_initial_event(self):
        for script in ([direct(999), direct(100)], [planned(plan(step('s1', 'subtract', doc(120), doc(100))), '$')],
                       ['{"kind":"insufficient_evidence"}'], ['{"kind":']):
            default, _ = invoke(run_m, script)
            variant, _ = self.run_variant(script)
            stripped = [e for e in variant.history if e['event'] != 'initial_result']
            self.assertEqual(stripped, default.history)
            self.assertEqual((variant.result, variant.termination_reason), (default.result, default.termination_reason))
            self.assertEqual(variant.metrics.model_dump(exclude={'total_latency'}),
                             default.metrics.model_dump(exclude={'total_latency'}))

    def test_calculation_success(self):
        result, _ = self.run_variant([planned(plan(step('s1', 'subtract', doc(120), doc(100))), '$')])
        facts = run_summary(result.to_dict())
        self.assertEqual(facts['initial_outcome'], 'calculated')
        self.assertEqual((facts['initial_result']['status'], facts['initial_result']['answer']), ('answered', 20))
        self.assertTrue(facts['initial_calc_attempted'] and facts['initial_calc_success'])
        self.assertFalse(facts['repaired'])
        self.assertEqual(facts['initial_result'], result.result.model_dump())

    def test_calculation_failure_then_repair_keeps_initial(self):
        bad = planned(plan(step('s1', 'percent', doc(120), doc(100))), '$')
        good = planned(plan(step('s1', 'subtract', doc(120), doc(100))), '$')
        result, engine = self.run_variant([bad, good])
        facts = run_summary(result.to_dict())
        self.assertEqual(facts['initial_outcome'], 'calculation_failed')
        self.assertEqual(facts['initial_result']['status'], 'failed')
        self.assertTrue(facts['initial_calc_attempted'])
        self.assertFalse(facts['initial_calc_success'])
        self.assertEqual(facts['initial_validation'], 'failed')
        self.assertTrue(facts['repaired'] and facts['repair_output_valid'])
        self.assertEqual((result.result.status, result.result.answer), ('answered', 20))
        self.assertEqual(len(engine.inputs), 2)

    def test_direct_and_insufficient(self):
        for script, outcome, status in (([direct()], 'direct', 'answered'),
                                        (['{"kind":"insufficient_evidence"}'], 'insufficient_evidence',
                                         'insufficient_evidence')):
            result, _ = self.run_variant(script)
            facts = run_summary(result.to_dict())
            self.assertEqual((facts['initial_outcome'], facts['initial_result']['status']), (outcome, status))
            self.assertFalse(facts['initial_calc_attempted'])

    def test_json_and_schema_failures_have_no_candidate(self):
        for raw, outcome in (('{"kind":', 'json_parse_failure'), ('{"kind":"plan"}', 'schema_validation_failure')):
            result, engine = self.run_variant([raw])
            facts = run_summary(result.to_dict())
            self.assertFalse(facts['initial_recorded'])
            self.assertEqual(facts['initial_outcome'], outcome)
            self.assertEqual(facts['initial_result'], {'status': 'failed', 'answer': None})
            self.assertEqual((len(engine.inputs), result.metrics.repair_count), (1, 0))

    def test_engine_error_is_system_error(self):
        result, _ = self.run_variant([RuntimeError('boom')])
        facts = run_summary(result.to_dict())
        self.assertEqual(facts['initial_outcome'], 'system_or_model_error')
        self.assertIsNone(facts['initial_call'])

    def test_repair_success_and_failure_preserve_initial(self):
        ok, _ = self.run_variant([direct(999), direct(100)])
        bad, _ = self.run_variant([direct(999), direct(998)])
        for run, final_status, final_answer, revalidation in ((ok, 'answered', 100, 'passed'),
                                                              (bad, 'failed', None, 'failed')):
            facts = run_summary(run.to_dict())
            self.assertEqual(facts['initial_result']['answer'], 999)
            self.assertEqual(facts['initial_validation'], 'failed')
            self.assertTrue(facts['repaired'])
            self.assertEqual(facts['revalidation'], revalidation)
            self.assertEqual((run.result.status, run.result.answer), (final_status, final_answer))
            self.assertEqual(facts['repair_answer_generated'], final_status == 'answered')
        self.assertEqual(run_summary(bad.to_dict())['initial_result']['status'], 'answered')

    def test_costs_split_between_initial_and_repair_calls(self):
        calls = iter([CallMetrics(True, 1000, 50, 1000, 2.0), CallMetrics(True, 1400, 30, 1400, 1.5)])

        class Costed:
            def __init__(self): self.inputs, self.outputs = [], [direct(999), direct(100)]
            def generate(self, messages):
                self.inputs.append(messages)
                return GenerationResult(self.outputs.pop(0), next(calls))
        from agents.gpu_memory import GpuMemoryMonitor
        from test_baselines import Clock, NoCuda
        run = run_m(question(), Costed(), prompt_variant='A2', memory_monitor=GpuMemoryMonitor(cuda=NoCuda()),
                    clock=Clock())
        facts = run_summary(run.to_dict())
        self.assertEqual((facts['initial_call']['input_tokens'], facts['initial_call']['output_tokens'],
                          facts['initial_call']['latency']), (1000, 50, 2.0))
        self.assertEqual((facts['repair_call']['input_tokens'], facts['repair_call']['output_tokens'],
                          facts['repair_call']['latency']), (1400, 30, 1.5))
        self.assertEqual((facts['repair_cost']['input_tokens'], facts['repair_cost']['output_tokens']), (1400, 30))
        self.assertEqual((run.metrics.input_tokens, run.metrics.output_tokens, run.metrics.llm_calls), (2400, 80, 2))
        self.assertEqual(run.metrics.max_context_length, 1400)
        self.assertTrue(run.callback_counts['matches_engine_and_tools'])

    def test_call_budget_one_initial_one_repair(self):
        for variant in pv.PROMPT_VARIANTS:
            result, engine = self.run_variant([direct(999), direct(998), direct(997), direct(996)], variant)
            self.assertEqual(len(engine.inputs), 2)
            self.assertEqual((result.metrics.llm_calls, result.metrics.repair_count), (2, 1))
            default, _ = invoke(run_m, [direct(999), direct(998)])
            self.assertEqual(result.metrics.tool_calls, default.metrics.tool_calls)

    def test_retrieval_identical_across_variants(self):
        def tools(run):
            return [(e['tool'], e['arguments'], e['output']) for e in run.history
                    if e['event'] == 'tool' and e['tool'] in ('search_evidence', 'read_evidence')]
        base, engine0 = invoke(run_m, [direct()])
        for variant in pv.PROMPT_VARIANTS:
            run, engine = self.run_variant([direct()], variant)
            self.assertEqual(tools(run), tools(base))
            self.assertEqual(engine.inputs[0][1:], engine0.inputs[0][1:])


# ---------- Runner, storage, analysis (synthetic repo) ----------

DEV = {'Q1': 'ok', 'Q2': 'repair', 'Q3': 'calcfail', 'Q4': 'flip', 'Q5': 'badjson'}
UNANS = {'U1': 'unans', 'U2': 'answers_unans'}
GOLD = {'Q1': 100, 'Q2': 100, 'Q3': 20, 'Q4': 100, 'Q5': 100}


class ScriptedEngine:
    """Deterministic replies chosen from the question tag; mimics a constrained engine."""
    constrained_decoding = True
    constrained_repair = True

    def __init__(self):
        self.calls = []

    def metadata(self):
        return dict(model_id=MODEL_ID, requested_revision='test-revision', model_revision='a' * 40,
                    tokenizer_revision='a' * 40, generation=GENERATION_SETTINGS, versions={'fake': '1'},
                    constrained_decoding=True, constrained_repair=True,
                    constrained_decoding_info=dict(schema_version='v1-strict-schema', compile_seconds=0.5))

    def generate(self, messages, response_format=None):
        self.calls.append((copy.deepcopy(messages), response_format))
        return GenerationResult(self.reply(messages, response_format), CallMetrics(True, 50, 5, 50, 0.25))

    def reply(self, messages, response_format):
        if messages[0]['content'] == 'Reply with the number 1.':
            return '1'
        tag = next(m['content'] for m in messages if m['role'] == 'user').rsplit('#', 1)[1]
        repair = 'ONE REPAIR ONLY' in messages[-1]['content']
        if response_format in ('action', 'final_action'):  # P1
            if not any(m['role'] == 'assistant' for m in messages):
                return tool('read_evidence', evidence_id='table_20')
            if tag in ('unans', 'answers_unans'):
                return final(None, status='insufficient_evidence')
            return final(100, unit='$', evidence_ids=['table_20'])
        if tag == 'ok':
            return direct()
        if tag == 'repair':
            return direct(100) if repair else direct(999)
        if tag == 'calcfail':
            return planned(plan(step('s1', 'subtract', doc(120), doc(100))), '$') if repair else \
                planned(plan(step('s1', 'percent', doc(120), doc(100))), '$')
        if tag == 'flip':
            return direct(20, 'text_2') if repair else direct(100, 'text_2')
        if tag == 'badjson':
            return '{"kind":'
        if tag == 'unans':
            return '{"kind":"insufficient_evidence"}'
        if tag == 'answers_unans':
            return direct()
        raise AssertionError(tag)


def provenance():
    return dict(commit='c' * 40, branch='test', worktree_status='', source_sha256='s' * 64)


class ExperimentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Path(self.temp.name) / 'repo'
        self.root = Path(self.temp.name) / 'drive' / 'prompt_experiment'
        data = self.repo / 'data_processed'
        data.mkdir(parents=True)
        for name, items, manifest_name in (('dev', DEV, 'manifest.json'), ('dev_unans', UNANS, 'dev_unans_manifest.json')):
            questions = '\n'.join(question().model_copy(update={'qid': q, 'question': f'What was revenue? #{tag}'})
                                  .model_dump_json() for q, tag in items.items()).encode()
            answers = '\n'.join(json.dumps(dict(qid=q, type='unanswerable', answer_type='none', exe_ans=None,
                answer_text='', is_percent=False) if name == 'dev_unans' else dict(qid=q, type='single',
                answer_type='number', exe_ans=GOLD[q], answer_text=str(GOLD[q]), is_percent=False)) for q in items).encode()
            (data / f'{name}_questions.jsonl').write_bytes(questions)
            (data / f'{name}_answers.jsonl').write_bytes(answers)
            (data / manifest_name).write_text(json.dumps(dict(output_sha256={
                f'{name}_questions.jsonl': hashlib.sha256(questions).hexdigest(),
                f'{name}_answers.jsonl': hashlib.sha256(answers).hexdigest()},
                id_map={'dev': dict.fromkeys(items, 'synthetic')})), encoding='utf-8')
        self.answers = {'dev': data / 'dev_answers.jsonl', 'dev_unans': data / 'dev_unans_answers.jsonl'}

    def tearDown(self):
        self.temp.cleanup()

    def run_all(self, labels=tuple(pe.LABELS), splits=tuple(pe.SPLITS), *, engine=None, shard='shard-one', **kwargs):
        engine = engine or pe.SharedEngine(lambda **kw: ScriptedEngine())
        with patch.object(pe, 'RUNTIME_SHARD', shard):
            reports = pe.run_all(self.repo, self.root, labels=labels, splits=splits, revision='test-revision',
                                 engine_factory=engine, runtime=Runtime(), provenance_factory=provenance, **kwargs)
        return reports, engine

    def test_all_conditions_paths_settings_and_single_engine_load(self):
        opened, active = [], [True]

        def hook(event, args):  # Audit hooks cannot be removed; it goes inert after this run.
            if active[0] and event == 'open' and args and isinstance(args[0], (str, bytes, Path)):
                opened.append(str(args[0]))
        sys.addaudithook(hook)
        try:
            reports, engine = self.run_all()
        finally:
            active[0] = False
        self.assertTrue(any(p.endswith('dev_questions.jsonl') for p in opened))
        self.assertEqual([p for p in opened if p.endswith('_answers.jsonl')], [])
        self.assertEqual(engine.loads, 1)
        self.assertEqual(len(reports), 10)
        self.assertEqual(sum(r['executed'] for r in reports), 35)
        for label, (condition, variant) in pe.LABELS.items():
            for split in pe.SPLITS:
                store = self.root / label / split / 'shard-one'
                manifest, _, records = read_store(store)
                settings = manifest['common']['settings']
                self.assertEqual((settings['conditions'], settings.get('prompt_variant')), ([condition], variant))
                self.assertEqual((settings['seed'], settings['order'], settings['cache_policy'], settings['warmup_calls'],
                                  settings['constrained_decoding'], settings['constrained_repair']),
                                 (42, 'random', 'gc_cuda', 1, True, True))
                if variant:
                    self.assertEqual(manifest['common']['prompt']['system_prompt_sha256'],
                                     pv.prompt_definition(variant)['system_prompt_sha256'])
                else:
                    self.assertNotIn('prompt', manifest['common'])
                    self.assertNotIn('prompt_variant', settings)
                for record in records.values():
                    run = record['run']
                    self.assertEqual(any(e['event'] == 'initial_result' for e in run['history']),
                                     variant is not None and DEV.get(record['qid']) != 'badjson')
                    self.assertLessEqual(run['metrics']['llm_calls'], 2 if variant else 8)
                    self.assertTrue(run['callback_counts']['matches_engine_and_tools'])
        # Same qid/condition -> same execution seed and order across A0..A3.
        def seeds(label):
            _, _, records = read_store(self.root / label / 'dev' / 'shard-one')
            return {k[0]: r['execution_seed'] for k, r in records.items()}
        self.assertTrue(seeds('A0') == seeds('A1') == seeds('A2') == seeds('A3'))
        rows = pe.status(self.repo, self.root)
        self.assertTrue(all(r['error'] is None and r['missing'] == [] for r in rows))
        # Variant initial prompt reached the engine; P1 got the ReAct prompt.
        systems = {messages[0]['content'] for messages, _ in engine.engine.calls if messages[0]['role'] == 'system'}
        for variant in pv.PROMPT_VARIANTS:
            self.assertIn(pv.prompt_definition(variant)['system_prompt'], systems)

    def test_rerun_skips_completed_including_failed(self):
        self.run_all(labels=('A1',))
        reports, _ = self.run_all(labels=('A1',))
        self.assertEqual([r['executed'] for r in reports], [0, 0])
        self.assertTrue(any(r['run']['result']['status'] == 'failed'
                            for r in read_store(self.root / 'A1' / 'dev' / 'shard-one')[2].values()))
        reports, engine = self.run_all(labels=('A1',), shard='shard-two', resume=True)
        self.assertEqual([r['executed'] for r in reports], [0, 0])
        self.assertEqual(engine.loads, 0)
        self.assertFalse((self.root / 'A1' / 'dev' / 'shard-two').exists())

    def test_new_runtime_shard_runs_only_missing_and_requires_resume(self):
        self.run_all(labels=('A2',), splits=('dev',), question_ids={'dev': ['Q1', 'Q2']})
        with self.assertRaises(FileExistsError):
            self.run_all(labels=('A2',), splits=('dev',), shard='shard-two')
        reports, _ = self.run_all(labels=('A2',), splits=('dev',), shard='shard-two', resume=True)
        self.assertEqual(reports[0]['executed'], 3)
        _, _, second = read_store(self.root / 'A2' / 'dev' / 'shard-two')
        self.assertEqual(sorted(k[0] for k in second), ['Q3', 'Q4', 'Q5'])
        self.assertEqual(pe.status(self.repo, self.root, labels=('A2',), splits=('dev',))[0]['missing'], [])

    def test_duplicate_corrupt_and_mismatched_stores_rejected(self):
        self.run_all(labels=('A1',), splits=('dev',))
        shard = self.root / 'A1' / 'dev' / 'shard-one'
        shutil.copytree(shard, shard.with_name('shard-copy'))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            pe.completed(self.root, 'A1', 'dev')
        shutil.rmtree(shard.with_name('shard-copy'))
        # Results of one prompt condition placed under another condition.
        shutil.copytree(shard, self.root / 'A3' / 'dev' / 'shard-one')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.run_all(labels=('A3',), splits=('dev',), shard='shard-two', resume=True)
        shutil.rmtree(self.root / 'A3')
        # Prompt text changed after results were stored.
        changed = dict(pv.prompt_definition('A1'), system_prompt_sha256='0' * 64)
        with patch.object(pe, 'prompt_definition', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'prompt hash'):
                self.run_all(labels=('A1',), splits=('dev',), shard='shard-two', resume=True)
        # Different code.
        with self.assertRaisesRegex(ValueError, 'different code'):
            with patch.object(pe, 'RUNTIME_SHARD', 'shard-two'):
                pe.run_all(self.repo, self.root, labels=('A1',), splits=('dev',), revision='test-revision',
                           engine_factory=pe.SharedEngine(lambda **kw: ScriptedEngine()), runtime=Runtime(),
                           provenance_factory=lambda: dict(provenance(), source_sha256='x' * 64), resume=True)
        # Corrupted record.
        record = next((shard / 'runs').glob('*.json'))
        record.write_text(record.read_text().replace('"qid"', '"qiid"', 1))
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            pe.completed(self.root, 'A1', 'dev')

    def test_runner_config_guards_and_default_unchanged(self):
        base = pe.store_config(self.repo, self.root / 'x', 'P1', 'dev', revision='r')
        self.assertNotIn('prompt_variant', RunnerConfig.model_validate(base).common())
        variant = pe.store_config(self.repo, self.root / 'x', 'A1', 'dev', revision='r')
        self.assertEqual(RunnerConfig.model_validate(variant).common()['prompt_variant'], 'A1')
        for bad in (dict(variant, conditions=['P1']), dict(variant, conditions=['M', 'P1']),
                    dict(base, prompt_variant='A2'), dict(variant, prompt_variant='A4')):
            with self.assertRaises(ValueError):
                RunnerConfig.model_validate(bad)

    def test_shared_engine_rejects_different_settings(self):
        engine = pe.SharedEngine(lambda **kw: ScriptedEngine())
        first = engine(revision='a', constrained_decoding=True)
        self.assertIs(engine(revision='a', constrained_decoding=True), first)
        with self.assertRaises(ValueError):
            engine(revision='b', constrained_decoding=True)
        self.assertEqual(engine.loads, 1)

    def test_analysis_initial_final_repair_and_p1_comparison(self):
        self.run_all(question_ids={'dev': ['Q1', 'Q2']})
        self.run_all(shard='shard-two', resume=True)  # Second runtime finishes the rest; merged at analysis.
        tables = analyze(self.repo, self.root, self.answers, Path(self.temp.name) / 'analysis')
        initial = {r['label']: r for r in tables['initial_performance']}
        self.assertEqual(set(initial), {'A0', 'A1', 'A2', 'A3'})
        a0 = initial['A0']
        # Q1 direct ok, Q2 999 (wrong), Q3 failed calc, Q4 100 (right), Q5 json fail; U1 refuse, U2 answers.
        self.assertEqual(a0['n'], 7)
        self.assertAlmostEqual(a0['initial_accuracy'], 3 / 7)
        self.assertAlmostEqual(a0['initial_dev_accuracy'], 2 / 5)
        self.assertAlmostEqual(a0['initial_dev_unans_accuracy'], 1 / 2)
        self.assertEqual((a0['json_parse_failures'], a0['schema_failures'], a0['no_initial_candidate']), (1, 0, 1))
        self.assertEqual((a0['calc_attempted'], a0['calc_success'], a0['calc_success_rate']), (1, 0, 0))
        self.assertEqual((a0['initial_answered'], a0['initial_insufficient'], a0['initial_failed']), (4, 1, 2))
        self.assertEqual(a0['initial_false_refusal_rate'], 0)
        repair = {r['label']: r for r in tables['verification_repair']}['A0']
        self.assertEqual(repair['repairs'], 3)
        self.assertEqual((repair['all_W->C'], repair['all_C->W'], repair['all_C->C'], repair['all_W->W']), (2, 1, 2, 2))
        self.assertEqual((repair['repaired_W->C'], repair['repaired_C->W']), (2, 1))
        self.assertAlmostEqual(repair['accuracy_change_pp'], 100 / 7)
        self.assertEqual(repair['mean_repair_input_tokens'], 50)
        final = {r['label']: r for r in tables['final_efficiency']}
        self.assertAlmostEqual(final['A0']['final_accuracy'], 4 / 7)
        self.assertAlmostEqual(final['P1']['final_accuracy'], 6 / 7)  # Q1,Q2,Q4,Q5 (100) + U1,U2 refuse; Q3 wrong
        self.assertIsNone(final['P1']['mean_peak_vram'])
        self.assertEqual(final['P1']['measured_peak_vram'], 0)
        self.assertEqual(final['A0']['mean_initial_llm_input_tokens'], 50)
        compare = {r['label']: r for r in tables['vs_p1']}['A0']
        self.assertEqual(compare['compared_questions'], 7)
        self.assertAlmostEqual(compare['accuracy_diff_pp'], 100 * (4 / 7 - 6 / 7))
        self.assertIsNone(compare['reduction_rate_peak_vram'])
        self.assertIsNotNone(compare['reduction_rate_input_tokens'])
        flags = {(r['label'], r['qid']): r['validation_review_flag'] for r in tables['per_question'] if r['label'] == 'A0'}
        self.assertEqual(flags[('A0', 'Q4')], 'review:correct_but_failed_validation')
        wide = {r['qid']: r for r in tables['per_question_wide']}
        self.assertEqual(wide['Q4']['A2_transition'], 'C->W')
        self.assertTrue(all(r['missing'] == [] and r['callback_mismatches'] == 0 for r in tables['integrity']))
        self.assertEqual({r['shards'] for r in tables['integrity']}, {1, 2})
        for name in ('initial_performance', 'verification_repair', 'final_efficiency', 'vs_p1', 'per_question',
                     'per_question_wide', 'error_codes', 'validation_crosstab', 'integrity', 'analysis'):
            self.assertTrue(list((Path(self.temp.name) / 'analysis').glob(name + '.*')), name)

    def test_analysis_rejects_missing_runs_and_foreign_answers(self):
        self.run_all(question_ids={'dev': ['Q1'], 'dev_unans': ['U1']})
        with self.assertRaisesRegex(ValueError, 'missing executions'):
            analyze(self.repo, self.root, self.answers, Path(self.temp.name) / 'a1')
        tables = analyze(self.repo, self.root, self.answers, Path(self.temp.name) / 'a2', allow_partial=True)
        a0 = {r['label']: r for r in tables['initial_performance']}['A0']
        self.assertEqual((a0['completed'], a0['initial_failed']), (2, 5))
        wrong = Path(self.temp.name) / 'dev_answers.jsonl'
        wrong.write_bytes(self.answers['dev'].read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'answer file differs'):
            analyze(self.repo, self.root, dict(self.answers, dev=wrong), Path(self.temp.name) / 'a3', allow_partial=True)


class NotebookTests(unittest.TestCase):
    def test_prompt_notebooks_compile_without_outputs(self):
        root = Path(__file__).resolve().parents[1]
        files = sorted((root / 'notebooks').glob('1[34]_Prompt_*.ipynb'))
        self.assertEqual(len(files), 2)
        for file in files:
            nb = json.loads(file.read_text(encoding='utf-8'))
            self.assertEqual(nb['nbformat'], 4)
            for cell in nb['cells']:
                if cell['cell_type'] == 'code':
                    source = ''.join(cell['source'])
                    compile(source.replace('!', '#!'), str(file), 'exec')
                    self.assertEqual(cell['outputs'], [])
                    self.assertNotIn('eval_questions', source)
                    self.assertNotIn('eval_answers', source)


if __name__ == '__main__':
    unittest.main()
