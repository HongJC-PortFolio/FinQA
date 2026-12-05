"""Synthetic offline Runner tests; real five Agent entry points, no torch/model load."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agents.llm_engine import GENERATION_SETTINGS
from agents.model_loader import MODEL_ID
from agents.gpu_memory import GpuMemoryMonitor
from experiments.agent_runner import run_experiment, read_questions
from experiments.runner_config import RunnerConfig, targets
from experiments.runner_storage import read_store, inventory, merge, export, save, load
from test_baselines import question, FakeEngine, Clock, NoCuda, final


class Engine(FakeEngine):
    def metadata(self):
        return dict(model_id=MODEL_ID, requested_revision='test-revision', model_revision='a'*40,
                    tokenizer_revision='a'*40, generation=GENERATION_SETTINGS, versions={'fake': '1'})


class Runtime:
    def __init__(self): self.preparations = 0; self.seeds = []
    def environment(self):
        return dict(python='test', packages={'fake': '1'}, cuda=None, cuda_available=False,
                    gpu_inventory=None)
    def seed(self, value): self.seeds.append(value)
    def prepare(self, config): self.preparations += 1
    def monitor(self, config): return GpuMemoryMonitor(cuda=NoCuda())


class RunnerTests(unittest.TestCase):
    def test_main_universe_1380_with_manifest_and_no_answer_file(self):
        import hashlib
        questions=self.root/'eval_questions.jsonl'
        qids=[f'S{i}' for i in range(92)]
        questions.write_text('\n'.join(question().model_copy(update={'qid':q}).model_dump_json() for q in qids),encoding='utf-8')
        manifest=self.root/'manifest.json'
        manifest.write_text(json.dumps(dict(output_sha256={'eval_questions.jsonl':hashlib.sha256(questions.read_bytes()).hexdigest(),
            'eval_answers.jsonl':'unopened-answer-hash'},id_map={'eval':dict.fromkeys(qids,'synthetic')},
            exclusions={'counts_after':dict(eval=92,single=40,multi=40,unanswerable=12)})),encoding='utf-8')
        runtime=Runtime()
        base_env=runtime.environment()
        runtime.environment=lambda:base_env|dict(cuda_available=True,gpu_inventory='0, UUID-test, Tesla T4, driver-test, pci')
        config=self.config(questions=str(questions),dataset_manifest=str(manifest),main_experiment=True,
            policies_confirmed=True,conditions=['P0','P1','P1+A','P1+B','M'],repetitions=[1,2,3],
            question_ids=['S0'],selected_conditions=['P0'],selected_repetitions=[1])
        result,_,_=self.run_config(config,['100'],runtime=runtime)
        self.assertEqual((result['expected'],result['executed']),(1380,1))
        report=inventory(config.output)
        self.assertEqual((report['expected'],len(report['missing']),report['selected_missing']),(1380,1379,[]))
        self.assertFalse((self.root/'eval_answers.jsonl').exists())

    def test_manifest_hash_ids_and_scoring_adapter(self):
        import hashlib
        from experiments.runner_analysis import analyze
        answers=self.root/'answers.jsonl'
        answers.write_text('\n'.join(json.dumps(dict(qid=q,type='single',answer_type='number',exe_ans=100,
            answer_text='100',is_percent=False)) for q in ('q1','q2')),encoding='utf-8')
        manifest=self.root/'manifest.json'
        manifest.write_text(json.dumps(dict(output_sha256={'questions.jsonl':hashlib.sha256(self.questions.read_bytes()).hexdigest()},
            id_map={'questions.jsonl':{'q1':'source1','q2':'source2'}})),encoding='utf-8')
        self.run_config(self.config(dataset_manifest=str(manifest)))
        report=analyze(self.base['output'],answers,self.root/'analysis')
        self.assertEqual(report['table'][0]['accuracy'],1)
        self.assertEqual(report['table'][0]['completed'],2)
        self.assertEqual(len((self.root/'analysis'/'P0_repeat1.jsonl').read_text().splitlines()),2)
        with self.assertRaises(FileExistsError):analyze(self.base['output'],answers,self.root/'analysis')

    def test_manifest_mismatch_rejected_before_model_load(self):
        manifest=self.root/'manifest.json'
        manifest.write_text(json.dumps({'output_sha256':{'questions.jsonl':'wrong'}}))
        factory=Mock(side_effect=AssertionError('must not load'))
        with self.assertRaises(ValueError):self.run_config(self.config(dataset_manifest=str(manifest)),factory=factory)

    def test_warmup_corruption_and_merge_preservation(self):
        self.run_config()
        joined=self.root/'joined'
        merge([self.base['output']],joined)
        self.assertEqual(len(list(joined.glob('warmup-*.json'))),1)
        next(joined.glob('warmup-*.json')).write_text('{}')
        with self.assertRaises(ValueError):inventory(joined)

    def test_partial_analysis_requires_explicit_permission_and_preserves_false_refusal(self):
        from experiments.runner_analysis import analyze
        self.run_config(self.config(question_ids=['q1']),['INSUFFICIENT_INFORMATION'])
        answers=self.root/'answers.jsonl'
        answers.write_text('\n'.join(json.dumps(dict(qid=q,type='single',answer_type='number',exe_ans=100,
            answer_text='100',is_percent=False)) for q in ('q1','q2')),encoding='utf-8')
        with self.assertRaises(ValueError):analyze(self.base['output'],answers,self.root/'refused')
        report=analyze(self.base['output'],answers,self.root/'partial',allow_partial=True)
        self.assertEqual(report['table'][0]['false_refusal_rate'],.5)
        self.assertEqual(report['table'][0]['missing'],1)
        self.assertEqual(report['table'][0]['failed_rate'],0)

    def test_notebook_cells_compile_and_have_no_outputs(self):
        root=Path(__file__).resolve().parents[1]
        for file in (root/'notebooks').glob('0[67]_*.ipynb'):
            nb=json.loads(file.read_text(encoding='utf-8'))
            self.assertEqual(nb['nbformat'],4)
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    compile(''.join(cell['source']),str(file),'exec')
                    self.assertEqual(cell['outputs'],[])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.questions = self.root / 'questions.jsonl'
        self.questions.write_text('\n'.join(question().model_copy(update={'qid': q}).model_dump_json()
                                             for q in ('q1', 'q2')), encoding='utf-8')
        self.base = dict(questions=str(self.questions), output=str(self.root/'results'), revision='test-revision',
            order='sequential', seed=7, warmup_calls=0, cache_policy='none', synchronize=False,
            repetitions=[1], conditions=['P0'])
        self.code = lambda: dict(commit='test', source_sha256='source', branch='test', worktree_status='')

    def config(self, **kwargs): return RunnerConfig(**(self.base | kwargs))

    def run_config(self, config=None, outputs=('100', '100'), factory=None, runtime=None):
        engine = Engine(list(outputs), Clock())
        factory = factory or Mock(return_value=engine)
        result = run_experiment(config or self.config(), engine_factory=factory,
                                runtime=runtime or Runtime(), provenance_factory=self.code)
        return result, engine, factory

    def test_five_real_agents_share_one_engine_and_store_all_fields(self):
        responses = ['100', final(100), '{"kind":"direct","operand":{"kind":"document","value":100,"evidence_id":"table_20"},"unit":"$"}',
                     final(None, status='insufficient_evidence'), '{"kind":"insufficient_evidence"}']
        result, engine, factory = self.run_config(self.config(conditions=['P0','P1','P1+A','P1+B','M'], question_ids=['q1']), responses)
        self.assertEqual(result['executed'], 5)
        factory.assert_called_once_with(revision='test-revision', local_files_only=True)
        self.assertEqual(len(engine.inputs), 5)
        manifest, sessions, records = read_store(self.base['output'])
        self.assertEqual(len(sessions), 1)
        for record in records.values():
            self.assertIn('history', record['run'])
            self.assertIn('coverage', record['run'])
            self.assertIn('peak_vram', record['run']['metrics'])
            self.assertIn('callback_counts', record['run'])
        self.assertEqual(manifest['common']['dataset']['count'], 2)

    def test_question_condition_repetition_and_pair_selection(self):
        config = self.config(conditions=['P0', 'P1'], repetitions=[1,2,3], question_ids=['q2'],
            selected_conditions=['P1'], selected_repetitions=[2,3], pairs=[{'qid':'q2','condition':'P1'}])
        result, _, _ = self.run_config(config, [final(100), final(100)])
        self.assertEqual(result['executed'], 2)
        self.assertEqual(set(read_store(config.output)[2]), {('q2','P1',2), ('q2','P1',3)})
        with self.assertRaises(ValueError): targets(self.config(question_ids=['unknown']), ['q1','q2'])

    def test_seed_order_is_deterministic_without_global_random_mutation(self):
        import random
        state = random.getstate()
        config = self.config(order='random', repetitions=[1,2,3])
        self.assertEqual(targets(config,['q1','q2']), targets(config,['q1','q2']))
        self.assertEqual(state, random.getstate())

    def test_resume_skips_completed_failed_and_insufficient_without_loading(self):
        config = self.config()
        self.run_config(config, ['bad output', 'INSUFFICIENT_INFORMATION'])
        before = {p.name:p.read_bytes() for p in (Path(config.output)/'runs').glob('*.json')}
        factory = Mock(side_effect=AssertionError('must not load'))
        result, _, _ = self.run_config(config.model_copy(update={'resume':True}), factory=factory)
        self.assertEqual((result['executed'],result['skipped']), (0,2))
        self.assertEqual(before, {p.name:p.read_bytes() for p in (Path(config.output)/'runs').glob('*.json')})
        self.assertEqual({r['run']['result']['status'] for r in read_store(config.output)[2].values()},
                         {'failed','insufficient_evidence'})

    def test_interruption_preserves_immediate_result_then_resumes(self):
        from experiments import agent_runner
        original = agent_runner.AGENTS['P0']
        calls = 0
        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2: raise KeyboardInterrupt()
            return original(*args, **kwargs)
        with patch.dict(agent_runner.AGENTS, P0=interrupted), self.assertRaises(KeyboardInterrupt):
            self.run_config()
        self.assertEqual(inventory(self.base['output'])['actual'],1)
        result, engine, _ = self.run_config(self.config(resume=True), ['100'])
        self.assertEqual((result['executed'],result['skipped'],len(engine.inputs)), (1,1,1))

    def test_config_and_dataset_mismatch_before_model_loading(self):
        self.run_config()
        factory = Mock(side_effect=AssertionError('must not load'))
        with self.assertRaises(ValueError): self.run_config(self.config(resume=True, seed=8), factory=factory)
        self.questions.write_text(self.questions.read_text(encoding='utf-8')+'\n', encoding='utf-8')
        with self.assertRaises(ValueError): self.run_config(self.config(resume=True), factory=factory)

    def test_corruption_truncation_and_incomplete_write_are_detected(self):
        self.run_config()
        path = next((Path(self.base['output'])/'runs').glob('*.json'))
        original = path.read_bytes()
        path.write_text('{',encoding='utf-8')
        with self.assertRaises(ValueError): inventory(self.base['output'])
        path.write_bytes(original)
        path.with_suffix('.json.tmp').write_text('partial',encoding='utf-8')
        with self.assertRaises(ValueError): inventory(self.base['output'])

    def test_checksum_detects_valid_json_tampering(self):
        self.run_config()
        path = next((Path(self.base['output'])/'runs').glob('*.json'))
        raw = json.loads(path.read_text(encoding='utf-8'))
        raw['payload']['run']['result']['answer'] = 999
        path.write_text(json.dumps(raw), encoding='utf-8')
        with self.assertRaises(ValueError): inventory(self.base['output'])

    def test_merge_reports_missing_and_preserves_sessions(self):
        a, b = self.root/'a', self.root/'b'
        self.run_config(self.config(output=str(a), question_ids=['q1']), ['100'])
        self.run_config(self.config(output=str(b), question_ids=['q2']), ['100'])
        partial = inventory(a)
        self.assertEqual((partial['expected'],partial['actual'],len(partial['missing'])), (2,1,1))
        result = merge([a,b],self.root/'merged')
        self.assertEqual((result['actual'],result['missing'],len(result['sessions'])), (2,[],2))

    def test_merge_rejects_duplicates_and_incompatible_settings(self):
        a, b = self.root/'a', self.root/'b'
        self.run_config(self.config(output=str(a)), ['100','100'])
        with self.assertRaises(ValueError): merge([a,a],self.root/'duplicate')
        self.run_config(self.config(output=str(b), seed=8), ['100','100'])
        with self.assertRaises(ValueError): merge([a,b],self.root/'mismatch')

    def test_exports_are_complete_and_never_overwritten(self):
        self.run_config()
        export(self.base['output'],self.root/'export')
        self.assertEqual(len((self.root/'export'/'results.jsonl').read_text(encoding='utf-8').splitlines()),2)
        self.assertEqual(len((self.root/'export'/'metrics.csv').read_text(encoding='utf-8').splitlines()),3)
        with self.assertRaises(FileExistsError): export(self.base['output'],self.root/'export')

    def test_answer_file_is_rejected_before_read_and_unknown_fields_rejected(self):
        with patch.object(Path,'read_bytes',side_effect=AssertionError('must not read')):
            with self.assertRaises(ValueError): read_questions(self.root/'dev_answers.jsonl')
        with self.assertRaises(ValueError): RunnerConfig(**(self.base | {'answers':'not permitted'}))
        self.questions.write_text('{"qid":"x","answer":1}',encoding='utf-8')
        with self.assertRaises(ValueError): read_questions(self.questions)

    def test_warmup_and_preparation_are_outside_agent_metrics(self):
        runtime = Runtime()
        result, engine, _ = self.run_config(self.config(warmup_calls=1), ['1','100','100'], runtime=runtime)
        self.assertEqual((runtime.preparations,len(engine.inputs)),(2,3))
        for record in read_store(self.base['output'])[2].values():
            self.assertEqual(record['run']['metrics']['llm_calls'],1)
        self.assertEqual(len(runtime.seeds),3)

    def test_main_study_count_and_policy_gates_before_loading(self):
        with self.assertRaises(ValueError): self.config(main_experiment=True)
        config=self.config(main_experiment=True,policies_confirmed=True,
            conditions=['P0','P1','P1+A','P1+B','M'],repetitions=[1,2,3])
        factory=Mock(side_effect=AssertionError('must not load'))
        with self.assertRaises(ValueError): self.run_config(config,factory=factory)

    def test_lock_and_existing_destination_prevent_duplicate_writer(self):
        self.run_config()
        with self.assertRaises(FileExistsError): self.run_config()
        lock=Path(self.base['output'])/'.writer.lock'
        lock.write_text('interrupted host',encoding='utf-8')
        with self.assertRaises(ValueError): inventory(self.base['output'])
        with self.assertRaises(FileExistsError): self.run_config(self.config(resume=True))

    def test_partial_resume_rejects_resolved_revision_change(self):
        self.run_config(self.config(question_ids=['q1']), ['100'])
        engine=Engine(['100'],Clock())
        engine.metadata=Mock(return_value=engine.metadata() | {'model_revision':'b'*40})
        with self.assertRaises(ValueError):
            self.run_config(self.config(resume=True),factory=Mock(return_value=engine))


if __name__ == '__main__': unittest.main()
