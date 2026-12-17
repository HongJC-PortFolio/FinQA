"""Generalization follow-up (P1, A0_B0, A1_B9 x 200): synthetic data and a scripted engine, CPU only."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from agents.prompt_variants import prompt_definition
from agents.verification_variants import verification_definition
from experiments import generalization_experiment as ge
from experiments import prompt_experiment as pe
from experiments.runner_storage import read_store
from test_baselines import question
from test_experiment_runner import Runtime
from test_prompt_experiment import ScriptedEngine, provenance

TAGS = ('ok', 'repair', 'calcfail', 'flip', 'badjson')
GOLD = {'ok': 100, 'repair': 100, 'calcfail': 20, 'flip': 100, 'badjson': 100}


class PinnedEngine(ScriptedEngine):
    def metadata(self):
        return dict(super().metadata(), requested_revision=ge.MODEL_REVISION, model_revision=ge.MODEL_REVISION,
                    tokenizer_revision=ge.MODEL_REVISION)


def make_repo(repo):
    """Synthetic generalization_v1 folder: 200 questions, 4 blocks of 25 single + 25 multi, answers."""
    data = Path(repo) / ge.DATA_DIR
    data.mkdir(parents=True)
    qids = [f'G{i:03d}' for i in range(1, 201)]
    tags = {q: TAGS[i % len(TAGS)] for i, q in enumerate(qids)}
    types = {q: ('single' if i % 2 == 0 else 'multi') for i, q in enumerate(qids)}
    questions = '\n'.join(question().model_copy(update={'qid': q, 'question': f'What was revenue? #{tags[q]}'})
                          .model_dump_json() for q in qids).encode()
    answers = '\n'.join(json.dumps(dict(qid=q, type=types[q], answer_type='number', exe_ans=GOLD[tags[q]],
                        answer_text=str(GOLD[tags[q]]), is_percent=False)) for q in qids).encode()
    blocks = {k: qids[(k - 1) * 50:k * 50] for k in range(1, 5)}
    block_file = json.dumps(dict(dataset=ge.DATASET, version='1.0.0',
        blocks=[dict(block=k, qids=v, composition={'multi': 25, 'single': 25}) for k, v in blocks.items()],
        cumulative={str(50 * k): [q for b in range(1, k + 1) for q in blocks[b]] for k in range(1, 5)})).encode()
    audit = b'{}'
    (data / 'questions.jsonl').write_bytes(questions)
    (data / 'answers.jsonl').write_bytes(answers)
    (data / 'cumulative_blocks.json').write_bytes(block_file)
    (data / 'selection_audit.json').write_bytes(audit)
    sha = lambda b: hashlib.sha256(b).hexdigest()
    (data / 'manifest.json').write_text(json.dumps(dict(dataset=ge.DATASET, version='1.0.0',
        output_sha256={'questions.jsonl': sha(questions), 'answers.jsonl': sha(answers),
                       'cumulative_blocks.json': sha(block_file), 'selection_audit.json': sha(audit)},
        id_map=dict.fromkeys(qids, 'synthetic'), blocks={str(k): v for k, v in blocks.items()})), encoding='utf-8')
    return data / 'answers.jsonl', tags, types


class Interrupt(Runtime):
    """Raises KeyboardInterrupt at the n-th preparation (a lost/stopped runtime)."""
    def __init__(self, at):
        super().__init__()
        self.at = at

    def prepare(self, config):
        super().prepare(config)
        if self.preparations == self.at:
            raise KeyboardInterrupt


class GeneralizationTestBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Path(self.temp.name) / 'repo'
        self.root = Path(self.temp.name) / 'drive' / 'finQA_generalization_v1'
        self.answers, self.tags, self.types = make_repo(self.repo)
        self.lines = []

    def tearDown(self):
        self.temp.cleanup()

    def run_ge(self, *, engine=None, shard='shard-one', runtime=None, **kwargs):
        engine = engine or pe.SharedEngine(lambda **kw: PinnedEngine())
        kwargs.setdefault('require_t4', False)
        result = ge.run(self.repo, self.root, engine_factory=engine, runtime=runtime or Runtime(),
                        provenance_factory=kwargs.pop('provenance_factory', provenance), shard=shard,
                        report=self.lines.append, **kwargs)
        return result, engine


class ScheduleTests(GeneralizationTestBase):
    def test_catalog_and_options_separated(self):
        self.assertEqual(ge.LABELS, {'P1': ('P1', None, None), 'A0_B0': ('M', 'A0', None),
                                     'A1_B9': ('M', 'A1', 'B9')})
        configs = {l: ge.config_for(self.repo, self.root / l, l, revision=ge.MODEL_REVISION, resume=False)
                   for l in ge.LABELS}
        self.assertNotIn('prompt_variant', configs['P1'].common())
        self.assertNotIn('verification_variant', configs['A0_B0'].common())
        self.assertEqual(configs['A0_B0'].common()['prompt_variant'], 'A0')
        self.assertEqual((configs['A1_B9'].common()['prompt_variant'], configs['A1_B9'].common()['verification_variant']),
                         ('A1', 'B9'))
        for config in configs.values():
            settings = config.common()
            for name, value in ge.FIXED_SETTINGS.items():
                if name != 'local_files_only':
                    self.assertEqual(settings[name], value)
        defs = ge.definitions()
        self.assertIsNone(defs['P1']['prompt_sha256'])
        self.assertIsNone(defs['A0_B0']['verification_sha256'])
        self.assertNotEqual(defs['A0_B0']['prompt_sha256'], defs['A1_B9']['prompt_sha256'])

    def test_dataset_checks_hashes_and_blocks_without_answers(self):
        opened, active = [], [True]

        def hook(event, args):
            if active[0] and event == 'open' and args and isinstance(args[0], (str, bytes, Path)):
                opened.append(str(args[0]))
        sys.addaudithook(hook)
        try:
            _, dataset = ge.load_dataset(self.repo)
        finally:
            active[0] = False
        self.assertEqual(dataset['count'], 200)
        self.assertEqual([len(v) for v in dataset['blocks'].values()], [50] * 4)
        self.assertEqual(len(dataset['answer_sha256']), 64)
        self.assertEqual([p for p in opened if p.endswith('answers.jsonl')], [])
        data = self.repo / ge.DATA_DIR
        original = (data / 'questions.jsonl').read_bytes()
        (data / 'questions.jsonl').write_bytes(original.replace(b'#ok', b'#OK', 1))
        with self.assertRaisesRegex(ValueError, 'question file differs'):
            ge.load_dataset(self.repo)
        (data / 'questions.jsonl').write_bytes(original)
        (data / 'cumulative_blocks.json').write_bytes((data / 'cumulative_blocks.json').read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'block file differs'):
            ge.load_dataset(self.repo)

    def test_schedule_600_blocks_balanced_and_interleaved(self):
        _, dataset = ge.load_dataset(self.repo)
        order = ge.schedule(dataset)
        self.assertEqual(order, ge.schedule(dataset))          # fixed seed
        self.assertEqual(len(order), 600)
        self.assertEqual(len({(i['qid'], i['label']) for i in order}), 600)
        self.assertEqual([i['block'] for i in order], sorted(i['block'] for i in order))
        for label in ge.LABELS:
            self.assertEqual({i['qid'] for i in order if i['label'] == label}, set(dataset['qids']))
        for block, qids in dataset['blocks'].items():
            part = [i for i in order if i['block'] == int(block)]
            self.assertEqual(len(part), 150)
            self.assertEqual({i['qid'] for i in part}, set(qids))
            for label in ge.LABELS:
                positions = [n for n, i in enumerate(part) if i['label'] == label]
                self.assertEqual(len(positions), 50)
                # No condition runs all of its block questions first or last.
                self.assertLess(min(positions), 15)
                self.assertGreater(max(positions), 135)
            for size in (50, 100):  # every label present early in each block
                self.assertEqual({i['label'] for i in part[:size // 2]}, set(ge.LABELS))


class RunTests(GeneralizationTestBase):
    def test_full_600_runs_one_engine_one_warmup_no_answer_file(self):
        opened, active = [], [True]

        def hook(event, args):
            if active[0] and event == 'open' and args and isinstance(args[0], (str, bytes, Path)):
                opened.append(str(args[0]))
        sys.addaudithook(hook)
        try:
            result, engine = self.run_ge()
        finally:
            active[0] = False
        self.assertEqual([p for p in opened if p.endswith('answers.jsonl')], [])
        self.assertEqual((result['executed'], result['selected'], engine.loads), (600, 600, 1))
        warmups = [c for c in engine.engine.calls if c[0][0]['content'] == ge.FIXED_SETTINGS['warmup_prompt']]
        self.assertEqual(len(warmups), 1)
        rows = {r['label']: r for r in ge.status(self.repo, self.root)}
        for label in ge.LABELS:
            self.assertEqual((rows[label]['completed'], rows[label]['missing'], rows[label]['unexpected']),
                             (200, 0, 0))
            self.assertEqual([rows[label][f'block{b}'] for b in range(1, 5)], [50] * 4)
            manifest, sessions, records = read_store(self.root / label / 'shard-one')
            self.assertEqual(list(sessions), [result['session_id']])
            ge.check_store(manifest, label, dataset=ge.load_dataset(self.repo)[1])
            condition, a, b = ge.LABELS[label]
            self.assertEqual(manifest['common'].get('prompt'), prompt_definition(a) if a else None)
            self.assertEqual(manifest['common'].get('verification'), verification_definition(b) if b else None)
            self.assertEqual(manifest['common']['settings']['revision'], ge.MODEL_REVISION)
            self.assertTrue(all(r['label'] == label for r in records.values()))
        statuses = {r['run']['result']['status'] for l in ge.LABELS
                    for r in ge.completed(self.root, l).values()}
        self.assertIn('failed', statuses)
        # Completion order is interleaved: the first 30 saved runs include every label.
        order = sorted(((r['completed_at'], r['label']) for l in ge.LABELS for r in ge.completed(self.root, l).values()))
        self.assertEqual({label for _, label in order[:30]}, set(ge.LABELS))
        again, _ = self.run_ge(resume=True, shard='shard-two')
        self.assertEqual((again['executed'], again['skipped']), (0, 600))
        self.assertFalse((self.root / 'P1' / 'shard-two').exists())
        self.assertTrue(any('session finished' in line for line in self.lines))

    def test_interrupt_resume_keeps_saved_and_failed_runs(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_ge(runtime=Interrupt(at=41), shard='shard-one')
        self.assertTrue(any('stopped' in line and 'KeyboardInterrupt' in line for line in self.lines))
        self.assertEqual(ge.lock_report(self.root), [])           # locks released on interrupt
        saved = {p: p.read_bytes() for p in self.root.rglob('runs/*.json')}
        self.assertEqual(len(saved), 40)
        with self.assertRaises(FileExistsError):
            self.run_ge(shard='shard-two')                       # resume must be explicit
        result, engine = self.run_ge(resume=True, shard='shard-two')
        self.assertEqual((result['executed'], result['skipped']), (560, 40))
        self.assertEqual({p: p.read_bytes() for p in saved}, saved)  # nothing overwritten
        rows = ge.status(self.repo, self.root)
        self.assertEqual(sum(r['completed'] for r in rows), 600)
        self.assertTrue(all(r['shards'] == 2 and r['error'] is None for r in rows))
        _, dataset = ge.load_dataset(self.repo)
        expected = [(i['qid'], i['label']) for i in ge.schedule(dataset)][40:]
        session = next(iter(read_store(self.root / 'P1' / 'shard-two')[1].values()))
        self.assertEqual([tuple(x[1:]) for x in session['interleaved_order']], expected)

    def test_same_process_rerun_resumes_same_shard(self):
        result, engine = self.run_ge(limit=7)
        self.assertEqual(result['executed'], 7)
        result, engine2 = self.run_ge(limit=5, engine=engine, resume=True)
        self.assertEqual(result['executed'], 5)
        self.assertEqual(engine.loads, 1)
        sessions = read_store(self.root / 'A1_B9' / 'shard-one')[1] if (self.root / 'A1_B9' / 'shard-one').exists() else {}
        self.assertLessEqual(len(sessions), 2)
        self.assertEqual(sum(r['completed'] for r in ge.status(self.repo, self.root)), 12)

    def test_smoke_limit_runs_schedule_prefix(self):
        result, _ = self.run_ge(limit=6)
        _, dataset = ge.load_dataset(self.repo)
        first = {(i['qid'], i['label']) for i in ge.schedule(dataset)[:6]}
        stored = {(r['qid'], r['label']) for l in ge.LABELS for r in ge.completed(self.root, l).values()}
        self.assertEqual(stored, first)

    def test_mismatches_and_corruption_detected(self):
        self.run_ge(limit=9)
        other = lambda: dict(provenance(), commit='d' * 40)
        with self.assertRaisesRegex(ValueError, 'different code'):
            self.run_ge(resume=True, shard='shard-two', provenance_factory=other)
        changed = dict(verification_definition('B9'), repair_prompt_sha256='x')
        with patch.object(ge, 'verification_definition', lambda v: changed):
            with self.assertRaisesRegex(ValueError, 'stored verification differs'):
                self.run_ge(resume=True, shard='shard-two')
        with self.assertRaisesRegex(ValueError, 'pinned revision'):
            self.run_ge(resume=True, shard='shard-two', revision='other')
        with self.assertRaisesRegex(ValueError, 'T4'):
            self.run_ge(resume=True, shard='shard-three', require_t4=True)
        self.assertFalse((self.root / 'P1' / 'shard-three').exists())
        run_file = next(self.root.rglob('runs/*.json'))
        run_file.write_bytes(run_file.read_bytes().replace(b'"qid"', b'"qId"', 1))
        with self.assertRaisesRegex(ValueError, 'Corrupt record'):
            self.run_ge(resume=True, shard='shard-two')
        self.assertTrue(any(r['error'] for r in ge.status(self.repo, self.root)))

    def test_stale_lock_and_temp_reported(self):
        self.run_ge(limit=3)
        label = next(l for l in ge.LABELS if (self.root / l / 'shard-one').exists())
        (self.root / label / 'shard-one' / '.writer.lock').write_text('1')
        (self.root / label / 'shard-one' / 'runs' / 'x.json.tmp').write_text('')
        kinds = sorted(r['kind'] for r in ge.lock_report(self.root))
        self.assertEqual(kinds, ['incomplete_write', 'lock'])
        with self.assertRaises(ValueError):
            self.run_ge(resume=True, shard='shard-two')
        with self.assertRaises(RuntimeError):
            ge.archive_leftovers(self.root, confirm_old_process_stopped=False)
        before = {p: p.read_bytes() for p in self.root.rglob('runs/*.json')}
        self.assertEqual(len(ge.archive_leftovers(self.root, confirm_old_process_stopped=True)), 2)
        self.assertEqual(ge.lock_report(self.root), [])
        result, _ = self.run_ge(resume=True, shard='shard-two', limit=4)
        self.assertEqual(result['executed'], 4)
        self.assertEqual({p: p.read_bytes() for p in before}, before)


class AnalysisTests(GeneralizationTestBase):
    @classmethod
    def setUpClass(cls):
        # One full synthetic 600-run store shared by the analysis tests (two shards: interrupted + resumed).
        cls.shared = tempfile.TemporaryDirectory()
        base = cls()
        base.temp = cls.shared
        base.repo = Path(cls.shared.name) / 'repo'
        base.root = Path(cls.shared.name) / 'drive' / 'finQA_generalization_v1'
        base.answers, base.tags, base.types = make_repo(base.repo)
        base.lines = []
        try:
            base.run_ge(runtime=Interrupt(at=101), shard='shard-one')
        except KeyboardInterrupt:
            pass
        base.run_ge(resume=True, shard='shard-two')
        cls.base = base

    @classmethod
    def tearDownClass(cls):
        cls.shared.cleanup()

    def setUp(self):
        super().setUp()
        self.repo, self.root, self.answers = self.base.repo, self.base.root, self.base.answers
        self.tags, self.types = self.base.tags, self.base.types
        self.out = Path(self.temp.name) / 'analysis'

    def analyze(self, **kwargs):
        from experiments import generalization_analysis as ga
        kwargs.setdefault('bootstrap_draws', 300)
        kwargs.setdefault('subset_draws', 50)
        return ga.analyze(self.repo, self.root, self.answers, self.out, **kwargs)

    def expected_final(self, label, qids):
        # ScriptedEngine: P1 always answers 100; M flows per tag (see test_prompt_experiment).
        return sum(GOLD[self.tags[q]] == 100 for q in qids) if label == 'P1' else None

    def test_tables_scorer_adapter_and_cumulative_steps(self):
        from experiments import generalization_analysis as ga
        tables = self.analyze()
        for name in ('integrity', 'condition_summary', 'comparisons', 'strategy_b', 'log_coverage', 'repair_log',
                     'per_question', 'subset_summary', 'subset_draws'):
            self.assertTrue((self.out / f'{name}.csv').exists(), name)
        self.assertTrue((self.out / 'analysis.json').exists())
        integrity = {r['label']: r for r in tables['integrity']}
        self.assertTrue(all(r['completed'] == 200 and r['shards'] == 2 and r['sessions'] == 2
                            for r in integrity.values()))
        summary = {(r['label'], r['step']): r for r in tables['condition_summary']}
        self.assertEqual(len(summary), 12)
        qids = [f'G{i:03d}' for i in range(1, 201)]
        for step in ga.STEPS:
            row = summary[('P1', step)]
            self.assertEqual(row['n'], step)
            self.assertEqual(row['correct'], self.expected_final('P1', qids[:step]))
            self.assertEqual((row['single_n'], row['multi_n']), (step // 2, step // 2))
            self.assertLessEqual(row['accuracy_ci_low'], row['accuracy'])
        # Official scorer outcome per question equals judge() on the stored result.
        golds = {json.loads(l)['qid']: json.loads(l) for l in self.answers.read_text().splitlines()}
        runs = {(r['qid'], r['label']): r for r in tables['per_question']}
        from scoring.score import judge
        for (qid, label), row in runs.items():
            self.assertEqual(row['final_outcome'], judge(golds[qid], row['final_status'], row['final_answer']))
        # Cumulative step k is exactly the union of blocks 1..k of the same runs.
        for label in ge.LABELS:
            for step in ga.STEPS:
                block_rows = [r for r in tables['per_question'] if r['label'] == label and r['block'] <= step // 50]
                self.assertEqual(sum(r['final_correct'] for r in block_rows), summary[(label, step)]['correct'])

    def test_comparisons_statistics_and_strategy_b(self):
        from experiments import generalization_analysis as ga
        tables = self.analyze()
        comparisons = {(r['a'], r['b'], r['step']): r for r in tables['comparisons']}
        self.assertEqual(len(comparisons), 12)
        primary = [r for r in tables['comparisons'] if r['primary']]
        self.assertEqual([(r['a'], r['b'], r['step']) for r in primary], [('A1_B9', 'A0_B0', 200)])
        per = {(r['qid'], r['label']): r for r in tables['per_question']}
        for (a, b, step), row in comparisons.items():
            qids = [f'G{i:03d}' for i in range(1, step + 1)]
            wc = sum(per[(q, a)]['final_correct'] and not per[(q, b)]['final_correct'] for q in qids)
            cw = sum(per[(q, b)]['final_correct'] and not per[(q, a)]['final_correct'] for q in qids)
            self.assertEqual((row['w_to_c'], row['c_to_w']), (wc, cw))
            self.assertEqual(row['w_to_c'] + row['c_to_w'] + row['both_correct'] + row['both_wrong'], step)
            self.assertAlmostEqual(row['mcnemar_p'], ga.mcnemar_exact(wc, cw))
            if row['diff_ci_low_pp'] is not None:
                self.assertLessEqual(row['diff_ci_low_pp'], row['diff_pp'] + 1e-9)
                self.assertGreaterEqual(row['diff_ci_high_pp'], row['diff_pp'] - 1e-9)
        strategy = {(r['label'], r['step']): r for r in tables['strategy_b']}
        self.assertEqual(set(strategy), {(l, s) for l in ('A0_B0', 'A1_B9') for s in ga.STEPS})
        for (label, step), row in strategy.items():
            self.assertEqual(row['C->C'] + row['C->W'] + row['W->C'] + row['W->W'], step)
            self.assertEqual(row['initial_correct'], row['C->C'] + row['C->W'])
            self.assertEqual(row['final_correct'], row['C->C'] + row['W->C'])
            mine = [per[(f'G{i:03d}', label)] for i in range(1, step + 1)]
            self.assertEqual(row['repairs'], sum(r['repaired'] for r in mine))
            flagged = [r for r in mine if r['initial_validation'] == 'failed']
            self.assertEqual(row['flagged'], len(flagged))
            if flagged:
                self.assertAlmostEqual(row['flag_precision'], sum(not r['initial_correct'] for r in flagged) / len(flagged))
            self.assertEqual(row['detection_denominator'] + row['false_alarm_denominator'], row['validated'])
            accepted = [r for r in mine if r['final_status'] == 'answered']
            self.assertEqual((row['accepted'], row['accepted_wrong']),
                             (len(accepted), sum(not r['final_correct'] for r in accepted)))
        repaired = sum(r['repaired'] for r in tables['per_question'] if r['label'] == 'A0_B0')
        self.assertGreater(repaired, 0)                      # the tags exercise repair
        coverage = {r['label']: r for r in tables['log_coverage']}
        for row in coverage.values():
            self.assertEqual(row['runs'], 200)
            self.assertEqual(row['repair_cause_logged'], row['repaired'])
            self.assertEqual(row['repair_unrecoverable'], 0)
        self.assertEqual(len(tables['repair_log']), sum(r['repaired'] for r in coverage.values()))

    def test_statistics_helpers(self):
        from experiments import generalization_analysis as ga
        self.assertEqual(ga.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(ga.mcnemar_exact(0, 5), 2 / 32)
        self.assertAlmostEqual(ga.mcnemar_exact(3, 3), 1.0)
        self.assertAlmostEqual(ga.mcnemar_exact(1, 9), 2 * 11 / 1024)
        low, high = ga.wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)
        self.assertEqual(ga.quantile([1, 2, 3, 4, 5], 0.95), 4.8)
        a, b, strata = [1] * 10 + [0] * 10, [0] * 20, ['single'] * 10 + ['multi'] * 10
        ci = ga.stratified_bootstrap(a, b, strata, draws=200, seed=42, tag=('x',))
        self.assertEqual(ci, ga.stratified_bootstrap(a, b, strata, draws=200, seed=42, tag=('x',)))
        self.assertEqual(ci, (0.5, 0.5))   # single stratum all 1, multi all 0: every draw keeps 10/20

    def test_subsets_stratified_shared_and_reproducible(self):
        tables = self.analyze()
        draws = tables['subset_draws']
        self.assertEqual(len(draws), 150)
        self.assertEqual({r['size'] for r in draws}, {50, 100, 150})
        out2 = Path(self.temp.name) / 'analysis2'
        from experiments import generalization_analysis as ga
        tables2 = ga.analyze(self.repo, self.root, self.answers, out2, bootstrap_draws=300, subset_draws=50)
        self.assertEqual(tables2['subset_draws'], draws)
        _, dataset = ge.load_dataset(self.repo)
        golds = {json.loads(l)['qid']: json.loads(l) for l in self.answers.read_text().splitlines()}
        rng_check = ga.seeded(42, 'subset', 50)
        singles = sorted(q for q, g in golds.items() if g['type'] == 'single')
        multis = sorted(q for q, g in golds.items() if g['type'] == 'multi')
        first = rng_check.sample(singles, 25) + rng_check.sample(multis, 25)
        self.assertEqual(len(set(first)), 50)
        self.assertEqual(draws[0]['subset_sha256'], ga.digest(sorted(first))[:16])
        self.assertTrue(all('diff_pp_A1_B9_vs_A0_B0' in r for r in draws))
        self.assertEqual(len(tables['subset_summary']), 3 * 6)

    def test_rejects_wrong_answers_missing_runs_and_existing_output(self):
        from experiments import generalization_analysis as ga
        bad = Path(self.temp.name) / 'answers.jsonl'
        bad.write_bytes(self.answers.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'answer file differs'):
            ga.analyze(self.repo, self.root, bad, Path(self.temp.name) / 'bad', bootstrap_draws=10, subset_draws=2)
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            ga.analyze(self.repo, self.root, self.answers, self.out)
        partial_root = Path(self.temp.name) / 'partial'
        for label in ge.LABELS:
            shutil.copytree(self.root / label / 'shard-one', partial_root / label / 'shard-one')
        with self.assertRaisesRegex(ValueError, 'missing executions'):
            ga.analyze(self.repo, partial_root, self.answers, Path(self.temp.name) / 'p1')
        tables = ga.analyze(self.repo, partial_root, self.answers, Path(self.temp.name) / 'p2', allow_partial=True,
                            bootstrap_draws=10, subset_draws=2)
        self.assertEqual(sum(r['completed'] for r in tables['integrity']), 100)
        self.assertEqual(tables['subset_draws'], [])


class ProgressTests(unittest.TestCase):
    def make(self, done_before=None):
        qids = [f'G{i:03d}' for i in range(1, 201)]
        dataset = dict(blocks={str(k): qids[(k - 1) * 50:k * 50] for k in range(1, 5)})
        full = ge.schedule(dataset)
        self.now = [0.0]
        lines = []
        done = done_before or {l: set() for l in ge.LABELS}
        progress = ge.Progress(full, done, clock=lambda: self.now[0], report=lines.append)
        return progress, full, lines

    def test_reports_after_ten_minutes_and_periodically_without_scores(self):
        progress, full, lines = self.make()
        progress.begin()
        self.assertIn('prior', lines[0])
        for n, item in enumerate(full[:100]):
            progress.enter_block(item['block'])
            self.now[0] += 15.0
            progress.record(item, 15.0)
        # 100 runs x 15 s = 25 min: start + reports at 10 and 20 min.
        self.assertEqual(len(lines), 3)
        snap = progress.snapshot()
        self.assertEqual((snap['done'], snap['remaining'], snap['total']), (100, 500, 600))
        self.assertAlmostEqual(snap['elapsed_minutes'], 25.0)
        self.assertAlmostEqual(snap['eta_minutes'], 500 * 15 / 60)
        self.assertIn('observed', snap['eta_basis'])
        for line in lines:
            for word in ('correct', 'accuracy', 'answered', 'insufficient'):
                self.assertNotIn(word, line.lower())

    def test_prior_fallback_and_wider_range_with_few_samples(self):
        progress, full, _ = self.make()
        progress.begin()
        eta, low, high, basis = progress.estimate()
        expected = sum(200 * ge.PRIOR_SECONDS[l] for l in ge.LABELS)
        self.assertAlmostEqual(eta, expected)
        self.assertEqual(basis.count('prior'), 3)
        self.assertTrue(progress.snapshot()['low_sample'])
        walls = {'P1': [20, 30], 'A0_B0': [10, 16], 'A1_B9': [11, 17]}
        for item in full[:60]:
            values = walls[item['label']]
            progress.record(item, values[len(progress.walls[item['label']]) % 2])
        _, low2, high2, basis2 = progress.estimate()
        self.assertNotIn('prior', basis2)
        self.assertLess(high2 - low2, high - low)

    def test_resume_counts_earlier_sessions(self):
        qids = [f'G{i:03d}' for i in range(1, 51)]
        before = {'P1': {(q, 'P1', 1) for q in qids}, 'A0_B0': set(), 'A1_B9': set()}
        progress, _, lines = self.make(before)
        progress.begin()
        snap = progress.snapshot()
        self.assertEqual((snap['done'], snap['done_before_session'], snap['done_by_label']['P1']), (50, 50, 50))
        self.assertIn('earlier sessions 50', lines[0])

    def test_projection_over_budget_is_reported_not_acted_on(self):
        progress, full, lines = self.make()
        progress.begin()
        for item in full[:30]:
            self.now[0] += 60.0
            progress.record(item, 60.0)
        self.assertTrue(any('over budget; run continues unchanged' in line for line in lines))
        self.assertEqual(progress.snapshot()['total'], 600)


if __name__ == '__main__':
    unittest.main()
