"""B8 follow-up: scale_conversion_missing check, B8 variant wiring, experiment A (C0 repair) and B (A1_B8).

Synthetic questions and fake engines only. CPU only; no FinQA dev/eval file is opened.
"""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agents.gpu_memory import GpuMemoryMonitor
from agents.schemas import QuestionInput
from agents.strategies import run_m
from agents.tools.check_inputs import check_inputs, original_evidence
from agents.tools import scale_check as S
from agents import verification_variants as vv
from experiments import prompt_experiment as pe
from experiments import repair_structure_experiment as rse
from experiments import scale_check_experiment as sce
from experiments import verification_experiment as ve
from experiments.repair_diagnostic import c0_repair as C
from experiments.repair_diagnostic import data as D
from experiments.repair_diagnostic import feedback as F
from experiments.runner_config import RunnerConfig
from experiments.runner_storage import read_store
from test_baselines import Clock, NoCuda, plan, step
from test_experiment_runner import Runtime
from test_strategies import planned
import test_prompt_experiment as tpe
import test_repair_diagnostic_runner as trd
from test_repair_structure_experiment import ARITY_GRAMMAR, MeasuringEngine

TEXT = 'Revenue was $ 50,000 thousand in 2023 and $ 60,000 thousand in 2024 ; costs were $ 1,200 million .'
MILLIONS = 'Revenue was $ 1,500 million in 2023 and $ 1,800 million in 2024 .'


def doc(value, eid='text_0'):
    return dict(kind='document', value=value, evidence_id=eid)


def const(value):
    return dict(kind='constant', value=value)


def res(sid):
    return dict(kind='result', step_id=sid)


def text_question(question, sentence=TEXT):
    return QuestionInput(qid='s', question=question, table=[], text=[{'id': 'text_0', 'part': 'pre', 'sent': sentence}])


def caption_question(question, caption='( in thousands )', note=None):
    text = [{'id': 'text_0', 'part': 'pre', 'sent': note}] if note else []
    return QuestionInput(qid='s', question=question, text=text,
                         table=[{'id': 'table_0', 'cells': [caption, '2023', '2024']},
                                {'id': 'table_1', 'cells': ['revenue', '$ 50,000', '$ 60,000']},
                                {'id': 'table_2', 'cells': ['shares', '1,000', '1,100']}])


def answered(value, unit='$'):
    return dict(status='answered', answer=value, unit=unit, evidence_ids=['text_0'])


def report(question, steps, answer=1, *, enabled=True, unit='$', result=None):
    provided = {e.evidence_id for e in original_evidence(question)}
    return check_inputs(question, plan(*steps), provided, result if result is not None else answered(answer, unit),
                        scale_conversion_check=enabled)


def scale_issues(*args, **kwargs):
    return [i for i in report(*args, **kwargs).issues if i.code == S.CODE]


CHANGE = [step('s1', 'subtract', doc(60000), doc(50000))]


class RequiredScaleTests(unittest.TestCase):
    def test_explicit_phrases(self):
        for question, exponent in (('What was the change in revenue in millions?', 2),
                                   ('Total revenue, expressed in billions?', 3),
                                   ('What is the sum in thousands of dollars?', 1),
                                   ('What is the change (in $ millions)?', 2),
                                   ('Convert the total into millions.', 2)):
            self.assertEqual(S.required_scale(question), exponent, question)

    def test_absent_ambiguous_or_composite(self):
        for question in ('What was the change in revenue?', 'What is the ratio of revenue to cost?',
                         'Revenue in millions and cost in billions?',
                         'Shares were reported in thousands; what is the change in millions?',
                         'What was the change in millions of shares?', 'How many millions were spent?'):
            self.assertIsNone(S.required_scale(question), question)


class DetectionTests(unittest.TestCase):
    def test_thousand_to_million_missing(self):
        q = text_question('What was the change in revenue in millions?')
        [issue] = scale_issues(q, CHANGE, 10000)
        self.assertEqual((issue.status, issue.step_id, issue.evidence_id), ('error', 's1', 'text_0'))
        self.assertEqual(issue.details, dict(source_scale='thousand', required_scale='million',
                                             evidence_ids=['text_0'], path_steps=['s1']))
        for text in ('millions', 'thousands', 'no scale conversion'):
            self.assertIn(text, issue.message)
        self.assertNotIn('10', issue.message)                  # No corrected value is suggested.

    def test_million_to_billion_missing(self):
        q = text_question('What was the change in revenue in billions?', MILLIONS)
        [issue] = scale_issues(q, [step('s1', 'subtract', doc(1800), doc(1500))], 300)
        self.assertEqual((issue.details['source_scale'], issue.details['required_scale']), ('million', 'billion'))

    def test_same_scale_and_conversions_pass(self):
        q = text_question('What was the change in revenue in millions?')
        self.assertEqual(scale_issues(text_question('What was the change in revenue in thousands?'), CHANGE, 10000), [])
        for last in (step('s2', 'divide', res('s1'), const(1000)), step('s2', 'multiply', res('s1'), const(0.001))):
            self.assertEqual(scale_issues(q, CHANGE + [last], 10), [], last['operator'])
        billions = text_question('What was the change in revenue in thousands?', MILLIONS)
        reverse = [step('s1', 'subtract', doc(1800), doc(1500)), step('s2', 'multiply', res('s1'), const(1000))]
        self.assertEqual(scale_issues(billions, reverse, 300000), [])
        self.assertEqual(len(scale_issues(billions, reverse[:1], 300)), 1)   # Reverse direction missing.

    def test_add_then_missing_and_intermediate_results(self):
        q = text_question('What was the total revenue in millions?')
        steps = [step('s1', 'add', doc(50000), doc(60000)), step('s2', 'subtract', res('s1'), doc(50000))]
        [issue] = scale_issues(q, steps, 60000)
        self.assertEqual(issue.details['path_steps'], ['s1', 's2'])
        self.assertEqual(issue.step_id, 's2')
        converted = steps + [step('s3', 'divide', res('s2'), const(1000))]
        self.assertEqual(scale_issues(q, converted, 60), [])

    def test_conversion_off_the_final_path_does_not_count(self):
        q = text_question('What was the change in revenue in millions?')
        steps = [step('s1', 'divide', doc(50000), const(1000)), step('s2', 'subtract', doc(60000), doc(50000))]
        self.assertEqual(len(scale_issues(q, steps, 10000)), 1)

    def test_table_caption_scale(self):
        q = caption_question('What was the change in revenue in millions?')
        steps = [step('s1', 'subtract', doc(60000, 'table_1'), doc(50000, 'table_1'))]
        [issue] = scale_issues(q, steps, 10000)
        self.assertEqual(issue.details['evidence_ids'], ['table_1'])
        self.assertEqual(scale_issues(q, steps + [step('s2', 'divide', res('s1'), const(1000))], 10), [])
        # The caption counts only when the header row was itself provided.
        provided = check_inputs(q, plan(*steps), {'table_1'}, answered(10000), scale_conversion_check=True)
        self.assertFalse([i for i in provided.issues if i.code == S.CODE])

    def test_average_keeps_scale(self):
        q = text_question('What was the average revenue in millions?')
        average = [step('s1', 'add', doc(50000), doc(60000)), step('s2', 'divide', res('s1'), const(2))]
        self.assertEqual(len(scale_issues(q, average, 55000)), 1)
        self.assertEqual(scale_issues(q, average + [step('s3', 'divide', res('s2'), const(1000))], 55), [])
        self.assertEqual(scale_issues(text_question('What was the average revenue in thousands?'), average, 55000), [])


class ProtectedCaseTests(unittest.TestCase):
    """Cases the check must leave to the existing checks (no issue added)."""

    def assert_silent(self, question, steps, answer=1, **kwargs):
        self.assertEqual(scale_issues(question, steps, answer, **kwargs), [])

    def test_ratios_percentages_and_growth(self):
        q = text_question('What was the change in revenue in millions?')
        for op in ('divide', 'percent', 'percent_change'):
            self.assert_silent(q, [step('s1', op, doc(60000), doc(50000))], 1.2)
        growth = [step('s1', 'subtract', doc(60000), doc(50000)), step('s2', 'divide', res('s1'), doc(50000))]
        self.assert_silent(q, growth, 0.2)
        self.assert_silent(q, [step('s1', 'divide', const(1000), doc(50000))], 0.02)

    def test_per_share_and_plain_values(self):
        q = text_question('What is the market value in millions?', 'The price was $ 45.20 per share in 2024 .')
        self.assert_silent(q, [step('s1', 'multiply', doc(45.2), const(2))], 90.4)
        plain = caption_question('What was the change in revenue in millions?', caption='')
        self.assert_silent(plain, [step('s1', 'subtract', doc(60000, 'table_1'), doc(50000, 'table_1'))], 10000)

    def test_general_constant_and_wrong_direction_are_not_judged(self):
        q = text_question('What was the change in revenue in millions?')
        self.assert_silent(q, CHANGE + [step('s2', 'multiply', res('s1'), const(1000))], 10000000)
        self.assert_silent(q, CHANGE + [step('s2', 'multiply', res('s1'), const(12))], 120000)

    def test_mixed_composite_ambiguous_or_no_scale(self):
        mixed = [step('s1', 'subtract', doc(60000), doc(1200))]
        self.assert_silent(text_question('What was the difference in millions?'), mixed, 58800)
        for question in ('What was the change in revenue?', 'What was the change in millions of shares?',
                         'Revenue is in thousands; what was the change in millions or billions?'):
            self.assert_silent(text_question(question), CHANGE, 10000)

    def test_unit_stated_only_elsewhere_is_not_propagated(self):
        q = caption_question('What was the change in revenue in millions?', caption='',
                             note='All amounts are in thousands .')
        self.assert_silent(q, [step('s1', 'subtract', doc(60000, 'table_1'), doc(50000, 'table_1'))], 10000)

    def test_insufficient_unanswered_and_unresolved(self):
        q = text_question('What was the change in revenue in millions?')
        insufficient = dict(status='insufficient_evidence', answer=None, unit=None, evidence_ids=[])
        self.assert_silent(q, CHANGE, result=insufficient)
        self.assert_silent(q, [step('s1', 'subtract', doc(60000), doc(12345))], 47655)   # Not in evidence.
        self.assert_silent(q, [step('s1', 'subtract', doc(60000), res('s9'))], 1)       # Broken reference.
        self.assertEqual(S.scale_conversion_issues(q, {}, set(), [], None), [])

    def test_default_check_has_no_scale_issue_and_otherwise_identical(self):
        q = text_question('What was the change in revenue in millions?')
        for steps in (CHANGE, CHANGE + [step('s2', 'divide', res('s1'), const(1000))]):
            off, on = report(q, steps, 10000, enabled=False), report(q, steps, 10000)
            self.assertFalse([i for i in off.issues if i.code == S.CODE])
            self.assertEqual(off.issues, [i for i in on.issues if i.code != S.CODE])


# ---------------------------------------------------------------- variant wiring and M integration

class VariantTests(unittest.TestCase):
    def test_b5_and_earlier_unchanged(self):
        self.assertEqual(vv.VERIFICATION_VARIANTS[-2:], ('B8', 'B9'))
        for variant in vv.VERIFICATION_VARIANTS[:-2]:
            self.assertEqual(vv.check_options(variant), vv.CHECK_OPTIONS)
            self.assertNotIn('scale_check', vv.verification_definition(variant))
        self.assertEqual(vv.check_options('B8'), dict(vv.CHECK_OPTIONS, scale_conversion_check=True))

    def test_b8_differs_from_b5_only_by_the_scale_check(self):
        b5, b8 = vv.verification_definition('B5'), vv.verification_definition('B8')
        self.assertEqual(b8['scale_check']['code'], S.CODE)
        self.assertEqual(len(b8['scale_check']['source_sha256']), 64)
        differing = {k for k in set(b5) | set(b8) if b5.get(k) != b8.get(k)}
        self.assertEqual(differing, {'variant', 'check_options', 'scale_check'})
        self.assertEqual(vv.REPAIR_STRUCTURE['B8'], vv.REPAIR_STRUCTURE['B5'])

    def test_runner_config_accepts_b8(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        config = sce.store_config(Path(__file__).resolve().parents[1], tmp / 'x', 'A1_B8', 'dev', revision='r')
        self.assertEqual(RunnerConfig.model_validate(config).common()['verification_variant'], 'B8')


def run_variant(variant, outputs):
    clock = Clock()
    engine = MeasuringEngine(outputs, clock)
    question = text_question('What was the change in revenue in millions?')
    result = run_m(question, engine, experiment=True, memory_monitor=GpuMemoryMonitor(cuda=NoCuda()), clock=clock,
                   prompt_variant='A1', verification_variant=variant)
    return result, engine


class MIntegrationTests(unittest.TestCase):
    INITIAL = planned(plan(*CHANGE), '$ thousand')
    REPAIR = planned(plan(*CHANGE, step('s2', 'divide', res('s1'), const(1000))), '$ million')

    def test_b8_repairs_once_b5_does_not(self):
        b5, e5 = run_variant('B5', [self.INITIAL])
        self.assertEqual((len(e5.inputs), b5.metrics.repair_count, b5.result.answer), (1, 0, 10000))
        b8, e8 = run_variant('B8', [self.INITIAL, self.REPAIR])
        self.assertEqual((len(e8.inputs), b8.metrics.repair_count, b8.metrics.llm_calls), (2, 1, 2))
        self.assertEqual(e8.inputs[0], e5.inputs[0])                   # Same initial prompt as B5.
        self.assertEqual(e8.formats, [e5.formats[0], ARITY_GRAMMAR])   # B5's repair grammar.
        first = next(e for e in b8.history if e['event'] == 'automatic_validation')
        self.assertIn(S.CODE, [i['code'] for i in first['report']['issues']])
        self.assertEqual((b8.result.status, b8.result.answer), ('answered', 10))
        cut = lambda run: next(i for i, e in enumerate(run.history)
                               if e['event'] == 'tool' and e['tool'] == 'check_inputs')
        self.assertEqual(b5.history[:cut(b5)], b8.history[:cut(b8)])
        # The scale option is host-owned: never part of recorded tool arguments or LLM messages.
        self.assertNotIn('scale_conversion_check', json.dumps(e8.inputs))
        tool = next(e for e in b8.history if e['event'] == 'tool' and e['tool'] == 'check_inputs')
        self.assertNotIn('scale_conversion_check', json.dumps(tool))

    def test_at_most_one_repair(self):
        run, engine = run_variant('B8', [self.INITIAL, self.INITIAL])
        self.assertEqual((len(engine.inputs), run.metrics.repair_count), (2, 1))
        self.assertEqual(run.result.status, 'failed')
        self.assertEqual(run.termination_reason, 'repair_validation_failed')


# ---------------------------------------------------------------- experiment B: A1_B8 store and analysis

class ExperimentBTests(unittest.TestCase):
    setUp = tpe.ExperimentStoreTests.setUp
    tearDown = tpe.ExperimentStoreTests.tearDown

    @property
    def b5_root(self):
        return Path(self.temp.name) / 'drive' / 'repair_structure_experiment'

    @property
    def new_root(self):
        return Path(self.temp.name) / 'drive' / 'scale_check_experiment'

    def run_new(self, *, shard='shard-one', **kwargs):
        engine = sce.SharedEngine(lambda **kw: tpe.ScriptedEngine())
        with patch.object(pe, 'RUNTIME_SHARD', shard):
            reports = sce.run_all(self.repo, self.new_root, labels=tuple(sce.LABELS), splits=tuple(sce.SPLITS),
                                  revision='test-revision', engine_factory=engine, runtime=Runtime(),
                                  provenance_factory=tpe.provenance, **kwargs)
        return reports, engine

    def test_store_resume_and_analysis(self):
        reports, engine = self.run_new()
        self.assertEqual(engine.loads, 1)
        for split in sce.SPLITS:
            manifest, _, records = read_store(self.new_root / 'A1_B8' / split / 'shard-one')
            self.assertEqual(manifest['common']['settings']['verification_variant'], 'B8')
            self.assertEqual(manifest['common']['verification'], vv.verification_definition('B8'))
            for record in records.values():
                self.assertLessEqual(record['run']['metrics']['llm_calls'], 2)
                self.assertTrue(record['run']['callback_counts']['matches_engine_and_tools'])
        reports, engine = self.run_new(shard='shard-two', resume=True)
        self.assertEqual((sum(r['executed'] for r in reports), engine.loads), (0, 0))
        with self.assertRaises(KeyError):
            ve.completed(self.new_root, 'A1_B8', 'dev')                 # Earlier runners do not know B8.
        with patch.object(pe, 'RUNTIME_SHARD', 'shard-one'):
            pe.run_all(self.repo, self.root, labels=('P1',), splits=tuple(pe.SPLITS), revision='test-revision',
                       engine_factory=pe.SharedEngine(lambda **kw: tpe.ScriptedEngine()), runtime=Runtime(),
                       provenance_factory=tpe.provenance)
            rse.run_all(self.repo, self.b5_root, labels=('A1_B5',), splits=tuple(rse.SPLITS),
                        revision='test-revision', engine_factory=rse.SharedEngine(lambda **kw: tpe.ScriptedEngine()),
                        runtime=Runtime(), provenance_factory=tpe.provenance)
        out = Path(self.temp.name) / 'analysis'
        tables = sce.analyze(self.repo, self.root, self.b5_root, self.new_root, self.answers, out)
        final = {r['label']: r for r in tables['final_performance']}
        self.assertEqual(list(final), list(sce.CATALOG))
        self.assertEqual([final[l]['reused'] for l in sce.CATALOG], [True, False, False])
        self.assertEqual([r['comparison'] for r in tables['pairwise']], ['B5->B8'])
        self.assertTrue(all(r['compatible'] for r in tables['compatibility']))
        identity = [r for r in tables['initial_identity'] if r['qid'] == 'ALL']
        self.assertEqual([r['comparison'] for r in identity], ['B5 vs B8'])
        self.assertEqual(identity[0]['raw_response_equal'], identity[0]['compared'])
        scale = {r['label']: r for r in tables['scale_check']}
        self.assertEqual(set(scale), {'A1_B5', 'A1_B8'})
        self.assertEqual(scale['A1_B5']['scale_issue'], 0)
        self.assertTrue((out / 'scale_check.csv').exists())
        self.assertEqual(len(list((self.b5_root / 'A1_B5' / 'dev').iterdir())), 1)   # Read only.


# ---------------------------------------------------------------- experiment A: C0 repair of B8-only targets

ITEMS = {i.qid: i for i in D.load_items()[0]}


def without_conversion(item):
    """The reference plan of a multi-step conversion item with its final conversion step left out, else None."""
    reference = item.reference_response
    steps = reference['plan']['steps'] if reference.get('kind') == 'plan' else []
    if item.group == 'control' or 'conversion' not in item.template or len(steps) < 2:
        return None
    dropped = copy.deepcopy(reference)
    dropped['plan']['steps'] = steps[:-1]
    return dropped


def c0_policy(item, messages, response_format):
    """C0: a plan that forgets the conversion step where there is one, else the reference plan.
    Repair calls: the reference plan."""
    if response_format == trd.REPAIR_FORMAT:
        return F.raw_response(item.reference_response)
    return F.raw_response(without_conversion(item) or item.reference_response)


class ExperimentATests(trd.TempRoot):
    def setUp(self):
        super().setUp()
        self.c0_root = self.root / 'c0'
        keys = [k for k in trd.R.design_keys(trd.MANIFEST) if k[1] == 'C0']
        trd.run(self.c0_root, trd.Engine(c0_policy), select=keys)
        self.repair_root = self.root / 'repair'

    def run_repair(self, **kwargs):
        engine = trd.Engine(c0_policy)
        kwargs.setdefault('shard', 'shard-a')
        report = C.run(self.repair_root, self.c0_root, engine_factory=lambda **k: engine, runtime=trd.Runtime(),
                       provenance_factory=trd.provenance(), require_t4=False, **kwargs)
        return report, engine

    def test_targets_are_b8_only_failures(self):
        checks, selected = C.targets(self.c0_root)
        self.assertEqual(len(checks), 70)
        self.assertTrue(selected)
        for qid, check in checks.items():
            if check is None:
                continue
            if check['group'] == 'new':
                self.assertNotEqual(check['b5_status'], 'failed')
                self.assertEqual((check['b8_status'], check['scale_issue']['code']), ('failed', S.CODE))
            if without_conversion(ITEMS[qid]) is None:          # Reference plans are never flagged.
                self.assertIsNone(check['scale_issue'], qid)
        self.assertTrue(all(without_conversion(ITEMS[q]) for q in selected))
        _, with_added = C.targets(self.c0_root, include_added=True)
        self.assertLess(len(selected), len(with_added))
        self.assertTrue(all(checks[q]['b5_status'] == 'failed' for q in set(with_added) - set(selected)))

    def test_one_repair_store_resume_and_analysis(self):
        _, selected = C.targets(self.c0_root)
        report, engine = self.run_repair(limit=1)
        self.assertEqual((report['executed'], len(engine.calls)), (1, 1))
        report, engine = self.run_repair(resume=True, shard='shard-b')
        self.assertEqual(report['executed'], len(selected) - 1)
        self.assertTrue(all(f == trd.REPAIR_FORMAT for _, f, _ in engine.calls))     # Repair calls only.
        with self.assertRaises(FileExistsError):
            self.run_repair(shard='shard-c')
        report, _ = self.run_repair(resume=True, shard='shard-c')
        self.assertEqual(report['executed'], 0)
        done = C.completed(self.repair_root)
        self.assertEqual(sorted(q for q, _, _ in done), sorted(selected))
        for record in done.values():
            self.assertEqual(record['run']['metrics']['llm_calls'], 1)
            self.assertTrue(all(record['diagnostic']['integrity'][k]
                                for k in ('one_call', 'constrained_format_ok', 'callbacks_match')))
            self.assertEqual(record['diagnostic']['initial_status'], 'failed')
        manifest, _, _ = read_store(self.repair_root / 'shard-a')
        self.assertEqual(manifest['common']['verification'], vv.verification_definition('B8'))
        result = C.analyze(self.repair_root, self.c0_root, self.root / 'analysis')
        total = next(r for r in result['summary'] if r['group'] == 'ALL')
        self.assertEqual((total['n'], total['one_call'], total['callbacks_match']), (len(selected),) * 3)
        self.assertEqual(total['scale_issue_cleared'], len(selected))           # Reference repair converts.
        self.assertTrue((self.root / 'analysis' / 'per_run.csv').exists())
        self.assertEqual(len(trd.records(self.c0_root)), 70)                     # C0 store only read.


class NotebookTests(unittest.TestCase):
    def test_b8_notebooks_compile_without_outputs(self):
        root = Path(__file__).resolve().parents[1]
        files = sorted((root / 'notebooks').glob('*_Scale_Check_*.ipynb'))
        self.assertEqual([f.name[:2] for f in files], ['23', '24'])
        for file in files:
            nb = json.loads(file.read_text(encoding='utf-8'))
            for cell in nb['cells']:
                self.assertFalse(cell.get('outputs'))
                if cell['cell_type'] == 'code':
                    compile(''.join(cell['source']).replace('!', '#!'), str(file), 'exec')


if __name__ == '__main__':
    unittest.main()
