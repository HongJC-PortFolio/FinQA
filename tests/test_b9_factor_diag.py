"""B9 (representation supplement for scale repairs) and DIAG_F1-F3 (insufficient-switch factor diagnosis).

Synthetic diagnostic data and fake engines only. CPU only; no FinQA dev/eval file is opened.
"""

import json
from pathlib import Path
import re
import unittest

from agents import verification_variants as vv
from experiments.repair_diagnostic import c0_repair as C
from experiments.repair_diagnostic import data as D
from experiments.repair_diagnostic import factor_diag as G
from experiments.repair_diagnostic import feedback as F
from experiments.runner_config import RunnerConfig
from experiments.runner_storage import read_store
from test_scale_check import MIntegrationTests, c0_policy, run_variant
from test_verification_experiment import BAD_PLAN, SUBTRACT, b, invoke
from test_baselines import plan
from test_strategies import planned
import test_repair_diagnostic_runner as trd

SUPPLEMENT = vv.REPRESENTATION_GUIDANCE


def repair_prompt(engine):
    return engine.inputs[1][-1]['content']


class B9VariantTests(unittest.TestCase):
    def test_definition_and_options(self):
        self.assertEqual(vv.check_options('B9'), vv.check_options('B8'))
        self.assertEqual(vv.REPAIR_STRUCTURE['B9'], vv.REPAIR_STRUCTURE['B8'])
        b8, b9 = vv.verification_definition('B8'), vv.verification_definition('B9')
        self.assertEqual({k for k in set(b8) | set(b9) if b8.get(k) != b9.get(k)}, {'variant', 'repair_supplement'})
        self.assertEqual(b9['repair_supplement']['trigger'], 'scale_conversion_missing')
        for variant in vv.VERIFICATION_VARIANTS[:-1]:
            self.assertNotIn('repair_supplement', vv.verification_definition(variant))
        self.assertEqual(RunnerConfig.model_fields['verification_variant'].annotation.__args__[0].__args__[-1], 'B9')

    def test_supplement_gives_no_value_factor_or_plan(self):
        self.assertIsNone(re.search(r'\d', SUPPLEMENT))
        for word in ('1000', 'thousand', 'million', 'billion', 'divide', 'multiply'):
            self.assertNotIn(word, SUPPLEMENT.lower())

    def test_supplement_only_with_the_scale_error(self):
        initial, repair = MIntegrationTests.INITIAL, MIntegrationTests.REPAIR
        b8, e8 = run_variant('B8', [initial, repair])
        b9, e9 = run_variant('B9', [initial, repair])
        self.assertEqual(e8.inputs[0], e9.inputs[0])
        self.assertNotIn(SUPPLEMENT, repair_prompt(e8))
        self.assertEqual(repair_prompt(e9).count(SUPPLEMENT), 1)
        self.assertEqual(repair_prompt(e9).replace(SUPPLEMENT, '', 1), repair_prompt(e8))
        self.assertEqual((b9.metrics.llm_calls, b9.metrics.repair_count, b9.result.answer), (2, 1, 10))
        self.assertEqual(e9.formats, e8.formats)
        # Another failure without the scale error: B9's repair input is B8's.
        script = [BAD_PLAN, planned(plan(*SUBTRACT), 'million')]
        (_, x8), (_, x9) = invoke(b('B8', 'A1'), script), invoke(b('B9', 'A1'), script)
        self.assertEqual(x8.inputs, x9.inputs)
        self.assertNotIn(SUPPLEMENT, json.dumps(x9.inputs))


class ExperimentAB9Tests(trd.TempRoot):
    def setUp(self):
        super().setUp()
        self.c0_root = self.root / 'c0'
        trd.run(self.c0_root, trd.Engine(c0_policy), select=[k for k in trd.R.design_keys(trd.MANIFEST) if k[1] == 'C0'])

    def repair(self, root, **kwargs):
        engine = trd.Engine(c0_policy)
        kwargs.setdefault('shard', 'shard-a')
        report = C.run(root, self.c0_root, engine_factory=lambda **k: engine, runtime=trd.Runtime(),
                       provenance_factory=trd.provenance(), require_t4=False, **kwargs)
        return report, engine

    def test_same_targets_single_change_and_comparison(self):
        _, selected = C.targets(self.c0_root)
        b8_root, b9_root = self.root / 'b8', self.root / 'b9'
        self.repair(b8_root, limit=1)
        with self.assertRaisesRegex(ValueError, 'stored B8 targets'):
            self.repair(b9_root, variant='B9', b8_root=b8_root)
        self.repair(b8_root, resume=True, shard='shard-b')
        diffs = C.prompt_diff(self.c0_root, b8_root=b8_root)
        self.assertEqual([d['qid'] for d in diffs], selected)
        self.assertTrue(all(d['same_prefix'] and d['only_supplement_added'] and d['stored_b8_input_reproduced']
                            for d in diffs))
        report, engine = self.repair(b9_root, variant='B9', b8_root=b8_root)
        self.assertEqual((report['executed'], len(engine.calls)), (len(selected), len(selected)))
        self.assertTrue(all(SUPPLEMENT in messages[-1]['content'] for _, _, messages in engine.calls))
        manifest, _, records = read_store(b9_root / 'shard-a')
        self.assertEqual(manifest['common']['verification'], vv.verification_definition('B9'))
        self.assertEqual(manifest['common']['settings']['verification_variant'], 'B9')
        for record in records.values():
            self.assertEqual(record['diagnostic']['variant'], 'B9')
            self.assertTrue(all(record['diagnostic']['integrity'][k]
                                for k in ('one_call', 'constrained_format_ok', 'callbacks_match')))
        result = C.compare(b8_root, b9_root, self.c0_root, self.root / 'cmp')
        self.assertEqual(result['paired'], len(selected))
        summary = {r['variant']: r for r in result['summary']}
        self.assertEqual(set(summary), {'B8', 'B9', 'ALL'})
        for name in ('per_run', 'summary', 'paired', 'transitions'):
            self.assertTrue((self.root / 'cmp' / f'{name}.csv').exists())
        with self.assertRaisesRegex(ValueError, 'another variant'):
            C.compare(b9_root, b9_root, self.c0_root, self.root / 'cmp2')


ITEMS, MANIFEST = D.load_inputs()


class FactorDesignTests(unittest.TestCase):
    def test_targets_and_design(self):
        chosen = G.targets(ITEMS, MANIFEST)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(len(G.design(ITEMS, MANIFEST)), 30)
        self.assertEqual(len(set(G.design(ITEMS, MANIFEST))), 30)

    def test_each_condition_changes_one_line_of_r1(self):
        for item in G.targets(ITEMS, MANIFEST):
            for condition in G.CONDITIONS:
                diff = G.message_diff(item, condition)
                self.assertTrue(diff['single_line_change'], (item.qid, condition))
                changed = G.variant_item(item, condition)
                for name in D.MODEL_FIELDS:
                    if name != 'oracle_r1':
                        self.assertEqual(getattr(changed, name), getattr(item, name))
                self.assertNotEqual(F.diagnostic_block(changed, 'R1'), F.diagnostic_block(item, 'R0'))
            self.assertIn('unanswerable', G.message_diff(item, 'DIAG_F1')['added'])
            self.assertIn('zero-based', G.message_diff(item, 'DIAG_F2')['added'])
            self.assertTrue(G.message_diff(item, 'DIAG_F3')['added'].endswith('value not in evidence.'))

    def test_f2_index_is_the_check_reports_operand_index(self):
        for item in G.targets(ITEMS, MANIFEST):
            _, (_, report) = F.build_context(item)
            line = next(l for l in G.note_lines(item, 'DIAG_F2') if l.startswith('Location'))
            step, index = re.match(r'Location: step (\S+), operand_index (\d+)', line).groups()
            mismatches = [(i['step_id'], i['operand_index']) for i in report['issues'] if i['code'] == 'value_mismatch']
            self.assertIn((step, int(index)), mismatches, item.qid)

    def test_no_answer_or_value_in_new_lines(self):
        for line in (G.F1_LINE, G.F3_LINE):
            self.assertIsNone(re.search(r'\d', line))
        self.assertNotIn('insufficient', G.F1_LINE.lower())     # Not forbidden, not suggested either.


class FactorRunTests(trd.TempRoot):
    def test_run_resume_integrity_and_analysis(self):
        base_root, root = self.root / 'base', self.root / 'factor'
        chosen = {i.qid for i in G.targets(ITEMS, MANIFEST)}
        trd.run(base_root, select=[k for k in trd.R.design_keys(MANIFEST) if k[0] in chosen and k[1] in ('R0', 'R1', 'R2')])
        engine = trd.Engine()
        run = lambda **kw: G.run(root, engine_factory=lambda **k: engine, runtime=trd.Runtime(), base_root=base_root,
                                 provenance_factory=trd.provenance(), require_t4=False, **kw)
        report = run(shard='shard-a', select=G.design(ITEMS, MANIFEST)[:4])
        self.assertEqual(report['executed'], 4)
        with self.assertRaises(FileExistsError):
            run(shard='shard-b')
        report = run(shard='shard-b', resume=True)
        self.assertEqual(report['executed'], 26)
        self.assertEqual(len(engine.calls), 30)
        self.assertTrue(all(f == trd.REPAIR_FORMAT for _, f, _ in engine.calls))
        state = G.status(root)
        self.assertEqual((state['completed'], state['missing'], state['integrity_failures']), (30, [], []))
        for (qid, condition, _), record in G.completed(root).items():
            sent = [m['content'] for m in record['run']['messages'] if 'ONE REVIEW ONLY' in m['content']]
            self.assertEqual(len(sent), 1)
            self.assertIn(record['diagnostic']['diagnostic_block'], sent[0])
            self.assertNotIn(record['diagnostic']['r1_block'], sent[0])
            self.assertNotEqual(record['diagnostic']['diagnostic_block'], record['diagnostic']['r1_block'])
        result = G.analyze(root, base_root, self.root / 'out')
        summary = {r['condition']: r for r in result['summary']}
        self.assertEqual(set(summary), {'R0', 'R1', 'R2', *G.CONDITIONS})
        self.assertTrue(all(r['n'] == 10 for r in summary.values()))
        self.assertEqual(len(result['transitions']), 2 * len(G.COMPARE))
        for name in ('per_run', 'summary', 'transitions', 'message_diff'):
            self.assertTrue((self.root / 'out' / f'{name}.csv').exists())
        self.assertEqual(len(trd.records(base_root)), 30)                       # Base store only read.


class NotebookTests(unittest.TestCase):
    def test_notebooks_compile_without_outputs(self):
        root = Path(__file__).resolve().parents[1]
        files = sorted((root / 'notebooks').glob('*_B9_Factor_*.ipynb'))
        self.assertEqual([f.name[:2] for f in files], ['25', '26'])
        for file in files:
            nb = json.loads(file.read_text(encoding='utf-8'))
            for cell in nb['cells']:
                self.assertFalse(cell.get('outputs'))
                if cell['cell_type'] == 'code':
                    compile(''.join(cell['source']).replace('!', '#!'), str(file), 'exec')


if __name__ == '__main__':
    unittest.main()
