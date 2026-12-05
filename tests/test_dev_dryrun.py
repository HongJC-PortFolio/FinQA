"""Dev dry-run helpers. Stdlib checks always run; the rehearsal needs pydantic and langgraph.

The rehearsal pushes the real dev question file and team manifest through the real Runner (fake
engine, no GPU), then the real analyze() and export() into report_table and the dry-run summary.
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import dev_dryrun, report_table  # noqa: E402

HAVE_DEPS = all(importlib.util.find_spec(name) for name in ('pydantic', 'langgraph', 'langchain_core'))
HEADER = ['qid', 'condition', 'repetition', 'status', 'termination_reason', 'total_latency', 'llm_latency',
          'tool_latency', 'validation_latency', 'peak_vram']


def row(condition, status, total, llm, tool, validation, peak, reason='final_answer'):
    return dict(qid='q', condition=condition, repetition=1, status=status, termination_reason=reason,
                total_latency=total, llm_latency=llm, tool_latency=tool, validation_latency=validation,
                peak_vram=peak)


class SummaryTests(unittest.TestCase):
    def rows(self):
        return [row('P0', 'answered', 4.0, 3.0, 0.0, 0.0, 7000),
                row('P0', 'failed', 2.0, 1.5, 0.0, 0.0, '', reason='parse_error'),
                row('P1', 'insufficient_evidence', 10.0, 7.0, 1.0, 0.5, 7500)]

    def test_unclassified_time_and_projection(self):
        s = dev_dryrun.summarize(self.rows())
        self.assertAlmostEqual(s['P0']['mean_total'], 3.0)
        self.assertAlmostEqual(s['P0']['mean_unclassified'], (1.0 + 0.5) / 2)
        self.assertAlmostEqual(s['P0']['unclassified_share'], 0.25)
        self.assertAlmostEqual(s['P0']['projected_hours'], 3.0 * 92 * 3 / 3600)
        self.assertAlmostEqual(s['P1']['mean_unclassified'], 1.5)

    def test_conditions_listed_in_canonical_order(self):
        rows = [row(c, 'answered', 1.0, 0.5, 0.0, 0.0, '') for c in ('M', 'P1+B', 'P0', 'P1', 'P1+A')]
        self.assertEqual(list(dev_dryrun.summarize(rows)), ['P0', 'P1', 'P1+A', 'P1+B', 'M'])

    def test_status_terminations_and_vram(self):
        s = dev_dryrun.summarize(self.rows())
        self.assertEqual(s['P0']['status'], {'answered': 1, 'failed': 1})
        self.assertEqual(s['P0']['terminations'], {'final_answer': 1, 'parse_error': 1})
        self.assertAlmostEqual(s['P0']['max_vram_gb'], 7.0)
        self.assertEqual(s['P0']['vram_runs'], 1)  # blank peak excluded

    def test_render_states_limits(self):
        text = dev_dryrun.render_summary(self.rows())
        for fragment in ('| P0 | 2 | 1/0/1 |', '| P1 | 1 | 0/1/0 |', '거부 경로', 'D06', '대략치'):
            self.assertIn(fragment, text)

    def test_monitor_overhead_uses_start_stop_pair(self):
        calls = []

        class Monitor:
            def start(self): calls.append('start')
            def stop(self): calls.append('stop')

        ticks = iter(range(100))
        result = dev_dryrun.measure_monitor_overhead(3, monitor_factory=Monitor, clock=lambda: next(ticks))
        self.assertEqual(calls, ['start', 'stop'] * 3)
        self.assertEqual((result['repeats'], result['mean'], result['min'], result['max']), (3, 1, 1, 1))

    def test_first_qids_reads_dev_questions_only(self):
        qids = dev_dryrun.first_qids(ROOT, 3)
        self.assertEqual(len(qids), 3)
        names = [json.loads(l)['qid'] for l in
                 (ROOT / 'data_processed' / 'dev_questions.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(qids, names[:3])

    def test_notebook_compiles_and_has_no_outputs(self):
        notebook = ROOT / 'notebooks' / '08_Dev_DryRun.ipynb'
        data = json.loads(notebook.read_text(encoding='utf-8'))
        self.assertEqual(data['nbformat'], 4)
        for cell in data['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), str(notebook), 'exec')
                self.assertEqual(cell['outputs'], [])
                self.assertNotIn('\n!', '\n' + ''.join(cell['source']))  # no shell magics

    def test_notebook_checks_gpu_before_cloning_or_installing(self):
        data = json.loads((ROOT / 'notebooks' / '08_Dev_DryRun.ipynb').read_text(encoding='utf-8'))
        install = ''.join(data['cells'][2]['source'])
        self.assertIn("shutil.which('nvidia-smi')", install)
        self.assertLess(install.index("shutil.which('nvidia-smi')"), install.index('git'))
        self.assertLess(install.index("shutil.which('nvidia-smi')"), install.index('pip'))

    def test_notebook_settings_have_no_placeholders(self):
        import re
        data = json.loads((ROOT / 'notebooks' / '08_Dev_DryRun.ipynb').read_text(encoding='utf-8'))
        settings = ''.join(data['cells'][1]['source'])
        self.assertIsNotNone(re.search(r"COMMIT = '[0-9a-f]{40}'", settings))
        self.assertNotIn('REPLACE', settings)

    def test_dev_config_cache_policy_override(self):
        default = dev_dryrun.dev_config(ROOT, '/tmp/out')
        gc_cuda = dev_dryrun.dev_config(ROOT, '/tmp/out', cache_policy='gc_cuda')
        self.assertEqual(default['cache_policy'], 'none')
        self.assertEqual(gc_cuda['cache_policy'], 'gc_cuda')
        self.assertEqual((gc_cuda['order'], gc_cuda['seed'], gc_cuda['warmup_calls']), ('random', 42, 1))

    def test_notebooks_pin_team_repo_and_d10_packages(self):
        for name in ('06_Experiment_Runner.ipynb', '07_Experiment_Analysis.ipynb', '08_Dev_DryRun.ipynb'):
            path = ROOT / 'notebooks' / name
            data = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(data['nbformat'], 4)
            code = '\n'.join(''.join(c['source']) for c in data['cells'] if c['cell_type'] == 'code')
            for cell in data['cells']:
                if cell['cell_type'] == 'code':
                    compile(''.join(cell['source']), str(path), 'exec')
                    self.assertEqual(cell['outputs'], [])
            self.assertIn("REPO_URL = 'https://github.com/reangma/finQA.git'", code)
            self.assertNotIn('HongJC-PortFolio', code)
            for spec in dev_dryrun.PINNED_GPU_PACKAGES:
                self.assertIn(spec, code)


@unittest.skipUnless(HAVE_DEPS, 'needs pydantic, langgraph, langchain-core')
class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_dev(self, question_ids):
        from unittest.mock import Mock
        from experiments.agent_runner import run_experiment
        from test_baselines import Clock
        from test_experiment_runner import Engine, Runtime

        class Repeating(Engine):  # never runs out of scripted replies
            def generate(self, messages):
                self.outputs.append('100')
                return super().generate(messages)

        config = dev_dryrun.dev_config(ROOT, self.root / 'store', revision='test-revision',
                                       question_ids=question_ids)
        code = lambda: dict(commit='test', source_sha256='source', branch='test', worktree_status='')
        result = run_experiment(config, engine_factory=Mock(return_value=Repeating([], Clock())),
                                runtime=Runtime(), provenance_factory=code)
        return config, result

    def finish(self, partial):
        from experiments.runner_analysis import analyze
        from experiments.runner_storage import export
        analyze(self.root / 'store', ROOT / 'data_processed' / 'dev_answers.jsonl', self.root / 'analysis',
                allow_partial=partial)
        export(self.root / 'store', self.root / 'export')
        return report_table.load_inputs(self.root / 'analysis', self.root / 'export')

    def test_final_notebook_cell_reads_a_real_manifest(self):
        import contextlib
        import io
        import re
        self.run_dev(dev_dryrun.first_qids(ROOT, 2))
        cells = json.loads((ROOT / 'notebooks' / '08_Dev_DryRun.ipynb').read_text(encoding='utf-8'))['cells']
        source = next(''.join(c['source']) for c in cells if "'manifest.json'" in ''.join(c['source']))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(source, dict(json=json, Path=Path, re=re, FULL_OUT=str(self.root / 'store')))
        text = out.getvalue()
        for fragment in ('tokenizer_revision', 'model_revision (manifest)', 'packages', 'hardware'):
            self.assertIn(fragment, text)

    def test_config_is_a_pilot_not_the_main_study(self):
        from experiments.runner_config import RunnerConfig
        config = RunnerConfig.model_validate(dev_dryrun.dev_config(ROOT, self.root / 'x'))
        self.assertFalse(config.main_experiment or config.policies_confirmed)
        self.assertEqual((config.repetitions, config.warmup_calls >= 1), ([1], True))
        self.assertTrue(config.questions.endswith('dev_questions.jsonl'))
        self.assertEqual(config.conditions, dev_dryrun.CONDITIONS)

    def test_smoke_runs_five_conditions_on_real_dev_files(self):
        config, result = self.run_dev(dev_dryrun.first_qids(ROOT, 3))
        self.assertEqual((result['selected'], result['executed'], result['expected']), (15, 15, 150))
        analysis, rows = self.finish(partial=True)
        self.assertEqual(len(rows), 15)
        self.assertEqual({r['condition'] for r in rows}, set(dev_dryrun.CONDITIONS))
        self.assertTrue(analysis['allow_partial'])
        self.assertIn('탐색적 채점', report_table.render(analysis, rows))

    def test_full_dev_run_feeds_report_table_and_summary(self):
        config, result = self.run_dev(None)
        self.assertEqual((result['executed'], result['expected']), (150, 150))
        analysis, rows = self.finish(partial=False)
        self.assertEqual(len(rows), 150)
        text = report_table.render(analysis, rows)
        self.assertNotIn('데이터 경고', text)  # real analysis.json agrees with real metrics.csv
        for heading in ('## 1. 조건별 결과', '## 2. P1 대비 보고 문장', '## 3. 절제'):
            self.assertIn(heading, text)
        self.assertNotIn('만들 수 없다', text)
        summary = dev_dryrun.render_summary(rows)
        self.assertIn('| P1+B | 30 |', summary)
        self.assertEqual(os.path.basename(config['questions']), 'dev_questions.jsonl')


if __name__ == '__main__':
    unittest.main()
