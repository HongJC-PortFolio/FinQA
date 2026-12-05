"""Synthetic checks for experiments.report_table (stdlib only, no GPU, no pydantic).

Scorer summaries come from the real scoring.score.score so the fixture keeps the official shape.
"""

import csv
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments import report_table  # noqa: E402
from scoring import score as official  # noqa: E402

QIDS = ['S1', 'S2', 'M1', 'U1']
GOLDS = {
    'S1': dict(qid='S1', type='single', answer_type='number', exe_ans=10.0, answer_text='10', is_percent=False),
    'S2': dict(qid='S2', type='single', answer_type='number', exe_ans=20.0, answer_text='20', is_percent=False),
    'M1': dict(qid='M1', type='multi', answer_type='number', exe_ans=30.0, answer_text='30', is_percent=False),
    'U1': dict(qid='U1', type='unanswerable', answer_type='unanswerable', exe_ans=None, answer_text='',
               is_percent=False),
}
RIGHT = {'S1': ('answered', 10.0), 'S2': ('answered', 20.0), 'M1': ('answered', 30.0),
         'U1': ('insufficient_evidence', None)}
WRONG = {'S1': ('answered', 999.0), 'S2': ('answered', 999.0), 'M1': ('answered', 999.0),
         'U1': ('answered', 5.0)}
METRIC_FIELDS = ['qid', 'condition', 'repetition', 'status', 'total_latency', 'llm_latency', 'tool_latency',
                 'validation_latency', 'llm_calls', 'tool_calls', 'input_tokens', 'output_tokens',
                 'peak_vram', 'max_context_length', 'repair_count']

# condition: (correct questions per repetition, latency s, llm calls, peak VRAM MB per qid or None)
PLAN = {
    'P0': ([1, 1, 1], 2.0, 1, [None] * 4),
    'P1': ([2, 2, 2], 10.0, 4, [7500, 7500, 7500, 7500]),
    'P1+A': ([2, 3, 2], 11.0, 4, [7500, 7550, 7500, 7500]),
    'P1+B': ([3, 3, 3], 12.0, 6, [7600, 7500, 7500, 7500]),
    'M': ([3, 4, 3], 13.0, 5, [7800, 7600, '', 7500]),
}


def fixture():
    summaries, table, rows = [], [], []
    for condition, (counts, latency, calls, peaks) in PLAN.items():
        for repetition, n_right in enumerate(counts, start=1):
            results = {q: (RIGHT if i < n_right else WRONG)[q] for i, q in enumerate(QIDS)}
            summary, _ = official.score(GOLDS, results, strict=True)
            summaries.append(dict(condition=condition, repetition=repetition, summary=summary))
            for q, peak in zip(QIDS, peaks):
                rows.append(dict(qid=q, condition=condition, repetition=repetition, status=results[q][0],
                                 total_latency=latency, llm_latency=latency / 2, tool_latency=1,
                                 validation_latency=0, llm_calls=calls, tool_calls=2, input_tokens=1000 * calls,
                                 output_tokens=100, peak_vram='' if peak in (None, '') else peak,
                                 max_context_length=2000 + calls, repair_count=0))
        table.append(dict(agent=condition, expected=12, completed=12, missing=0,
                          callback_mismatches=0, incomplete_measurements=0))
    analysis = dict(inventory=dict(missing=[]), allow_partial=False, summaries=summaries, table=table)
    return analysis, rows


def write_inputs(directory, analysis, rows):
    analysis_dir, export_dir = os.path.join(directory, 'analysis'), os.path.join(directory, 'export')
    os.makedirs(analysis_dir), os.makedirs(export_dir)
    with open(os.path.join(analysis_dir, 'analysis.json'), 'w', encoding='utf-8') as stream:
        json.dump(analysis, stream)
    with open(os.path.join(export_dir, 'metrics.csv'), 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return analysis_dir, export_dir


class ReportTableTests(unittest.TestCase):
    def setUp(self):
        self.analysis, self.rows = fixture()
        self.stats = report_table.collect(self.analysis, self.rows)

    def test_scorer_fixture_has_expected_accuracy(self):
        self.assertAlmostEqual(self.stats['P1']['accuracy'], 0.5)
        self.assertAlmostEqual(self.stats['M']['accuracy'], (0.75 + 1.0 + 0.75) / 3)
        self.assertEqual((self.stats['M']['accuracy_min'], self.stats['M']['accuracy_max']), (0.75, 1.0))

    def test_by_type_and_unanswerable_come_from_scorer(self):
        m = self.stats['M']  # reps correct 3,4,3 of [S1,S2,M1,U1]
        self.assertAlmostEqual(m['single'], 1.0)
        self.assertAlmostEqual(m['multi'], 1.0)
        self.assertAlmostEqual(m['refusal_accuracy'], 1 / 3)  # U1 is right only in repetition 2
        self.assertAlmostEqual(self.stats['P0']['false_refusal'], 0.0)

    def test_cost_means_include_every_saved_run(self):
        self.assertAlmostEqual(self.stats['M']['latency'], 13.0)
        self.assertAlmostEqual(self.stats['M']['llm_calls'], 5.0)
        self.assertAlmostEqual(self.stats['M']['input_tokens'], 5000.0)
        self.assertEqual(self.stats['M']['runs'], 12)

    def test_vram_is_max_in_gb_and_excludes_unmeasured(self):
        m = self.stats['M']
        self.assertAlmostEqual(m['max_vram_gb'], 7.8)
        self.assertEqual(m['vram_runs'], 9)  # 3 of 12 rows blank
        self.assertIsNone(self.stats['P0']['max_vram_gb'])
        self.assertEqual(self.stats['M']['max_context'], 2005)

    def test_report_sentence(self):
        self.assertEqual(
            report_table.sentence('M', self.stats),
            '- **M**: P1 대비 정답률 +33.3%p, LLM 호출 ×1.25, 추론 시간 ×1.30, '
            '최대 VRAM 7.80 GB (P1 7.50 GB)')

    def test_sentence_marks_unmeasured_vram(self):
        self.assertIn('최대 VRAM 미측정 (P1 7.50 GB)', report_table.sentence('P0', self.stats))

    def test_ablation_uses_proposal_definition(self):
        # M 0.8333 vs P1+A 0.5833 (+25.0%p), vs P1+B 0.75 (+8.3%p); VRAM 7.80 vs 7.55 / 7.60 GB
        lines = report_table.ablation_table(self.stats)
        self.assertEqual(lines[2], '| B의 기여 (M − P1+A) | +25.0%p | ×1.25 | ×1.18 | ×1.25 | +0.25 GB |')
        self.assertEqual(lines[3], '| A의 기여 (M − P1+B) | +8.3%p | ×0.83 | ×1.08 | ×0.83 | +0.20 GB |')

    def test_ratio_with_zero_base_is_not_a_number(self):
        self.assertIsNone(report_table._ratio(1.0, 0))
        self.assertIsNone(report_table._ratio(None, 1.0))

    def test_render_has_all_sections_and_notes(self):
        text = report_table.render(self.analysis, self.rows)
        for heading in ('## 1. 조건별 결과', '## 2. P1 대비 보고 문장', '## 3. 절제', '## 4. 해석 주의'):
            self.assertIn(heading, text)
        self.assertIn('모니터 시작·종료 시간이 모든 조건에 같은 상수', text)
        self.assertNotIn('데이터 경고', text)

    def test_missing_base_or_ablation_conditions_degrade_gracefully(self):
        analysis = dict(self.analysis, table=[t for t in self.analysis['table'] if t['agent'] != 'P1'])
        text = report_table.render(analysis, self.rows)
        self.assertIn('P1 결과가 없어', text)

    def test_warnings_for_missing_and_mismatch(self):
        analysis, rows = fixture()
        analysis['table'][4].update(missing=3, callback_mismatches=2, incomplete_measurements=1)
        analysis['allow_partial'] = True
        text = report_table.render(analysis, rows)
        for fragment in ('탐색적 채점', 'M: 기대 12회 중 3회 누락', '콜백 집계 불일치 2건', '불완전한 실행 1건'):
            self.assertIn(fragment, text)

    def test_warns_when_export_does_not_match_analysis(self):
        analysis, rows = fixture()
        rows = [r for r in rows if not (r['condition'] == 'M' and r['repetition'] == 3)]
        text = report_table.render(analysis, rows)
        self.assertIn('M: metrics.csv 8행, 분석의 완료 실행 12건', text)
        self.assertNotIn('P1: metrics.csv', text)

    def test_cli_writes_new_file_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            analysis_dir, export_dir = write_inputs(directory, *fixture())
            output = os.path.join(directory, 'report.md')
            report_table.main([analysis_dir, export_dir, output])
            with open(output, encoding='utf-8') as stream:
                self.assertIn('P1 대비 정답률 +33.3%p', stream.read())
            with self.assertRaises(FileExistsError):
                report_table.main([analysis_dir, export_dir, output])


if __name__ == '__main__':
    unittest.main()
