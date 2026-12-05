"""D06 dev unanswerable questions: restoration check maths and the committed output files.

The regeneration test needs the original FinQA clone (FinQA/dataset); it is skipped without it.
"""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scoring'))
import make_dev_unans as m  # noqa: E402

DATA = ROOT / 'data_processed'
FILES = ('dev_unans_questions.jsonl', 'dev_unans_answers.jsonl', 'dev_unans_review.csv',
         'dev_unans_manifest.json')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding='utf-8').splitlines()]


class RestorationMath(unittest.TestCase):
    LAB = dict(exe_ans=0.5, is_percent=False, answer_text='')

    def test_sum_of_two_pool_numbers_is_found(self):
        err, value, _ = m.closest_combo([10.0, 20.0, 35.0], 30.0, 0.01, max_terms=2)
        self.assertLessEqual(err, 0.01)
        self.assertAlmostEqual(value, 30.0)

    def test_three_terms_reach_what_two_cannot(self):
        pool = [2.0, 3.0, 7.0]  # 12 = 2 + 3 + 7
        self.assertGreater(m.closest_combo(pool, 12.0, 0.01, max_terms=2)[0], 0.01)
        self.assertLessEqual(m.closest_combo(pool, 12.0, 0.01, max_terms=3)[0], 0.01)

    def test_deleted_inputs_restorable_when_every_input_is_a_sum(self):
        steps = [dict(arg1='10', arg2='20')]
        result = m.restoration_check([3.0, 7.0, 15.0, 5.0], self.LAB, steps, max_terms=2, answer_filter=False)
        self.assertEqual(result['reason'], 'inputs_restorable')

    def test_not_restorable_when_one_input_has_no_source(self):
        steps = [dict(arg1='10', arg2='7777')]
        result = m.restoration_check([3.0, 7.0, 15.0], self.LAB, steps, max_terms=2, answer_filter=False)
        self.assertIsNone(result['reason'])

    def test_answer_filter_is_the_only_thing_that_rejects_an_answer_match(self):
        lab = dict(exe_ans=30.0, is_percent=False, answer_text='')
        steps = [dict(arg1='9999', arg2='8888')]
        pool = [10.0, 20.0]
        self.assertIsNone(m.restoration_check(pool, lab, steps, 2, answer_filter=False)['reason'])
        self.assertEqual(m.restoration_check(pool, lab, steps, 2, answer_filter=True)['reason'],
                         'answer_restorable')

    def test_settings_match_the_calibration_choice(self):
        self.assertEqual((m.MAX_TERMS, m.ANSWER_FILTER, m.TOL), (2, True, 0.01))


class CommittedFiles(unittest.TestCase):
    def test_all_four_files_exist(self):
        for name in FILES:
            self.assertTrue((DATA / name).exists(), name)

    def test_ten_unanswerable_questions_with_fresh_ids(self):
        questions, answers = rows('dev_unans_questions.jsonl'), rows('dev_unans_answers.jsonl')
        qids = [q['qid'] for q in questions]
        self.assertEqual(qids, [f'D{n:03d}' for n in range(31, 41)])
        self.assertEqual(qids, [a['qid'] for a in answers])
        used = {q['qid'] for q in rows('dev_questions.jsonl')} | {q['qid'] for q in rows('eval_questions.jsonl')}
        self.assertFalse(used & set(qids))
        for q in questions:
            self.assertEqual(set(q), {'qid', 'question', 'text', 'table'})

    def test_answers_are_refusals_and_removed_evidence_is_gone(self):
        questions = {q['qid']: q for q in rows('dev_unans_questions.jsonl')}
        for a in rows('dev_unans_answers.jsonl'):
            self.assertEqual((a['type'], a['gold_inds'], a['exe_ans']), ('unanswerable', [], None))
            shown = {x['id'] for x in questions[a['qid']]['text']} | {x['id'] for x in questions[a['qid']]['table']}
            self.assertTrue(a['removed_evidence'])
            self.assertFalse(set(a['removed_evidence']) & shown, a['qid'])
        raw = (DATA / 'dev_unans_questions.jsonl').read_text(encoding='utf-8')
        self.assertNotIn('unanswerable', raw)

    def test_source_questions_are_not_in_dev_30_or_the_eval_set(self):
        dev_ids = {a['finqa_id'] for a in rows('dev_answers.jsonl')}
        eval_ids = {a['finqa_id'] for a in rows('eval_answers.jsonl')}
        mine = {a['finqa_id'] for a in rows('dev_unans_answers.jsonl')}
        self.assertEqual(len(mine), 10)
        self.assertFalse(mine & dev_ids)
        self.assertFalse(mine & eval_ids)

    def test_manifest_hashes_match_the_files_and_the_untouched_main_files(self):
        meta = json.loads((DATA / 'dev_unans_manifest.json').read_text(encoding='utf-8'))
        for name, digest in meta['output_sha256'].items():
            self.assertEqual(sha(DATA / name), digest, name)
        main = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))['output_sha256']
        for name, digest in meta['main_manifest_output_sha256_dev'].items():
            self.assertEqual(sha(DATA / name), digest, name)
            self.assertEqual(main[name], digest, name)

    def test_recorded_config_equals_the_script_constants(self):
        config = json.loads((DATA / 'dev_unans_manifest.json').read_text(encoding='utf-8'))['config']
        self.assertEqual(config['REVIEW_REJECTED'], sorted(m.REVIEW_REJECTED))
        self.assertEqual((config['MAX_TERMS'], config['ANSWER_FILTER'], config['TOL']),
                         (m.MAX_TERMS, m.ANSWER_FILTER, m.TOL))

    def test_review_sheet_has_a_blank_reviewer_column_per_question(self):
        with (DATA / 'dev_unans_review.csv').open(encoding='utf-8-sig', newline='') as stream:
            sheet = list(csv.DictReader(stream))
        self.assertEqual([r['qid'] for r in sheet], [f'D{n:03d}' for n in range(31, 41)])
        self.assertIn('reviewer1', sheet[0])

    def test_scorer_accepts_the_combined_golds(self):
        import score
        golds = {a['qid']: a for name in ('dev_answers.jsonl', 'dev_unans_answers.jsonl') for a in rows(name)}
        self.assertEqual(len(golds), 40)
        refuse_all = {qid: ('insufficient_evidence', None) for qid in golds}
        summary = score.score(golds, refuse_all, strict=True)[0]
        self.assertEqual(summary['unanswerable']['correct'], 10)
        self.assertEqual(summary['unanswerable']['refusal_accuracy'], 1.0)


@unittest.skipUnless((ROOT / 'FinQA' / 'dataset' / 'dev.json').exists(), 'needs the original FinQA clone')
class Regeneration(unittest.TestCase):
    def test_script_reproduces_the_committed_files_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([sys.executable, str(ROOT / 'scripts' / 'make_dev_unans.py'), '--finqa_dir',
                            str(ROOT / 'FinQA'), '--data_dir', str(DATA), '--out_dir', out],
                           check=True, capture_output=True, cwd=ROOT)
            for name in FILES:
                self.assertEqual(sha(Path(out) / name), sha(DATA / name), name)


if __name__ == '__main__':
    unittest.main()
