"""generalization_v1 생성 절차 검사. 합성 FinQA 항목만 쓰며 실제 dev/eval/정답 파일은 읽지 않는다."""

import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import make_generalization_v1 as g  # noqa: E402
import prepare_data as pd  # noqa: E402


def item(company, year, page, n, steps, *, question=None, answer='1.0', exe=1.0, body=None):
    fid = f'{company}/{year}/page_{page}.pdf-{n}'
    return {
        'id': fid, 'filename': g.page_of(fid),
        'pre_text': [body or f'sentence about {company} {year} {page}'], 'post_text': ['.'],
        'table': [['', '2019'], ['revenue', '$ 10']], 'table_ori': [],
        'qa': {'question': question or f'what is metric {n} of {company} {year} {page}?',
               'answer': answer, 'exe_ans': exe, 'explanation': '', 'ann_table_rows': [],
               'ann_text_rows': [], 'program': 'add(1, 2)', 'gold_inds': {'table_1': 'x'},
               'steps': [{'op': 'add1-1', 'arg1': '1', 'arg2': '2', 'res': '3'}] * steps,
               'program_re': '', 'tfidftopn': {}, 'model_input': []},
    }


def corpus(n_each=130):
    """회사마다 문서 한 개, 문항 한 개씩인 합성 dev."""
    return [item(f'S{i:03d}', 2019, 10, 1, 1) for i in range(n_each)] + \
        [item(f'M{i:03d}', 2019, 20, 1, 2 + i % 2) for i in range(n_each)]


class Selection(unittest.TestCase):
    def setUp(self):
        self.dev = corpus()
        self.files, self.parsed = g.build(self.dev, set())

    def test_classification_reuses_step_count(self):
        steps = {e['id']: len(e['qa']['steps']) for e in self.dev}
        for a in self.parsed['answers']:
            self.assertEqual(a['type'], 'single' if steps[a['finqa_id']] == 1 else 'multi')
            self.assertEqual(a['type'], pd.labels(next(e for e in self.dev
                                                       if e['id'] == a['finqa_id']))['type'])

    def test_selects_200_with_balanced_nested_blocks(self):
        self.assertTrue(g.validate(self.files, self.parsed, set()))
        blocks = self.parsed['blocks']
        self.assertEqual([len(b['qids']) for b in blocks['blocks']], [50] * 4)
        self.assertEqual(sorted(blocks['cumulative'], key=int), ['50', '100', '150', '200'])
        types = {a['qid']: a['type'] for a in self.parsed['answers']}
        for b in blocks['blocks']:
            self.assertEqual(Counter(types[q] for q in b['qids']), Counter(single=25, multi=25))
        self.assertLess(set(blocks['cumulative']['50']), set(blocks['cumulative']['100']))

    def test_same_seed_is_byte_identical_regardless_of_input_order(self):
        shuffled = list(self.dev)
        random.Random(7).shuffle(shuffled)
        again, _ = g.build(shuffled, set())
        self.assertEqual(self.files, again)

    def test_questions_hold_no_answer_or_source_fields(self):
        for line in self.files['questions.jsonl'].decode('utf-8').splitlines():
            row = json.loads(line)
            self.assertEqual(set(row), pd.QUESTION_KEYS)
        raw = self.files['questions.jsonl'].decode('utf-8')
        for a in self.parsed['answers']:
            self.assertNotIn(a['finqa_id'], raw)
        answers = [json.loads(x) for x in self.files['answers.jsonl'].decode('utf-8').splitlines()]
        self.assertTrue(all({'finqa_id', 'type', 'exe_ans', 'program'} <= set(a) for a in answers))

    def test_prefers_unused_documents(self):
        dev = corpus(110) + [item('S000', 2019, 11, k, 1) for k in range(1, 30)]
        _, parsed = g.build(dev, set())
        docs = Counter(g.doc_of(a['finqa_id']) for a in parsed['answers'])
        self.assertEqual(max(docs.values()), 1)

    def test_too_few_candidates_stops(self):
        with self.assertRaises(SystemExit):
            g.build(corpus(99), set())


class Dedup(unittest.TestCase):
    def test_each_overlap_level_is_excluded(self):
        used = item('USED', 2018, 1, 1, 1, question='How much revenue?', body='shared body')
        cases = {
            'finqa_id': item('USED', 2018, 1, 1, 1),
            'question': item('QQ', 2017, 5, 1, 1, question='how much  REVENUE'),
            'content': item('CC', 2017, 6, 1, 1, question='What is the shared body?', body='shared body'),
            'page': item('USED', 2018, 1, 2, 1),
            'document': item('USED', 2018, 2, 1, 1),
            'label_mismatch': item('LM', 2017, 7, 1, 1, answer='10%', exe=52336.0),
        }
        dev = [used] + list(cases.values())[1:] + [item('DUP', 2016, 1, 1, 1, question='q?'),
                                                   item('DUP', 2016, 1, 2, 1, question='Q ?')]
        pool, excluded, _ = g.candidates(dev, {used['id']})
        self.assertEqual(excluded, {'finqa_id': 1, 'question': 1, 'content': 1, 'page': 1,
                                    'document': 1, 'label_mismatch': 1, 'within_set_duplicate': 1})
        self.assertEqual([e['id'] for e in pool['single']], ['DUP/2016/page_1.pdf-1'])

    def test_used_items_outside_the_split_still_block_their_page_and_document(self):
        dev = [item('T', 2015, 3, 2, 1), item('T', 2015, 4, 1, 1), item('T', 2016, 3, 1, 1)]
        pool, excluded, _ = g.candidates(dev, {'T/2015/page_3.pdf-1'})
        self.assertEqual(excluded, {'page': 1, 'document': 1})
        self.assertEqual([e['id'] for e in pool['single']], ['T/2016/page_3.pdf-1'])

    def test_same_company_other_year_is_not_excluded(self):
        self.assertNotEqual(g.doc_of('ABC/2015/page_1.pdf-1'), g.doc_of('ABC/2016/page_1.pdf-1'))

    def test_selection_never_contains_used_ids(self):
        dev = corpus()
        used = {dev[0]['id'], dev[-1]['id']}
        files, parsed = g.build(dev, used)
        self.assertTrue(g.validate(files, parsed, used))
        self.assertFalse({a['finqa_id'] for a in parsed['answers']} & used)


class CorruptionAndFreeze(unittest.TestCase):
    def setUp(self):
        self.files, self.parsed = g.build(corpus(), set())

    def test_validate_detects_broken_blocks_and_evidence(self):
        bad = json.loads(json.dumps(self.parsed))
        b1, b2 = bad['blocks']['blocks'][0]['qids'], bad['blocks']['blocks'][1]['qids']
        b1[0], b2[0] = b2[0], b1[0]
        with self.assertRaises(AssertionError):
            g.validate(self.files, bad, set())

        bad = json.loads(json.dumps(self.parsed))
        bad['answers'][0]['gold_inds'] = ['table_99']
        with self.assertRaises(AssertionError):
            g.validate(self.files, bad, set())

        bad = json.loads(json.dumps(self.parsed))
        bad['answers'][1]['finqa_id'] = bad['answers'][0]['finqa_id']
        with self.assertRaises(AssertionError):
            g.validate(self.files, bad, set())

    def test_validate_detects_answer_fields_in_questions(self):
        rows = [json.loads(x) for x in self.files['questions.jsonl'].decode('utf-8').splitlines()]
        rows[0]['exe_ans'] = 1.0
        files = {**self.files, 'questions.jsonl': pd.to_jsonl(rows)}
        with self.assertRaises(Exception):
            g.validate(files, self.parsed, set())

    def _frozen(self, tmp):
        m = g.manifest(self.files, self.parsed, source_sha='0' * 64, revision='r',
                       groups={'x': {'Z/2000/page_1.pdf-1'}}, ref_files={}, git_commit='c1')
        files = {**self.files, 'manifest.json': g.dumps(m)}
        out = Path(tmp) / 'gen'
        g.write_new(out, files)
        return out, files, m

    def test_manifest_hashes_and_regeneration_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, files, m = self._frozen(tmp)
            for name, h in m['output_sha256'].items():
                self.assertEqual(g.sha((out / name).read_bytes()), h)
            self.assertEqual(m['selected']['by_type'], {'single': 100, 'multi': 100})
            self.assertEqual(len(m['id_map']), 200)
            g.verify_saved(out, files, {**m, 'git_commit': 'c2'})   # 커밋만 달라도 통과

            (out / 'answers.jsonl').write_bytes(files['answers.jsonl'].replace(b'G001', b'G999', 1))
            with self.assertRaises(AssertionError):
                g.verify_saved(out, files, m)

    def test_frozen_files_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, files, _ = self._frozen(tmp)
            before = {n: (out / n).read_bytes() for n in g.OUT_FILES}
            with self.assertRaises(SystemExit):
                g.write_new(out, files)
            (out / 'questions.jsonl').unlink()
            with self.assertRaises(SystemExit):           # 일부만 남아 있어도 멈춘다
                g.write_new(out, files)
            self.assertEqual(before['answers.jsonl'], (out / 'answers.jsonl').read_bytes())


if __name__ == '__main__':
    unittest.main()
