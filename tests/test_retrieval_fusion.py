"""CPU-only R5 tests. Synthetic fixtures and the first two development questions."""

import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from agents.schemas import QuestionInput
from experiments.retrieval import retrieval_methods as baseline
from experiments.retrieval.run_experiment import ROOT, TokenCounter, load_jsonl, unique_by_qid
from experiments.retrieval_improvement import retrieval_methods as old
from experiments.retrieval_improvement import run_experiment as old_runner
from experiments.retrieval_fusion import run_experiment as runner
from experiments.retrieval_fusion.retrieval_methods import (
    Condition, build_index, combined_score, conditions, reference_condition, search,
)
from experiments.retrieval_fusion.regression import compare_records, compare_saved


def question(query='revenue 2023', **changes):
    data = dict(qid='synthetic', question=query,
        table=[dict(id='table_7', cells=['Year', '2023', '2024']),
               dict(id='table_12', cells=['Revenue', '100', '120'])],
        text=[dict(id='text_8', part='pre', sent='Revenue is shown below.')])
    data.update(changes)
    return QuestionInput.model_validate(data)


def records_for(q, grid):
    runs = runner.generate_rankings([q], grid, warmups=0, repeats=1)
    labels = {q.qid: dict(qid=q.qid, type='single', gold_inds=[q.table[-1].id])}
    return runner.evaluate([q], runs, labels, TokenCounter('off'))


class FusionTests(unittest.TestCase):
    def test_grid_ids_and_categories(self):
        grid = conditions()
        self.assertEqual(len(grid), 36)
        self.assertEqual(len({c.id for c in grid}), 36)
        self.assertEqual(sum(c.alpha == c.beta == 0 for c in grid), 1)
        self.assertEqual(sum(c.alpha > 0 and c.beta == 0 for c in grid), 5)
        self.assertEqual(sum(c.alpha == 0 and c.beta > 0 for c in grid), 5)
        self.assertEqual(sum(c.alpha > 0 and c.beta > 0 for c in grid), 25)
        self.assertEqual(Condition(2, 4).id, 'R5-Y2-C4')
        self.assertEqual(sum(reference_condition(c) is not None for c in grid), 7)

    def test_zero_weights_exact_s3_h0(self):
        q = question()
        hits, _ = search(build_index(q, Condition(0, 0)), q.question)
        self.assertEqual(hits, baseline.rank(baseline.build_index(q, 'H0', algorithm='S3'), q.question, 'S3'))

    def test_year_only_exact_r2_existing_weights(self):
        q = question()
        for weight in (.5, 1, 2):
            expected, details = old.search(old.build_index(q, old.Condition('R2', method='M1', weight=weight)), q.question)
            hits, actual = search(build_index(q, Condition(weight, 0)), q.question)
            self.assertEqual(hits, expected)
            self.assertEqual([r['header_auxiliary_score'] for r in actual], [r['header_auxiliary_score'] for r in details])

    def test_context_only_exact_r4_existing_weights(self):
        q = question()
        for weight in (.5, 1, 2):
            expected, details = old.search(old.build_index(q, old.Condition('R4', method='M1', weight=weight)), q.question)
            hits, actual = search(build_index(q, Condition(0, weight)), q.question)
            self.assertEqual(hits, expected)
            self.assertEqual([r['context_auxiliary_score'] for r in actual], [r['context_auxiliary_score'] for r in details])

    def test_independent_addition_and_diagnostics(self):
        self.assertEqual(combined_score(1, .5, .25, Condition(2, 4)), 3)
        q = question()
        _, details = search(build_index(q, Condition(2, 4)), q.question)
        row = next(r for r in details if r['evidence_id'] == 'table_12')
        self.assertEqual(row['header_auxiliary_score'], 1)
        self.assertEqual(row['context_auxiliary_score'], .5)
        self.assertEqual(row['weighted_year_score'], 2)
        self.assertEqual(row['weighted_context_score'], 2)
        self.assertEqual(row['final_score'], row['original_score'] + 2 + 2)

    def test_no_auxiliary_and_zero_denominators(self):
        for q in (question(table=[dict(id='table_1', cells=['Revenue', '100'])], text=[]),
                  question(query='the')):
            _, details = search(build_index(q, Condition(4, 4)), q.question)
            self.assertTrue(all(r['final_score'] == r['original_score'] for r in details))
            self.assertTrue(all(r['header_auxiliary_score'] == r['context_auxiliary_score'] == 0 for r in details))

    def test_text_has_no_table_boost(self):
        q = question()
        _, details = search(build_index(q, Condition(4, 4)), q.question)
        row = next(r for r in details if r['evidence_id'] == 'text_8')
        self.assertEqual(row['header_auxiliary_score'], 0)
        self.assertEqual(row['context_auxiliary_score'], 0)
        self.assertEqual(row['original_score'], row['final_score'])

    def test_raw_evidence_preservation_and_independence(self):
        q = question()
        before = q.model_dump()
        index = build_index(q, Condition(4, 4))
        hits, _ = search(index, q.question)
        original = {e.evidence_id: e for e in baseline.original_evidence(q)}
        for h in hits:
            self.assertEqual(h.evidence, original[h.evidence.evidence_id])
        index.year_index.base.documents[0].evidence.raw_content.append('copy only')
        self.assertEqual(q.model_dump(), before)

    def test_stable_ties_positive_only_and_label_free(self):
        q = question(query='same', table=[dict(id='table_8', cells=['same']),
            dict(id='table_1', cells=['same']), dict(id='table_9', cells=['other'])], text=[])
        index = build_index(q, Condition(4, 4))
        hits, details = search(index, q.question)
        self.assertEqual([h.evidence.evidence_id for h in hits], ['table_8', 'table_1'])
        self.assertEqual(search(index, q.question), (hits, details))
        with self.assertRaises(TypeError):
            build_index(q, Condition(0, 0), gold_inds=['table_1'])

    def test_topk_reuse_and_measurement_count(self):
        q, grid = question(), (Condition(2, 2),)
        with patch.object(runner, 'search', wraps=search) as called:
            runs = runner.generate_rankings([q], grid, warmups=1, repeats=10)
            self.assertEqual(called.call_count, 12)
            records, _, errors = runner.evaluate([q], runs,
                {q.qid: dict(qid=q.qid, type='single', gold_inds=['table_12'])}, TokenCounter('off'))
            self.assertEqual(called.call_count, 12)
        self.assertFalse(errors)
        self.assertEqual([r['top_k'] for r in records], [5, 10, 15])
        self.assertTrue(all(r['ranking'] == records[0]['ranking'] for r in records))
        self.assertTrue(all(len(r['efficiency']['timing_samples']) == 10 for r in records))

    def test_summary_metrics_cohort_and_no_eligible_null(self):
        grid = conditions()
        q = question()
        records, _, _ = records_for(q, grid)
        self.assertEqual(len(records), 108)
        summary = runner.summarize(records, grid)
        self.assertEqual(len(summary), 648)
        self.assertTrue(baseline.build_index(q, 'H1', algorithm='S3').header_info['applied'])
        for row in summary:
            self.assertEqual(row['valid_question_count'], 0 if row['group'] in ('multi', 'text') else 1)
            if row['valid_question_count']:
                self.assertEqual(row['recall'], 1)
                self.assertEqual(row['all_evidence_hit'], 1)
                record = next(r for r in records if r['condition_id'] == row['condition_id'] and r['top_k'] == row['top_k'])
                key = 'table' if row['group'] == 'table' else 'all'
                self.assertEqual(row['precision'], record['metrics'][key]['precision'])
                self.assertEqual(row['mrr'], record['metrics'][key]['reciprocal_rank'])
        q = question(table=[dict(id='table_1', cells=['Revenue', '100'])])
        records, _, _ = records_for(q, grid)
        self.assertFalse(baseline.build_index(q, 'H1', algorithm='S3').header_info['applied'])
        for row in runner.summarize(records, grid):
            if row['group'] == 'header_eligible':
                self.assertEqual(row['valid_question_count'], 0)
                self.assertIsNone(row['recall'])

    def test_invalid_weights_and_scores(self):
        for invalid in (-1, .1, 5, float('nan'), float('inf'), True, '2', None):
            for args in ((invalid, 0), (0, invalid)):
                with self.assertRaises(ValueError):
                    Condition(*args)
        for scores in ((-1, 0, 0), (1, -1, 0), (1, 0, 2), (float('nan'), 0, 0),
                       (1, float('inf'), 0), (1, 0, float('-inf')), (True, 0, 0)):
            with self.assertRaises(ValueError):
                combined_score(*scores, Condition(2, 2))

    def test_output_roundtrip_and_overwrite_guard(self):
        grid = (Condition(2, 2),)
        records, failures, errors = records_for(question(), grid)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            runner.write_results(path, records, failures, errors, {}, grid, {})
            self.assertEqual(len(list(path.iterdir())), 6)
            self.assertEqual(load_jsonl(path/'per_question.jsonl'), records)
            with (path/'summary.csv').open(encoding='utf-8', newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 18)
            before = {p.name: p.read_bytes() for p in path.iterdir()}
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit), patch.object(runner, 'load_jsonl') as read:
                runner.main(['--limit', '2', '--output', str(path), '--tokenizer', 'off'])
            read.assert_not_called()
            self.assertEqual(before, {p.name: p.read_bytes() for p in path.iterdir()})

    def test_first_two_dev_direct_regressions_all_seven_pairs(self):
        questions = [QuestionInput.model_validate(r) for r in load_jsonl(ROOT/'data_processed/dev_questions.jsonl')[:2]]
        grid = tuple(c for c in conditions() if reference_condition(c))
        references = {c.id: c for c in old.conditions()}
        new_runs = runner.generate_rankings(questions, grid, warmups=0, repeats=1)
        old_runs = old_runner.generate_rankings(questions, tuple(references[reference_condition(c)] for c in grid), warmups=0, repeats=1)
        # Both sets of rankings finish before loading labels.
        labels = unique_by_qid(load_jsonl(ROOT/'data_processed/dev_answers.jsonl'))
        records, _, errors = runner.evaluate(questions, new_runs, labels, TokenCounter('off'))
        expected, _, old_errors = old_runner.evaluate(questions, old_runs, labels, TokenCounter('off'))
        self.assertFalse(errors or old_errors)
        result = compare_records(records, expected)
        self.assertEqual(result['checked_records'], 42)
        self.assertTrue(result['retrieval_exact_match'], result)
        self.assertEqual(result['max_score_difference'], 0)
        self.assertEqual(result['mismatch_count'], 0)
        self.assertFalse(result['compatible_match'])  # Real tokenizer was not measured.
        self.assertEqual(result['token_unchecked_records'], 42)

    def test_saved_comparison_tolerance_and_strict_fields(self):
        records, _, _ = records_for(question(), (Condition(0, 0),))
        expected = copy.deepcopy(records)
        for r in expected:
            r['condition_id'] = 'R1-H0-B1Y1'
            r['efficiency']['returned_tokens'] = 10
        for r in records:
            r['efficiency']['returned_tokens'] = 10
        self.assertTrue(compare_records(records, expected)['exact_match'])
        changed = copy.deepcopy(records)
        changed[0]['ranking'][0]['score'] += 1e-14
        result = compare_records(changed, expected)
        self.assertFalse(result['exact_match'])
        self.assertTrue(result['compatible_match'])
        for field in ('score', 'rank', 'raw', 'missing', 'metrics', 'tokens'):
            changed = copy.deepcopy(records)
            if field == 'score':
                changed[0]['ranking'][0]['score'] += 1e-5
            elif field == 'rank':
                changed[0]['ranking'].reverse()
            elif field == 'raw':
                changed[0]['ranking'][0]['evidence']['raw_content'] = 'modified'
            elif field == 'missing':
                changed[0]['missing_gold_ids'] = ['table_99']
            elif field == 'metrics':
                changed[0]['metrics']['all']['recall'] = -.1
            else:
                changed[0]['efficiency']['returned_tokens'] += 1
            self.assertFalse(compare_records(changed, expected)['compatible_match'], field)
        self.assertFalse(compare_records(records, [])['compatible_match'])
        with self.assertRaises(ValueError):
            compare_records(records, [*expected, expected[0]])

    def test_reference_unavailable_and_smoke_rejected(self):
        self.assertEqual(compare_saved([], None, {})['status'], 'unavailable')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.assertEqual(compare_saved([], path, {})['status'], 'unavailable')
            (path/'experiment_config.json').write_text(json.dumps(dict(limit=2)), encoding='utf-8')
            self.assertEqual(compare_saved([], path, {})['status'], 'invalid_reference')

    def test_tokenizer_off_and_bad_fingerprint(self):
        counter = runner.token_counter('off')
        self.assertIsNone(counter.count('[]')[0])
        self.assertEqual(counter.info['verification'], 'unavailable')
        fake = TokenCounter('off')
        fake.tokenizer = object()
        fake.info.update(tokenizer_sha256='wrong', resolved_revision=runner.TOKENIZER_REVISION)
        with patch.object(runner, 'TokenCounter', return_value=fake):
            result = runner.token_counter('cache')
        self.assertIsNone(result.tokenizer)
        self.assertEqual(result.info['verification'], 'mismatch')

    def test_saved_formal_provenance_and_token_comparison(self):
        records, _, _ = records_for(question(), (Condition(0, 0),))
        for row in records:
            row['efficiency']['returned_tokens'] = 10
        expected = []
        for condition in old.conditions():
            for record in records:
                row = copy.deepcopy(record)
                row['condition_id'] = condition.id
                expected.append(row)
        config = dict(available_question_count=1, data_sha256={'synthetic': 'hash'},
                      parameters=dict(k1=1.5, b=.75, alpha=.5, beta=.5),
                      tokenizer=dict(id='synthetic', resolved_revision='revision', tokenizer_sha256='hash'))
        old_config = dict(config, limit=None, condition_count=45, question_count=1, evaluation_record_count=135)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path/'experiment_config.json').write_text(json.dumps(old_config), encoding='utf-8')
            (path/'per_question.jsonl').write_text('\n'.join(json.dumps(r) for r in expected), encoding='utf-8')
            self.assertEqual(compare_saved(records, path, config)['status'], 'matched')
            changed = copy.deepcopy(config)
            changed['data_sha256'] = {}
            self.assertEqual(compare_saved(records, path, changed)['status'], 'mismatch')
            changed = copy.deepcopy(config)
            changed['tokenizer']['tokenizer_sha256'] = None
            self.assertEqual(compare_saved(records, path, changed)['status'], 'partial')

    def test_runner_label_hash_and_parse_after_all_rankings(self):
        q = question()
        finished = False
        real_generate = runner.generate_rankings
        real_read_bytes = Path.read_bytes
        real_load = runner.load_jsonl

        def generate(*args, **kwargs):
            nonlocal finished
            runs = real_generate(*args, warmups=0, repeats=1)
            finished = True
            return runs

        def read_bytes(path):
            if path.name == 'dev_answers.jsonl':
                self.assertTrue(finished)
            return real_read_bytes(path)

        def load(path):
            if path.name == 'dev_answers.jsonl':
                self.assertTrue(finished)
            return real_load(path)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'data_processed').mkdir()
            (root/'data_processed/dev_questions.jsonl').write_text(q.model_dump_json(), encoding='utf-8')
            (root/'data_processed/dev_answers.jsonl').write_text(json.dumps(
                dict(qid=q.qid, type='single', gold_inds=['table_12'])), encoding='utf-8')
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'generate_rankings', side_effect=generate), \
                    patch.object(runner, 'load_jsonl', side_effect=load), patch.object(Path, 'read_bytes', read_bytes):
                self.assertEqual(runner.main(['--limit', '1', '--tokenizer', 'off', '--output', str(root/'output')]), 0)
            self.assertTrue(finished)

    def test_header_cohort_matches_original_for_mixed_questions(self):
        questions = [question(qid='eligible'), question(qid='width_mismatch', table=[
            dict(id='table_7', cells=['Year', '2023', '2024']), dict(id='table_12', cells=['Revenue', '100'])]),
            question(qid='no_header', table=[dict(id='table_12', cells=['Revenue', '100'])])]
        grid = (Condition(0, 0), Condition(4, 4))
        runs = runner.generate_rankings(questions, grid, warmups=0, repeats=1)
        labels = {q.qid: dict(qid=q.qid, type='single', gold_inds=['table_12']) for q in questions}
        records, _, errors = runner.evaluate(questions, runs, labels, TokenCounter('off'))
        self.assertFalse(errors)
        expected = {q.qid for q in questions if baseline.build_index(q, 'H1', algorithm='S3').header_info['applied']}
        self.assertEqual(expected, {'eligible'})
        for condition in grid:
            actual = {r['qid'] for r in records if r['condition_id'] == condition.id and r['header_info']['applied']}
            self.assertEqual(actual, expected)
        self.assertTrue(all(r['valid_question_count'] == 1 for r in runner.summarize(records, grid)
                            if r['group'] == 'header_eligible'))


if __name__ == '__main__':
    unittest.main()
