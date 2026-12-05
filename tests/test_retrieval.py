"""Synthetic offline tests: no evaluation split, network, GPU or Qwen required."""

import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents.schemas import QuestionInput
from experiments.retrieval.evaluation import DataValidationError, score_ids, score_sources, validate_gold
from experiments.retrieval.retrieval_methods import (
    ALGORITHMS, Settings, bigrams, build_index, normalize, original_evidence, rank, tokenize, top_k, years,
)
from experiments.retrieval.run_experiment import (
    TokenCounter, evaluate_rankings, generate_rankings, serialize_evidence, summarize,
    unique_by_qid, write_results, header_eligible_qids,
)


def question(query="revenue 2023", table=None, text=None):
    return QuestionInput.model_validate(dict(qid="synthetic", question=query,
        table=table if table is not None else [
            {"id": "table_7", "cells": ["Year", "2023", "2024"]},
            {"id": "table_11", "cells": [" Revenue ", "$ 1,000", "(125)"]},
        ], text=text if text is not None else [
            {"id": "text_9", "part": "pre", "sent": "  revenue 2023 was 20% — million  "},
        ]))


def label(gold=None):
    return dict(qid="synthetic", type="single", gold_inds=gold if gold is not None else ["table_11"])


class RetrievalTests(unittest.TestCase):
    def test_original_ids_and_content_preserved_under_both_headers(self):
        q = question()
        original = copy.deepcopy(q.model_dump())
        for header in ("H0", "H1"):
            index = build_index(q, header)
            self.assertEqual([d.evidence.evidence_id for d in index.documents], ["table_7", "table_11", "text_9"])
            self.assertEqual(index.documents[1].evidence.raw_content, original["table"][1]["cells"])
            self.assertEqual(index.documents[2].evidence.raw_content, original["text"][0]["sent"])
            index.documents[1].evidence.raw_content.append("copy only")
            self.assertEqual(q.model_dump(), original)

    def test_normalization_and_tokens_preserve_financial_forms(self):
        raw = " Revenue\t$ 1,234,567.50   (25.5%) -12.5 €3 £4 ¥5 −6 2023 billion "
        self.assertEqual(normalize(raw), "revenue $ 1234567.50 (25.5%) -12.5 €3 £4 ¥5 −6 2023 billion")
        self.assertEqual(tokenize(raw), ("revenue", "$", "1234567.50", "(", "25.5%", ")", "-12.5", "€", "3", "£", "4", "¥", "5", "−6", "2023", "billion"))
        self.assertEqual(normalize("12,34 1,234,56"), "12,34 1,234,56")
        self.assertEqual(tokenize("the and in"), ("the", "and", "in"))

    def test_independent_four_digit_year_policy(self):
        self.assertEqual(years("2023 2023 (2024) 2025. 2026, 9999"), {"2023", "2024", "2025", "2026", "9999"})
        self.assertEqual(years("12023 FY2023 2023a 2023.5 -2023 +2023 2023% 1,234.5 2,023 $2023"), set())

    def test_s1_unique_intersection(self):
        q = question("alpha alpha beta", table=[], text=[
            {"id": "text_8", "part": "pre", "sent": "alpha alpha gamma"},
            {"id": "text_3", "part": "post", "sent": "alpha beta beta"},
        ])
        hits = rank(build_index(q), q.question, "S1")
        self.assertEqual([(h.evidence.evidence_id, h.score) for h in hits], [("text_3", 2.0), ("text_8", 1.0)])

    def test_bm25_formula_with_tf_df_and_length(self):
        q = question("alpha alpha", table=[], text=[
            {"id": "text_8", "part": "pre", "sent": "alpha alpha beta"},
            {"id": "text_3", "part": "post", "sent": "beta"},
        ])
        index = build_index(q, algorithm="S2")
        hits = rank(index, q.question, "S2")
        expected = math.log(1 + (2 - 1 + .5) / (1 + .5)) * (2 * 2.5) / (2 + 1.5 * (.25 + .75 * 3 / 2))
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].score, expected)
        self.assertEqual(index.average_length, 2)
        self.assertEqual(index.document_frequency["alpha"], 1)

    def test_s3_bonus_is_unique_bigram_and_year_overlap(self):
        q = question("revenue 2023 revenue 2023", table=[], text=[
            {"id": "text_9", "part": "pre", "sent": "revenue 2023 revenue 2023"},
        ])
        index = build_index(q, algorithm="S3")
        base = rank(build_index(q, algorithm="S2"), q.question, "S2")[0].score
        score = rank(index, q.question, "S3")[0].score
        self.assertEqual(len(bigrams(tokenize(q.question))), 2)
        self.assertAlmostEqual(score - base, .5 * 2 + .5 * 1)
        self.assertAlmostEqual(rank(index, q.question, "S3", Settings(alpha=0, beta=0))[0].score, base)

    def test_ties_follow_table_then_text_input_order_and_zero_is_excluded(self):
        q = question("same", table=[{"id": "table_8", "cells": ["same"]}, {"id": "table_2", "cells": ["same"]}],
                     text=[{"id": "text_1", "part": "post", "sent": "same"}, {"id": "text_0", "part": "pre", "sent": "different"}])
        for algorithm in ALGORITHMS:
            index = build_index(q, algorithm=algorithm)
            hits = rank(index, q.question, algorithm)
            self.assertEqual([h.evidence.evidence_id for h in hits], ["table_8", "table_2", "text_1"])
            self.assertEqual(rank(index, q.question, algorithm), hits)
            self.assertEqual(top_k(hits, 15), hits)
            self.assertEqual(len(top_k(hits, 1)), 1)

    def test_empty_query_targets_and_zero_average_length(self):
        for q in (question("", table=[], text=[]), question(" "),
                  question("hello", table=[{"id": "table_2", "cells": []}], text=[])):
            for algorithm in ALGORITHMS:
                self.assertEqual(rank(build_index(q, algorithm=algorithm), q.question, algorithm), [])

    def test_normal_header_join_candidate_retained_and_never_self_joined(self):
        index = build_index(question(), "H1")
        self.assertEqual(index.header_info, dict(candidate_id="table_7", detected=True, applied=True, joined_row_count=1, joined_ids=["table_11"]))
        self.assertEqual(index.documents[0].search_text, "year | 2023 | 2024")
        self.assertEqual(index.documents[1].search_text, "revenue | 2023: $ 1000 | 2024: (125)")
        self.assertEqual(index.documents[2].search_text, normalize(question().text[0].sent))
        self.assertFalse(build_index(question(), "H0").header_info["applied"])

    def test_headerless_and_mismatched_width_fallback(self):
        for cells in (["Revenue", "100", "125"], ["2022", "2023", "2024"],
                      ["Year", "2023"], ["Year", "FY2023", "2024"], ["Year", "2023", "2023"]):
            q = question(table=[{"id": "table_0", "cells": cells}])
            index = build_index(q, "H1")
            self.assertFalse(index.header_info["detected"])
            self.assertEqual(index.documents[0].search_text, normalize(" | ".join(cells)))
        q = question()
        q.table[1].cells.append("extra")
        index = build_index(q, "H1")
        self.assertTrue(index.header_info["detected"])
        self.assertFalse(index.header_info["applied"])

    def test_accuracy_metrics_and_source_subsets(self):
        self.assertEqual(score_ids(["x", "b", "a"], ["a", "b"]), dict(recall=1, precision=2/3, all_evidence_hit=1, reciprocal_rank=.5))
        self.assertEqual(score_ids([], ["a"]), dict(recall=0, precision=0, all_evidence_hit=0, reciprocal_rank=0))
        self.assertEqual(score_ids(["a"], ["a", "b"])["recall"], .5)
        scores = score_sources(["t", "x"], ["t", "u"], {"t": "table", "x": "text", "u": "table"})
        self.assertEqual(scores["table"]["recall"], .5)
        self.assertIsNone(scores["text"])

    def test_invalid_gold_is_an_error_not_a_score(self):
        for bad in (None, label([]), label(["missing"]), label(["table_11", "table_11"]), label("table_11"), label([1])):
            with self.assertRaises(DataValidationError):
                validate_gold(question(), bad)
        with self.assertRaises(DataValidationError):
            score_ids([], [])
        with self.assertRaises(DataValidationError):
            unique_by_qid([label(), label()])

    def test_labels_cannot_change_retrieval(self):
        q = question()
        runs = generate_rankings([q], Settings(), warmups=0, repeats=1)
        original = [(r["ranking"], r["header_info"]) for r in runs]
        for gold in (["table_11"], ["text_9"]):
            labels = {q.qid: dict(label(gold), program="must not reach search", answer=999999)}
            evaluate_rankings([q], runs, labels, TokenCounter("off"))
            self.assertEqual([(r["ranking"], r["header_info"]) for r in runs], original)
        with self.assertRaises(TypeError):
            build_index(q, gold_inds=["table_11"])

    def test_end_to_end_output_counts_groups_and_null_tokens(self):
        q = question()
        runs = generate_rankings([q], Settings(), warmups=0, repeats=2)
        self.assertEqual(len(runs), 6)
        records, failures, errors = evaluate_rankings([q], runs, {q.qid: label()}, TokenCounter("off"))
        self.assertEqual(len(records), 30)
        self.assertEqual(errors, [])
        summary = summarize(records)
        self.assertEqual(len(summary), 180)
        for record in records:
            self.assertIsNone(record["efficiency"]["returned_tokens"])
            self.assertTrue(record["efficiency"]["token_error"])
            serialized = json.dumps(record["returned_evidence"], ensure_ascii=False, separators=(",", ":"))
            self.assertEqual(record["efficiency"]["returned_characters"], len(serialized))
        for row in summary:
            if row["group"] == "text":
                self.assertEqual(row["valid_question_count"], 0)
                self.assertIsNone(row["recall"])
            if row["group"] == "all":
                self.assertEqual(row["timing_sample_count"], 2)
        with tempfile.TemporaryDirectory() as directory:
            write_results(Path(directory), records, failures, errors, {"synthetic": True})
            parsed = [json.loads(line) for line in (Path(directory) / "per_question.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(parsed, records)
            with (Path(directory) / "summary.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 180)

    def test_invalid_question_excluded_from_aggregates_and_failure_cases(self):
        q = question()
        runs = generate_rankings([q], Settings(), warmups=0, repeats=1)
        records, failures, errors = evaluate_rankings([q], runs, {q.qid: label([])}, TokenCounter("off"))
        self.assertEqual(len(errors), 1)
        self.assertEqual(failures, [])
        self.assertTrue(all(r["metrics"] is None for r in records))
        self.assertTrue(all(s["valid_question_count"] == 0 for s in summarize(records)))

    def test_mrr_is_macro_average(self):
        q = question()
        runs = generate_rankings([q], Settings(), warmups=0, repeats=1)
        records, _, _ = evaluate_rankings([q], runs, {q.qid: label()}, TokenCounter("off"))
        record = records[0]
        other = copy.deepcopy(record)
        record["metrics"]["all"]["reciprocal_rank"] = 1.0
        other["metrics"]["all"]["reciprocal_rank"] = .25
        rows = summarize([record, other])
        match = next(r for r in rows if r["group"] == "all" and r["algorithm"] == record["algorithm"] and r["header"] == record["header"] and r["top_k"] == record["top_k"])
        self.assertEqual(match["mrr"], .625)

    def test_timing_excludes_evaluation_and_tokenization(self):
        with patch("experiments.retrieval.run_experiment.time.perf_counter", side_effect=[10, 12, 15]):
            from experiments.retrieval.run_experiment import timed_ranking
            _, _, measured = timed_ranking(question(), "S1", "H0", Settings())
        self.assertEqual(measured, dict(index_latency=2, search_latency=3, total_latency=5))

    def test_tokenizer_unavailable_has_reason_no_estimate(self):
        with patch.dict("sys.modules", {"huggingface_hub": None}):
            counter = TokenCounter("cache")
        count, error = counter.count("hello")
        self.assertIsNone(count)
        self.assertIn("ModuleNotFoundError", error)

    def test_evidence_serialization_has_no_scores(self):
        q = question()
        hits = rank(build_index(q), q.question, "S1")
        data = json.loads(serialize_evidence(hits))
        self.assertTrue(all(set(item) == {"evidence_id", "source_type", "raw_content"} for item in data))

    def test_no_cross_question_index_statistics(self):
        q = question()
        original = rank(build_index(q, algorithm="S2"), q.question, "S2")
        build_index(question("other", table=[], text=[]))
        self.assertEqual(rank(build_index(q, algorithm="S2"), q.question, "S2"), original)

    def test_only_required_features_are_computed(self):
        from experiments.retrieval import retrieval_methods as methods
        q = question()
        count = len(q.table) + len(q.text)
        for algorithm in ALGORITHMS:
            with patch.object(methods, "Counter", wraps=methods.Counter) as counter, \
                 patch.object(methods, "bigrams", wraps=methods.bigrams) as pairs, \
                 patch.object(methods, "years", wraps=methods.years) as year:
                index = build_index(q, algorithm=algorithm)
                rank(index, q.question, algorithm)
                self.assertEqual(counter.call_count, 0 if algorithm == "S1" else count + 1)
                self.assertEqual(pairs.call_count, count + 1 if algorithm == "S3" else 0)
                self.assertEqual(year.call_count, count + 1 if algorithm == "S3" else 0)
                self.assertEqual(index.average_length is None, algorithm == "S1")
                self.assertEqual(index.document_frequency is None, algorithm == "S1")
                for document in index.documents:
                    self.assertEqual(document.unique_tokens is not None, algorithm == "S1")
                    self.assertEqual(document.frequencies is not None, algorithm != "S1")
                    self.assertEqual(document.bigrams is not None, algorithm == "S3")
                    self.assertEqual(document.years is not None, algorithm == "S3")

    def test_one_normalization_per_document_and_query(self):
        from experiments.retrieval import retrieval_methods as methods
        q = question()
        for algorithm in ALGORITHMS:
            for header in ("H0", "H1"):
                with patch.object(methods, "normalize", wraps=methods.normalize) as normalizer:
                    index = build_index(q, header, algorithm=algorithm)
                    self.assertEqual(normalizer.call_count, len(q.table) + len(q.text))
                    rank(index, q.question, algorithm)
                    self.assertEqual(normalizer.call_count, len(q.table) + len(q.text) + 1)

    def test_s3_uses_raw_year_text_for_documents_and_query(self):
        from experiments.retrieval import retrieval_methods as methods
        q = question("2,023", table=[], text=[{"id": "text_9", "part": "pre", "sent": "2,023"}])
        with patch.object(methods, "years", wraps=methods.years) as year:
            index = build_index(q, algorithm="S3")
            self.assertEqual(index.documents[0].search_text, "2023")
            self.assertEqual(index.documents[0].years, frozenset())
            result = rank(index, q.question, "S3")
            self.assertEqual([call.args[0] for call in year.call_args_list], ["2,023", "2,023"])
        self.assertEqual(result[0].score, rank(build_index(q, algorithm="S2"), q.question, "S2")[0].score)

    def test_index_algorithm_mismatch_rejected(self):
        for algorithm in ALGORITHMS:
            index = build_index(question(), algorithm=algorithm)
            for other in set(ALGORITHMS) - {algorithm}:
                with self.assertRaisesRegex(ValueError, "does not match"):
                    rank(index, "query", other)

    def test_original_evidence_conversion_is_independent_and_ordered(self):
        q = question()
        before = q.model_dump()
        evidence = original_evidence(q)
        self.assertEqual([e.model_dump() for e in evidence], [
            {"evidence_id": "table_7", "source_type": "table", "raw_content": q.table[0].cells},
            {"evidence_id": "table_11", "source_type": "table", "raw_content": q.table[1].cells},
            {"evidence_id": "text_9", "source_type": "text", "raw_content": q.text[0].sent}])
        evidence[0].raw_content.append("changed")
        evidence[2].raw_content = "changed"
        self.assertEqual(q.model_dump(), before)
        self.assertNotEqual(original_evidence(q), evidence)

    def test_evaluation_does_not_rebuild_indexes(self):
        q = question()
        runs = generate_rankings([q], Settings(), warmups=0, repeats=1)
        with patch("experiments.retrieval.run_experiment.build_index", side_effect=AssertionError("index rebuilt")), \
             patch("experiments.retrieval.run_experiment.original_evidence", wraps=original_evidence) as converter:
            records, _, errors = evaluate_rankings([q], runs, {q.qid: label()}, TokenCounter("off"))
            self.assertEqual(len(records), 30)
            self.assertEqual(errors, [])
            self.assertEqual(converter.call_count, 1)

    def test_header_eligible_uses_identical_qid_sets(self):
        q = question()
        other = question(table=[])
        other.qid = "ineligible"
        runs = generate_rankings([q, other], Settings(), warmups=0, repeats=1)
        records, _, _ = evaluate_rankings([q, other], runs,
            {q.qid: label(), other.qid: dict(qid=other.qid, type="multi", gold_inds=["text_9"])}, TokenCounter("off"))
        cohorts = header_eligible_qids(records)
        self.assertTrue(all(ids == {q.qid} for ids in cohorts.values()))
        # Capture the actual records used in summary metric aggregation, not just counts.
        for record in records:
            record["metrics"]["all"]["recall"] = 0.25 if record["qid"] == q.qid else 0.75
        rows = summarize(records)
        for row in rows:
            if row["group"] == "header_eligible":
                self.assertEqual(row["valid_question_count"], 1)
                self.assertEqual(row["recall"], .25)
        for a, k in cohorts:
            sets = [{r["qid"] for r in records if r["algorithm"] == a and r["top_k"] == k
                     and r["header"] == h and r["qid"] in cohorts[a, k] and r["metrics"] is not None}
                    for h in ("H0", "H1")]
            self.assertEqual(sets[0], sets[1])
        # If one side is invalid, exclude that qid from both sides.
        records[0]["metrics"] = None
        self.assertEqual(header_eligible_qids(records)[records[0]["algorithm"], records[0]["top_k"]], set())

    def test_no_header_eligible_questions_produces_null_metrics(self):
        q = question(table=[])
        runs = generate_rankings([q], Settings(), warmups=0, repeats=1)
        records, _, _ = evaluate_rankings([q], runs, {q.qid: label(["text_9"])}, TokenCounter("off"))
        rows = summarize(records)
        self.assertEqual(len(rows), 180)
        for row in rows:
            if row["group"] == "header_eligible":
                self.assertEqual(row["valid_question_count"], 0)
                for key in ("recall", "precision", "all_evidence_hit", "mrr", "total_latency_mean", "mean_returned_tokens"):
                    self.assertIsNone(row[key])


if __name__ == "__main__":
    unittest.main()
