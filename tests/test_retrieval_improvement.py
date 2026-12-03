"""Offline synthetic tests for the independent improvement experiments."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents.schemas import QuestionInput
from experiments.retrieval import retrieval_methods as baseline
from experiments.retrieval_improvement.retrieval_methods import (
    Condition, component_scores, conditions, fuse_score, build_index, search,
)
from experiments.retrieval_improvement.additional_information import (
    context_content_tokens, detect_general_header, overlap_ratio, select_context, valid_tokens,
    _header_cell_kind, _numeric_cell,
)
from experiments.retrieval_improvement.run_experiment import (
    TokenCounter, compare_baseline, evaluate, generate_rankings, summarize, write_results,
)


def question(query="revenue 2023", table=None, text=None):
    return QuestionInput.model_validate(dict(
        qid="synthetic", question=query,
        table=table if table is not None else [
            {"id": "table_7", "cells": ["Year", "2023", "2024"]},
            {"id": "table_12", "cells": ["Revenue", "100", "120"]},
        ],
        text=text if text is not None else [
            {"id": "text_8", "part": "pre", "sent": "revenue 2023 revenue 2023"},
        ]))


class ImprovementTests(unittest.TestCase):
    def test_condition_grid_and_invalid_combinations(self):
        grid = conditions()
        self.assertEqual(len(grid), 45)
        self.assertEqual(len({c.id for c in grid}), 45)
        self.assertEqual(sum(c.method == "M2" for c in grid), 18)
        for args in (("R5",), ("R0",), ("R2",)):
            with self.assertRaises(ValueError):
                Condition(*args)

    def test_r0_matches_baseline_scores_and_order_exactly(self):
        q = question()
        index = baseline.build_index(q, "H1", algorithm="S3")
        rows = component_scores(index, q.question, Condition("R0", "H1"))
        ranked = sorted((r for r in rows if r["original_score"] > 0), key=lambda r: -r["original_score"])
        expected = baseline.rank(index, q.question, "S3")
        self.assertEqual([(r["evidence_id"], r["original_score"]) for r in ranked],
                         [(h.evidence.evidence_id, h.score) for h in expected])

    def test_r1_independent_bigram_and_year_components(self):
        q = question()
        for header in ("H0", "H1"):
            index = baseline.build_index(q, header, algorithm="S3")
            for use_bigram, use_year in ((False, False), (True, False), (False, True), (True, True)):
                condition = Condition("R1", header, use_bigram, use_year)
                rows = component_scores(index, q.question, condition)
                expected = baseline.rank(index, q.question, "S3", baseline.Settings(
                    alpha=.5 if use_bigram else 0, beta=.5 if use_year else 0))
                ranked = sorted((r for r in rows if r["original_score"] > 0), key=lambda r: -r["original_score"])
                self.assertEqual([(r["evidence_id"], r["original_score"]) for r in ranked],
                                 [(h.evidence.evidence_id, h.score) for h in expected])
                if not use_bigram:
                    self.assertTrue(all(r["bigram_score"] == 0 for r in rows))
                if not use_year:
                    self.assertTrue(all(r["year_boost_score"] == 0 for r in rows))

    def test_fusion_formulas_and_threshold_boundary(self):
        self.assertEqual(fuse_score(2, .5, 10, "M1", 2), (3, .2))
        self.assertEqual(fuse_score(2, .5, 10, "M2", 2, .1), (3, .2))
        self.assertEqual(fuse_score(2, .5, 10, "M2", 2, .3), (2, .2))
        self.assertEqual(fuse_score(3, .5, 10, "M2", 2, .3), (4, .3))
        self.assertEqual(fuse_score(2, .5, 10, "M3", 2), (2.2, .2))

    def test_zero_scores_and_zero_maximum(self):
        self.assertEqual(fuse_score(0, 1, 0, "M1", .5), (.5, 0))
        self.assertEqual(fuse_score(0, 1, 0, "M2", .5, .1), (0, 0))
        self.assertEqual(fuse_score(0, 1, 0, "M3", .5), (0, 0))
        self.assertEqual(fuse_score(0, 1, 4, "M3", .5), (0, 0))

    def test_auxiliary_tokens_preserve_financial_and_numeric_terms(self):
        tokens = valid_tokens("what is the net profit margin revenue growth average total difference million 2023 -20 5% $")
        self.assertTrue({"net", "profit", "margin", "revenue", "growth", "average", "total", "difference", "million", "2023", "-20", "5%"} <= tokens)
        self.assertFalse({"what", "is", "the", "$"} & tokens)
        self.assertEqual(overlap_ratio(frozenset(), tokens), 0)
        self.assertEqual(overlap_ratio(frozenset(("revenue", "profit")), frozenset(("revenue",))), .5)

    def test_r2_exact_original_header_scope_and_year_ratio(self):
        q = question("2023 2025")
        index = build_index(q, Condition("R2", method="M1", weight=1))
        _, rows = search(index, q.question)
        row = next(r for r in rows if r["evidence_id"] == "table_12")
        self.assertEqual(row["header_auxiliary_score"], .5)
        self.assertEqual(index.header_info["linked_ids"], ["table_12"])
        q.table[0].cells = ["", "Revenue", "Cost"]
        index = build_index(q, Condition("R2", method="M1", weight=1))
        self.assertFalse(index.header_info["detected"])
        self.assertEqual(index.auxiliary, {})

    def test_original_bm25_statistics_unchanged_in_r2_r3_r4(self):
        q = question()
        original = baseline.build_index(q, "H0", algorithm="S3")
        expected = component_scores(original, q.question, Condition("R1"))
        for experiment in ("R2", "R3", "R4"):
            index = build_index(q, Condition(experiment, method="M1", weight=1))
            self.assertEqual(index.base, original)
            _, rows = search(index, q.question)
            self.assertEqual([r["bm25_score"] for r in rows], [r["bm25_score"] for r in expected])
            self.assertEqual([r["original_score"] for r in rows], [r["original_score"] for r in expected])

    def test_general_header_supported_forms_including_two_columns(self):
        for cells in (["", "Revenue"], ["Year", "2023"], ["", "December 31, 2023"],
                      ["", "12/31/2023"], ["", "Revenue (millions)"], ["", "Revenue 2023"],
                      ["", "$"], ["Year", "2023", "2024"]):
            q = question(table=[{"id": "table_8", "cells": cells},
                                {"id": "table_19", "cells": ["item", *(["100"]*(len(cells)-1))]}])
            result = detect_general_header(q)
            with self.subTest(cells=cells):
                self.assertTrue(result["detected"])
                self.assertEqual(result["linked_ids"], ["table_19"])

    def test_false_and_ambiguous_headers_and_width_mismatches(self):
        for cells in (["Revenue", "100"], ["2023", "2024"], ["", "Item 12"], ["single"]):
            result = detect_general_header(question(table=[{"id": "table_0", "cells": cells},
                                                         {"id": "table_3", "cells": ["cost", "50"]}]))
            self.assertFalse(result["detected"])
            self.assertTrue(result["reason"])
        q = question(table=[{"id": "table_2", "cells": ["", "Revenue"]},
                            {"id": "table_6", "cells": ["item", "100", "200"]}])
        result = detect_general_header(q)
        self.assertEqual(result["reason"], "no_equal_width_numeric_data_row")
        self.assertEqual(result["excluded_rows"][0]["reason"], "column_count_mismatch")
        q.table.append(type(q.table[0])(id="table_9", cells=["item", "100"]))
        self.assertEqual(detect_general_header(q)["linked_ids"], ["table_9"])

    def test_r3_year_range_and_grouped_amounts(self):
        for cell in ("1900", "2023", "2100"):
            self.assertEqual(_header_cell_kind(cell), "year")
        for cell in ("1000", "1899", "2101", "9999", "2,023", "Revenue 3000", "FY3000"):
            self.assertIsNone(_header_cell_kind(cell), cell)

    def test_r3_year_structure_requires_corroboration(self):
        accepted = (["Year", "2023"], ["Fiscal year", "2023", "2024"],
                    ["", "2023", "2022"], ["(millions)", "2022", "2024"])
        rejected = (["Metric", "2023"], ["Revenue", "2023", "2024"], ["", "2023"],
                    ["", "2023", "2023"], ["", "1900", "2100"], ["", "2023", "Revenue"])
        for cells in (*accepted, *rejected):
            q = question(table=[{"id": "table_7", "cells": cells},
                                {"id": "table_9", "cells": ["item", *(["100"]*(len(cells)-1))]}])
            result = detect_general_header(q)
            self.assertEqual(result["detected"], cells in accepted, cells)
            if cells in rejected:
                self.assertEqual(result["reason"], "ambiguous_year_header_structure")

    def test_leading_decimal_numeric_cells_and_header_confirmation(self):
        for cell in (".455", "-.455", "−.455", "(.455)", "$ .455", ".455%", "100", "$ 1,234.50"):
            self.assertTrue(_numeric_cell(cell), cell)
        for cell in (".", "-.", ".abc", "Revenue .455", "..455"):
            self.assertFalse(_numeric_cell(cell), cell)
        q = question(table=[{"id": "table_3", "cells": ["", "Margin"]},
                            {"id": "table_8", "cells": ["item", ".455"]}])
        self.assertEqual(detect_general_header(q)["linked_ids"], ["table_8"])

    def test_r3_changes_do_not_restrict_r2_year_policy(self):
        q = question(table=[{"id": "table_3", "cells": ["", "1000", "1001"]},
                            {"id": "table_8", "cells": ["item", ".455", "100"]}])
        self.assertTrue(build_index(q, Condition("R2", method="M1", weight=1)).header_info["detected"])
        self.assertFalse(build_index(q, Condition("R3", method="M1", weight=1)).header_info["detected"])

    def test_context_normal_selection_pre_priority_and_global_maximum(self):
        q = question(text=[
            {"id": "text_99", "part": "post", "sent": "Revenue is shown below."},
            {"id": "text_50", "part": "pre", "sent": "Revenue is in the following table."},
            {"id": "text_2", "part": "pre", "sent": "Revenue is summarized below."},
            {"id": "text_1", "part": "post", "sent": "Revenue is presented below."},
        ])
        result = select_context(q)
        self.assertEqual(result["selected_ids"], ["text_2", "text_50"])
        self.assertEqual([r["evidence_id"] for r in result["candidates"]], ["text_2", "text_50", "text_99", "text_1"])
        self.assertTrue(all(r["reason"] == "selection_limit_reached" for r in result["candidates"][2:]))
        self.assertEqual(result["proximity_claim"], "structural_order_only")
        self.assertEqual(select_context(q), result)

    def test_context_fills_remaining_slot_from_post_forward(self):
        q = question(text=[
            {"id": "text_10", "part": "post", "sent": "Revenue is in the table above."},
            {"id": "text_30", "part": "post", "sent": "Revenue is shown below."},
            {"id": "text_20", "part": "pre", "sent": "Revenue is in the table below."},
        ])
        self.assertEqual(select_context(q)["selected_ids"], ["text_20", "text_10"])

    def test_context_excludes_unrelated_markers_and_function_words(self):
        q = question(text=[
            {"id": "text_1", "part": "pre", "sent": "Revenue increased."},
            {"id": "text_2", "part": "pre", "sent": "The following table describes aircraft."},
        ])
        result = select_context(q)
        self.assertFalse(result["applied"])
        self.assertEqual({r["reason"] for r in result["candidates"]}, {"no_explicit_table_reference", "no_shared_content_tokens"})
        q = question(table=[{"id": "table_0", "cells": ["the following table", "is below"]}],
                     text=[{"id": "text_1", "part": "pre", "sent": "The following table is below."}])
        self.assertEqual(select_context(q)["selected_ids"], [])
        self.assertEqual(context_content_tokens("the following table is below"), frozenset())

    def test_context_absence_and_empty_tables_zero_auxiliary(self):
        for q in (question(text=[]), question(), question(table=[])):
            for method in ("M1", "M2", "M3"):
                condition = Condition("R4", method=method, weight=1, tau=.1 if method == "M2" else None)
                index = build_index(q, condition)
                self.assertFalse(index.context_info["applied"])
                self.assertTrue(index.context_info["reason"])
                _, rows = search(index, q.question)
                self.assertTrue(all(r["context_auxiliary_score"] == 0 and r["final_score"] == r["original_score"] for r in rows))

    def test_context_ratio_table_only_and_original_evidence_unchanged(self):
        q = question("revenue margin", text=[{"id": "text_7", "part": "pre", "sent": "Revenue is shown below."}])
        before = copy.deepcopy(q.model_dump())
        index = build_index(q, Condition("R4", method="M1", weight=1))
        hits, rows = search(index, q.question)
        self.assertEqual(index.context_info["selected_ids"], ["text_7"])
        for row in rows:
            self.assertEqual(row["context_auxiliary_score"], 0 if row["evidence_id"] == "text_7" else .5)
        original = {e.evidence_id: e for e in baseline.original_evidence(q)}
        for hit in hits:
            self.assertEqual(hit.evidence, original[hit.evidence.evidence_id])
        index.base.documents[0].evidence.raw_content.append("changed copy")
        self.assertEqual(q.model_dump(), before)

    def test_zero_original_row_enters_only_m1_and_zero_final_excluded(self):
        q = question("revenue", table=[{"id": "table_2", "cells": ["", "Revenue"]},
                                       {"id": "table_5", "cells": ["item", "100"]}], text=[])
        for method in ("M1", "M2", "M3"):
            index = build_index(q, Condition("R3", method=method, weight=1, tau=.1 if method == "M2" else None))
            hits, details = search(index, q.question)
            row = next(r for r in details if r["evidence_id"] == "table_5")
            self.assertEqual(row["original_score"], 0)
            self.assertEqual(row["header_auxiliary_score"], 1)
            self.assertEqual("table_5" in [h.evidence.evidence_id for h in hits], method == "M1")

    def test_deterministic_ties_and_label_free_interface(self):
        q = question("same", table=[{"id": "table_8", "cells": ["same"]}, {"id": "table_1", "cells": ["same"]}], text=[])
        condition = Condition("R4", method="M1", weight=1)
        index = build_index(q, condition)
        hits, details = search(index, q.question)
        self.assertEqual([h.evidence.evidence_id for h in hits], ["table_8", "table_1"])
        self.assertEqual(search(index, q.question), (hits, details))
        with self.assertRaises(TypeError):
            build_index(q, condition, gold_inds=["table_1"])

    def test_topk_reuses_rankings_and_output_roundtrip(self):
        q = question()
        grid = (Condition("R0", "H1"), Condition("R4", method="M1", weight=1))
        from experiments.retrieval_improvement import run_experiment as runner
        with patch.object(runner, "search", wraps=search) as called:
            runs = generate_rankings([q], grid, warmups=0, repeats=1)
            self.assertEqual(called.call_count, 4)  # 2 baseline ranks + 2 measurement ranks
            records, failures, errors = evaluate([q], runs,
                {q.qid: dict(qid=q.qid, type="single", gold_inds=["table_12"])}, TokenCounter("off"))
            self.assertEqual(called.call_count, 4)
        self.assertEqual(len(records), 6)
        self.assertEqual(errors, [])
        self.assertEqual(len(summarize(records, grid)), 36)
        with tempfile.TemporaryDirectory() as directory:
            write_results(Path(directory), records, failures, errors, {}, grid, {})
            restored = [json.loads(line) for line in (Path(directory)/"per_question.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(restored, records)

    def test_invalid_gold_excluded_and_token_unavailability_explicit(self):
        q = question()
        grid = (Condition("R0", "H1"),)
        runs = generate_rankings([q], grid, warmups=0, repeats=1)
        records, failures, errors = evaluate([q], runs, {q.qid: dict(qid=q.qid, type="single", gold_inds=[])}, TokenCounter("off"))
        self.assertEqual(len(errors), 1)
        self.assertFalse(failures)
        self.assertTrue(all(r["metrics"] is None and r["efficiency"]["returned_tokens"] is None and r["efficiency"]["token_error"] for r in records))

    def test_existing_dev_subset_reproduces_saved_baseline(self):
        from experiments.retrieval.run_experiment import ROOT, load_jsonl, unique_by_qid
        questions = [QuestionInput.model_validate(r) for r in load_jsonl(ROOT/"data_processed/dev_questions.jsonl")[:2]]
        runs = generate_rankings(questions, (Condition("R0", "H1"),), warmups=0, repeats=1)
        labels = unique_by_qid(load_jsonl(ROOT/"data_processed/dev_answers.jsonl"))
        records, _, errors = evaluate(questions, runs, labels, TokenCounter("off"))
        self.assertFalse(errors)
        result = compare_baseline(records, ROOT/"results/retrieval/v1_baseline/per_question.jsonl")
        self.assertTrue(result["compatible_match"], result)
        self.assertLessEqual(result["max_score_difference"], 1e-12)
        self.assertEqual(result["checked_records"], len(questions)*3)

    def test_baseline_tolerance_does_not_hide_rank_metric_or_large_score_changes(self):
        q = question()
        grid = (Condition("R0", "H1"),)
        runs = generate_rankings([q], grid, warmups=0, repeats=1)
        records, _, _ = evaluate([q], runs,
            {q.qid: dict(qid=q.qid, type="single", gold_inds=["table_12"])}, TokenCounter("off"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"baseline.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            self.assertTrue(compare_baseline(records, path)["exact_match"])
            small = copy.deepcopy(records)
            small[0]["ranking"][0]["score"] += 1e-14
            result = compare_baseline(small, path)
            self.assertFalse(result["exact_match"])
            self.assertTrue(result["compatible_match"])
            for field in ("score", "rank", "metrics"):
                changed = copy.deepcopy(records)
                if field == "score":
                    changed[0]["ranking"][0]["score"] += 1e-6
                elif field == "rank":
                    changed[0]["ranking"][0]["rank"] = 99
                else:
                    changed[0]["metrics"]["all"]["recall"] = -1
                self.assertFalse(compare_baseline(changed, path)["compatible_match"])


if __name__ == "__main__":
    unittest.main()
