"""CPU-only structural tests; never read answer files or evaluation labels."""

import copy
import json
from pathlib import Path
import unittest

from pydantic import ValidationError

from agents.schemas import (
    AgentResult, CalculationPlan, Evidence, ExecutionMetrics, QuestionInput,
)


def question():
    return {
        "qid": "sample",
        "question": "What changed?",
        "text": [
            {"id": "text_2", "part": "pre", "sent": "  $ 1,200 (million) —  "},
            {"id": "text_9", "part": "post", "sent": "20% in 2014."},
        ],
        "table": [{"id": "table_4", "cells": ["2014", "$ 1,200", "—", ""]}],
    }


def plan():
    return {"steps": [
        {"step_id": "first", "operator": "example_add", "operands": [
            {"kind": "document", "value": 1200, "evidence_id": "table_4"},
            {"kind": "document", "value": 20.5, "evidence_id": "text_9"},
        ]},
        {"step_id": "second", "operator": "example_scale", "operands": [
            {"kind": "result", "step_id": "first"},
            {"kind": "constant", "value": 100},
        ]},
        {"step_id": "third", "operator": "example_combine", "operands": [
            {"kind": "result", "step_id": "first"},
            {"kind": "result", "step_id": "second"},
        ]},
    ]}


def metrics():
    return dict(total_latency=3.0, llm_latency=2.0, tool_latency=0.5,
                validation_latency=0.1, llm_calls=2, tool_calls=1,
                input_tokens=80, output_tokens=20, peak_vram=None,
                max_context_length=100, repair_count=1)


class SchemaTests(unittest.TestCase):
    def assert_invalid(self, model, payload):
        with self.assertRaises(ValidationError):
            model.model_validate(payload)
        with self.assertRaises(ValidationError):
            model.model_validate_json(json.dumps(payload))

    def test_question_preserves_noncontinuous_ids_headerless_rows_and_raw_content(self):
        payload = question()
        original = copy.deepcopy(payload)
        parsed = QuestionInput.model_validate(payload)
        self.assertEqual(parsed.model_dump(), original)
        self.assertEqual(payload, original)
        payload["table"][0]["id"] = "table_0"
        self.assertEqual(QuestionInput.model_validate(payload).table[0].cells[0], "2014")

    def test_question_required_fields(self):
        for key in question():
            payload = question()
            del payload[key]
            with self.subTest(key=key):
                self.assert_invalid(QuestionInput, payload)
        for section, keys in (("text", ("id", "part", "sent")),
                              ("table", ("id", "cells"))):
            for key in keys:
                payload = question()
                del payload[section][0][key]
                self.assert_invalid(QuestionInput, payload)

    def test_extra_fields_and_evaluation_information_rejected(self):
        for key in ("answer", "type", "gold_inds", "program", "exe_ans", "unknown"):
            for section in (None, "text", "table"):
                payload = question()
                target = payload if section is None else payload[section][0]
                target[key] = "forbidden"
                self.assert_invalid(QuestionInput, payload)

    def test_question_types_are_strict(self):
        for key, value in (("qid", 1), ("question", None), ("text", {}), ("table", "row")):
            payload = question()
            payload[key] = value
            self.assert_invalid(QuestionInput, payload)
        for section, key, value in (("text", "part", "other"),
                                    ("text", "sent", 12), ("table", "cells", [12])):
            payload = question()
            payload[section][0][key] = value
            self.assert_invalid(QuestionInput, payload)

    def test_duplicate_evidence_ids_within_and_across_sources(self):
        for section in ("text", "table"):
            payload = question()
            payload[section].append(copy.deepcopy(payload[section][0]))
            self.assert_invalid(QuestionInput, payload)
        payload = question()
        payload["table"][0]["id"] = payload["text"][0]["id"]
        self.assert_invalid(QuestionInput, payload)

    def test_empty_evidence_is_structurally_valid(self):
        self.assertEqual(QuestionInput(qid="x", question="?", text=[], table=[]).text, [])

    def test_existing_question_files_roundtrip_without_changes(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("dev_questions.jsonl", "eval_questions.jsonl"):
            lines = (root / "data_processed" / name).read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines, f"{name} must not be empty")
            for line in lines:
                payload = json.loads(line)
                with self.subTest(file=name, qid=payload["qid"]):
                    self.assertEqual(QuestionInput.model_validate_json(line).model_dump(), payload)

    def test_evidence_preserves_content_and_requires_matching_source(self):
        for source, raw in (("table", [" 1,000 ", "—", ""]), ("text", "  20% 원문  ")):
            value = Evidence(evidence_id="original", source_type=source, raw_content=raw)
            self.assertEqual(value.raw_content, raw)
            self.assertEqual(Evidence.model_validate_json(value.model_dump_json()), value)
        for source, raw in (("table", "row"), ("text", ["sentence"]), ("other", "text"),
                            ("table", [1])):
            self.assert_invalid(Evidence, dict(evidence_id="id", source_type=source, raw_content=raw))

    def test_multistep_plan_and_reused_results(self):
        self.assertEqual(CalculationPlan.model_validate(plan()).model_dump(), plan())

    def test_missing_self_and_forward_references_rejected(self):
        for target in ("missing", "second", "third"):
            payload = plan()
            payload["steps"][1]["operands"][0]["step_id"] = target
            self.assert_invalid(CalculationPlan, payload)
        payload = plan()
        payload["steps"][1]["step_id"] = "first"
        self.assert_invalid(CalculationPlan, payload)

    def test_malformed_operands_rejected(self):
        for operand in (
            12, "#0", {"kind": "unknown", "value": 1},
            {"kind": "document", "value": 1},
            {"kind": "document", "value": "1", "evidence_id": "text_2"},
            {"kind": "constant", "value": 1, "evidence_id": "text_2"},
            {"kind": "result", "step_id": "first", "value": 1},
            {"kind": "constant", "value": True},
            {"kind": "result", "step_id": 0},
        ):
            payload = plan()
            payload["steps"][1]["operands"][0] = operand
            self.assert_invalid(CalculationPlan, payload)

    def test_empty_plans_operands_and_code_fields_rejected(self):
        self.assert_invalid(CalculationPlan, {"steps": []})
        payload = plan()
        payload["steps"][0]["operands"] = []
        self.assert_invalid(CalculationPlan, payload)
        for operator in ("", "a + b", "__import__('os')", "os.system"):
            payload = plan()
            payload["steps"][0]["operator"] = operator
            self.assert_invalid(CalculationPlan, payload)
        payload = plan()
        payload["steps"][0]["code"] = "print(1)"
        self.assert_invalid(CalculationPlan, payload)

    def test_operator_and_constant_policies_are_not_implicitly_fixed(self):
        payload = plan()
        payload["steps"][0]["operator"] = "future_operator"
        payload["steps"][1]["operands"][1]["value"] = -123.25
        self.assertEqual(CalculationPlan.model_validate(payload).model_dump(), payload)

    def test_numeric_yes_no_and_p0_results(self):
        for answer in (0, -1, 2.5, "yes", "no"):
            value = AgentResult(status="answered", answer=answer)
            self.assertEqual(value.answer, answer)
            self.assertIsNone(value.unit)
            self.assertEqual(value.evidence_ids, [])
            self.assertIsNone(value.calculation_summary)
        for answer in (None, True, False, "2.5", "YES", ""):
            self.assert_invalid(AgentResult, dict(status="answered", answer=answer))

    def test_statuses_and_null_answers(self):
        for status in ("insufficient_evidence", "failed"):
            value = AgentResult(status=status, answer=None)
            self.assertEqual(value.status, status)
            for answer in (0, "yes"):
                self.assert_invalid(AgentResult, dict(status=status, answer=answer))
        self.assert_invalid(AgentResult, dict(status="unknown", answer=None))
        self.assert_invalid(AgentResult, dict(status="failed"))

    def test_metrics_null_vs_zero_and_cumulative_repair(self):
        value = ExecutionMetrics.model_validate(metrics())
        self.assertIsNone(value.peak_vram)
        payload = metrics()
        payload["peak_vram"] = 0
        self.assertEqual(ExecutionMetrics.model_validate(payload).peak_vram, 0)
        self.assertEqual(value.llm_calls, 2)
        self.assertEqual(value.repair_count, 1)

    def test_all_negative_metrics_and_invalid_counts_rejected(self):
        for key in metrics():
            payload = metrics()
            payload[key] = -1
            self.assert_invalid(ExecutionMetrics, payload)
        for key in ("llm_calls", "tool_calls", "input_tokens", "output_tokens",
                    "max_context_length", "repair_count"):
            for invalid in (True, 1.5, "1", None):
                payload = metrics()
                payload[key] = invalid
                self.assert_invalid(ExecutionMetrics, payload)

    def test_nonfinite_numbers_rejected_everywhere(self):
        for invalid in (float("nan"), float("inf"), -float("inf")):
            self.assert_invalid(AgentResult, dict(status="answered", answer=invalid))
            for key in metrics():
                payload = metrics()
                payload[key] = invalid
                self.assert_invalid(ExecutionMetrics, payload)
            for step, operand in ((0, 0), (1, 1)):
                payload = plan()
                payload["steps"][step]["operands"][operand]["value"] = invalid
                self.assert_invalid(CalculationPlan, payload)

    def test_all_models_json_roundtrip_and_extra_field_rejection(self):
        for model, payload in (
            (QuestionInput, question()), (CalculationPlan, plan()),
            (Evidence, dict(evidence_id="text_2", source_type="text", raw_content="raw")),
            (AgentResult, dict(status="answered", answer="no")),
            (ExecutionMetrics, metrics()),
        ):
            value = model.model_validate(payload)
            self.assertEqual(model.model_validate_json(value.model_dump_json()), value)
            self.assertIsInstance(model.model_json_schema(), dict)
            self.assert_invalid(model, {**payload, "extra": 1})


if __name__ == "__main__":
    unittest.main()
