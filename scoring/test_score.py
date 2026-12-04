"""score.py 테스트. 표준 라이브러리 unittest만 쓴다.

  python -m unittest discover -s scoring -v

실제 정답 파일 검사는 data_processed/eval_answers.jsonl이 있을 때만 돈다.
정보 부족 문항이 줄어도(100→92문항) 답할 수 있는 80문항은 같아서 같은 값이 나와야 한다.
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "data_processed", "eval_answers.jsonl")


def g(qid="Q", t="single", exe=None, text="", pct=False):
    return {"qid": qid, "type": t, "answer_type": "number", "exe_ans": exe,
            "answer_text": text, "is_percent": pct}


UNANS = {"qid": "U", "type": "unanswerable", "answer_type": "unanswerable",
         "exe_ans": None, "answer_text": "", "is_percent": False}


class Judge(unittest.TestCase):
    def test_rounded_percent_E009(self):
        e009 = g(exe=0.01577, text="2%", pct=True)
        self.assertEqual(score.judge(e009, "answered", 2), "correct_exact")      # ② 사람 답
        self.assertEqual(score.judge(e009, "answered", 0.02), "correct_exact")   # ② ÷100
        self.assertEqual(score.judge(e009, "answered", 1.58), "correct_tol")     # ① ×100
        self.assertEqual(score.judge(e009, "answered", 0.0158), "correct_tol")   # ①
        self.assertEqual(score.judge(e009, "answered", 1.5), "wrong")            # 반올림 구간 전체는 인정 안 함

    def test_E001_both_values(self):
        e001 = g(exe=6.5, text="6.6")
        self.assertEqual(score.judge(e001, "answered", 6.6), "correct_exact")    # 6.6은 6.5 대비 1.5%
        self.assertEqual(score.judge(e001, "answered", 6.5), "correct_tol")
        self.assertEqual(score.judge(e001, "answered", 6.7), "wrong")

    def test_E087_not_percent(self):
        e087 = g(exe=0.74, text="74", pct=False)
        self.assertEqual(score.judge(e087, "answered", 74), "correct_exact")     # ②
        self.assertEqual(score.judge(e087, "answered", 0.74), "correct_tol")     # ①
        self.assertEqual(score.judge(e087, "answered", 7.4), "wrong")

    def test_no_percent_scaling_unless_flagged(self):
        plain = g(exe=3.0, text="3")
        self.assertEqual(score.judge(plain, "answered", 300), "wrong")
        self.assertEqual(score.judge(plain, "answered", 0.03), "wrong")

    def test_one_percent_boundary(self):
        q = g(exe=100.0, text="")
        self.assertEqual(score.judge(q, "answered", 101.0), "correct_tol")       # 정확히 1%
        self.assertEqual(score.judge(q, "answered", 99.0), "correct_tol")
        self.assertEqual(score.judge(q, "answered", 101.01), "wrong")

    def test_empty_human_answer_uses_tolerance_only(self):
        q = g(exe=59.5, text="")                                                 # E020 형태
        self.assertEqual(score.judge(q, "answered", 59.5), "correct_tol")
        self.assertEqual(score.judge(q, "answered", 60), "correct_tol")          # 0.8%
        self.assertEqual(score.judge(q, "answered", 61), "wrong")

    def test_exe_zero(self):
        q = g(exe=0.0, text="0")
        self.assertEqual(score.judge(q, "answered", 0), "correct_tol")
        self.assertEqual(score.judge(q, "answered", 0.001), "wrong")

    def test_human_answer_formats(self):
        self.assertEqual(score.parse_human("$ 129.60"), 129.6)
        self.assertEqual(score.parse_human("-10%"), -10.0)
        self.assertEqual(score.parse_human("10,626"), 10626.0)
        self.assertEqual(score.parse_human(""), None)
        self.assertEqual(score.parse_human("n/a"), None)
        neg = g(exe=-0.1, text="-10%", pct=True)
        self.assertEqual(score.judge(neg, "answered", -10), "correct_tol")
        self.assertEqual(score.judge(neg, "answered", 10), "wrong")              # 부호가 다르면 오답

    def test_unanswerable(self):
        self.assertEqual(score.judge(UNANS, "insufficient_evidence", None), "correct_refuse")
        self.assertEqual(score.judge(UNANS, "answered", 3.0), "wrong")           # 숫자를 답하면 오답
        self.assertEqual(score.judge(UNANS, "failed", None), "failed")

    def test_answerable_refused_and_failed(self):
        q = g(exe=5.0, text="5")
        self.assertEqual(score.judge(q, "insufficient_evidence", None), "false_refusal")
        self.assertEqual(score.judge(q, "failed", None), "failed")

    def test_bad_answer_values(self):
        q = g(exe=1.0, text="1")
        self.assertEqual(score.judge(q, "answered", True), "wrong")              # bool은 숫자가 아님
        self.assertEqual(score.judge(q, "answered", "1"), "wrong")
        self.assertEqual(score.judge(q, "answered", None), "wrong")
        self.assertEqual(score.judge(q, "answered", float("nan")), "wrong")
        self.assertEqual(score.judge(q, "answered", float("inf")), "wrong")
        self.assertEqual(score.judge(q, "bogus", 1), "failed")                   # 규격 밖 status


class Summary(unittest.TestCase):
    def setUp(self):
        self.golds = {
            "A": g("A", "single", 5.0, "5"),
            "B": g("B", "multi", 0.01577, "2%", True),
            "C": g("C", "multi", 7.0, "7"),
            "D": g("D", "single", 9.0, "9"),
            "U1": dict(UNANS, qid="U1"),
            "U2": dict(UNANS, qid="U2"),
        }

    def test_counts(self):
        res = {
            "A": ("answered", 5.0),                 # ①
            "B": ("answered", 2),                   # ② 만
            "C": ("insufficient_evidence", None),   # 오거절
            "D": ("failed", None),                  # failed (오거절 아님)
            "U1": ("insufficient_evidence", None),  # 거부 정답
            "U2": ("answered", 1.0),                # 정보 부족인데 답함
        }
        s, _ = score.score(self.golds, res, strict=True)
        self.assertEqual((s["n_total"], s["n_answerable"], s["n_unanswerable"]), (6, 4, 2))
        self.assertEqual(s["answerable"]["correct"], 2)
        self.assertEqual(s["answerable"]["correct_by_exact_match_only"], 1)
        self.assertEqual(s["false_refusal"]["count"], 1)
        self.assertEqual(s["false_refusal"]["rate"], 0.25)                       # failed는 분자에 안 들어감
        self.assertEqual(s["failed"]["total"], 1)
        self.assertEqual(s["unanswerable"]["correct"], 1)
        self.assertEqual(s["unanswerable"]["answered_instead"], 1)
        self.assertAlmostEqual(s["accuracy_overall"], 3 / 6)

    def test_missing_counts_as_failed(self):
        res = {q: ("insufficient_evidence", None) for q in self.golds if q != "A"}
        s, _ = score.score(self.golds, res, strict=False)
        self.assertEqual(s["failed"]["missing_qids"], ["A"])
        self.assertEqual(s["failed"]["answerable"], 1)
        self.assertEqual(s["false_refusal"]["count"], 3)
        with self.assertRaises(SystemExit):
            score.score(self.golds, res, strict=True)

    def test_unknown_qid_is_error(self):
        res = {q: ("failed", None) for q in self.golds}
        res["E003"] = ("insufficient_evidence", None)                            # 제외된 문항이 섞여 들어온 경우
        with self.assertRaises(SystemExit):
            score.score(self.golds, res, strict=False)


class FileFormats(unittest.TestCase):
    class A:
        qid_field, status_field, answer_field, result_field = "qid", "status", "answer", "result"

    def _write(self, rows):
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_flat_and_nested(self):
        flat = self._write([{"qid": "A", "status": "answered", "answer": 1}])
        nested = self._write([{"qid": "A", "result": {"status": "answered", "answer": 1}, "metrics": {}}])
        self.assertEqual(score.load_results(flat, self.A), {"A": ("answered", 1)})
        self.assertEqual(score.load_results(nested, self.A), {"A": ("answered", 1)})

    def test_duplicate_qid(self):
        p = self._write([{"qid": "A", "status": "failed"}, {"qid": "A", "status": "failed"}])
        with self.assertRaises(SystemExit):
            score.load_results(p, self.A)


@unittest.skipUnless(os.path.exists(EVAL), "data_processed/eval_answers.jsonl 없음")
class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golds = {g_["qid"]: g_ for g_ in score.read_jsonl(EVAL)}
        cls.answerable = [x for x in cls.golds.values() if x["type"] != "unanswerable"]

    def test_gold_predictions_score_100(self):
        res = {q: (("insufficient_evidence", None) if x["type"] == "unanswerable"
                   else ("answered", x["exe_ans"])) for q, x in self.golds.items()}
        s, _ = score.score(self.golds, res, strict=True)
        self.assertEqual(s["accuracy_overall"], 1.0)
        self.assertEqual(s["answerable"]["correct_by_exact_match_only"], 0)
        self.assertEqual(s["false_refusal"]["count"], 0)

    def test_always_refusing(self):
        res = {q: ("insufficient_evidence", None) for q in self.golds}
        s, _ = score.score(self.golds, res, strict=True)
        self.assertEqual(s["unanswerable"]["refusal_accuracy"], 1.0)
        self.assertEqual(s["false_refusal"]["rate"], 1.0)
        self.assertEqual(s["answerable"]["correct"], 0)

    def test_D04_numbers(self):
        """D04: 숫자를 비교할 수 있는 78문항 중 사람 답이 정답값과 1% 넘게 다른 문항.

        D04 본문의 "12개"는 모든 문항에 ×100, ÷100을 허용해 센 값이다. 규칙대로 is_percent
        문항에만 적용하면 E087(사람 답 "74", 정답값 0.74, is_percent=False)이 하나 더 잡혀 13개다.
        E087은 ②(사람 답과 같은 값)로 맞으므로 채점 결과는 같다.
        """
        comparable = [x for x in self.answerable if score.parse_human(x["answer_text"]) is not None]
        self.assertEqual(len(comparable), 78)

        def fails(x, any_scale):
            return not score.match_tol(score.parse_human(x["answer_text"]), x["exe_ans"],
                                       True if any_scale else bool(x["is_percent"]))
        self.assertEqual(len([x for x in comparable if fails(x, True)]), 12)
        tol_fail = [x["qid"] for x in comparable if fails(x, False)]
        self.assertEqual(len(tol_fail), 13, tol_fail)
        self.assertIn("E087", tol_fail)
        # 사람 답을 그대로 내면 78문항 모두 ① 또는 ②로 맞는다.
        for x in comparable:
            self.assertIn(score.judge(x, "answered", score.parse_human(x["answer_text"])),
                          ("correct_tol", "correct_exact"), x["qid"])


if __name__ == "__main__":
    unittest.main()
