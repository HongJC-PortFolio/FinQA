"""
채점기 (Adaptive FinQA Agent, 9조)

규칙 (docs/decisions.md D04, D05)
  답할 수 있는 문항 (type = single, multi)
    정답 = 아래 둘 중 하나.
      ① 정답값 exe_ans 대비 상대오차 1% 이내
      ② 원본 사람 답(answer_text)과 정확히 같은 값 (예: "2%")
    퍼센트 변환(예측값 ×100, ÷100)은 is_percent가 참인 문항에만 적용한다.
    answer_text가 빈 문항(E020, E054)은 ①만 적용한다.
    ②로만 맞은 문항 수는 따로 센다 (정확도를 부풀렸다는 오해를 막기 위해).
  정보 부족 문항 (type = unanswerable)
    status == insufficient_evidence 여야 정답이다. 근사 답변 모드와 부분 점수는 없다.

집계
  - 오거절률 = (답할 수 있는 문항에 insufficient_evidence) / (답할 수 있는 문항 수).
  - status == failed (파싱 오류, 시간 초과)는 오답이지만 오거절로 세지 않고 따로 센다.
  - 결과 파일에 없는 qid는 failed로 채점하고 missing으로 따로 알린다. --strict면 오류로 멈춘다.
  - 정답 파일에 없는 qid, 같은 qid의 중복은 항상 오류다.
  - unit 필드는 쓰지 않는다. 퍼센트 배율은 is_percent로만 정한다.

입력
  --answers  *_answers.jsonl (eval 또는 dev). 문항 수는 이 파일에서 센다.
  results    결과 jsonl 하나 이상. 한 줄에 한 문항.
             기본 필드 이름은 agents/schemas.py의 AgentResult와 같다: qid, status, answer.
             {"qid": ..., "status": ..., "answer": ...} 처럼 평평해도 되고,
             {"qid": ..., "result": {"status": ..., "answer": ...}} 처럼 한 겹 감싸도 된다.
             결과 파일 형식이 합의되기 전이므로 이름은 --qid_field 등으로 바꿀 수 있다.

사용법
  python scoring/score.py --answers data_processed/eval_answers.jsonl results/P0_run1.jsonl
  python scoring/score.py --answers data_processed/eval_answers.jsonl results/*.jsonl \\
      --summary_json out/summary.json --detail_dir out/detail

표준 라이브러리만 쓴다. LLM을 호출하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys

REL_TOL = 0.01                 # D04 ①
EPS = 1e-9                     # 경계값(정확히 1%)의 부동소수점 오차 흡수
STATUSES = ("answered", "insufficient_evidence", "failed")
REFUSE = "insufficient_evidence"


# ─────────────────────────────────────────────
# 판정
# ─────────────────────────────────────────────
def is_number(x) -> bool:
    """bool은 숫자가 아니다 (Python에서 True == 1). 문자열 숫자도 받지 않는다."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse_human(text) -> float | None:
    """answer_text("$ 129.60", "-10%", "10626")를 숫자로. 못 읽으면 None."""
    if not isinstance(text, str):
        return None
    s = re.sub(r"[$%,\s]", "", text)
    if not re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)", s):
        return None
    return float(s)


def candidates(pred: float, is_percent: bool) -> list[float]:
    return [pred, pred * 100, pred / 100] if is_percent else [pred]


def match_tol(pred: float, exe_ans: float, is_percent: bool) -> bool:
    """D04 ①: 정답값 대비 상대오차 1% 이내 (exe_ans가 0이면 정확히 0이어야 한다)."""
    for c in candidates(pred, is_percent):
        if exe_ans == 0:
            if c == 0:
                return True
        elif abs(c - exe_ans) <= REL_TOL * abs(exe_ans) * (1 + EPS):
            return True
    return False


def match_exact(pred: float, human: float | None, is_percent: bool) -> bool:
    """D04 ②: 원본 사람 답과 정확히 같은 값. 사람 답이 비어 있으면 적용하지 않는다."""
    if human is None:
        return False
    return any(math.isclose(c, human, rel_tol=1e-9, abs_tol=1e-12)
               for c in candidates(pred, is_percent))


def judge(gold: dict, status: str, answer) -> str:
    """한 문항의 결과 코드를 돌려준다.

    correct_tol      ①로 맞음 (②도 같이 맞을 수 있음)
    correct_exact    ②로만 맞음
    correct_refuse   정보 부족 문항에서 거부 (정답)
    wrong            답했지만 틀림 (정보 부족 문항에 답한 경우 포함)
    false_refusal    답할 수 있는 문항을 거부
    failed           status == failed (또는 status가 규격 밖)
    """
    if status not in STATUSES or status == "failed":
        return "failed"
    if gold["type"] == "unanswerable":
        return "correct_refuse" if status == REFUSE else "wrong"
    if status == REFUSE:
        return "false_refusal"

    if gold.get("answer_type") == "yes_no":
        ok = isinstance(answer, str) and answer.strip().lower() == str(gold["answer_text"]).strip().lower()
        return "correct_tol" if ok else "wrong"

    if not is_number(answer):
        return "wrong"
    is_pct = bool(gold.get("is_percent"))
    exe = gold.get("exe_ans")
    if is_number(exe) and match_tol(float(answer), float(exe), is_pct):
        return "correct_tol"
    if match_exact(float(answer), parse_human(gold.get("answer_text")), is_pct):
        return "correct_exact"
    return "wrong"


# ─────────────────────────────────────────────
# 입출력
# ─────────────────────────────────────────────
def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "rb") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line.decode("utf-8")))
            except ValueError as e:
                raise SystemExit(f"{path}:{n} JSON을 읽을 수 없습니다: {e}")
    return rows


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_results(path: str, args) -> dict[str, tuple[str, object]]:
    """qid → (status, answer). 중복 qid는 오류."""
    out: dict[str, tuple[str, object]] = {}
    for n, row in enumerate(read_jsonl(path), 1):
        if not isinstance(row, dict) or args.qid_field not in row:
            raise SystemExit(f"{path}: {n}번째 줄에 '{args.qid_field}' 필드가 없습니다.")
        qid = row[args.qid_field]
        body = row.get(args.result_field) if isinstance(row.get(args.result_field), dict) else row
        if args.status_field not in body:
            raise SystemExit(f"{path}: {qid}에 '{args.status_field}' 필드가 없습니다.")
        if qid in out:
            raise SystemExit(f"{path}: qid 중복: {qid}")
        out[qid] = (body[args.status_field], body.get(args.answer_field))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """이항 비율의 95% Wilson 구간. 분모가 작아 점추정만으로는 오해하기 쉬워서 같이 낸다."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ─────────────────────────────────────────────
# 채점
# ─────────────────────────────────────────────
def score(golds: dict[str, dict], results: dict[str, tuple[str, object]], strict: bool):
    extra = sorted(set(results) - set(golds))
    if extra:
        raise SystemExit(f"정답 파일에 없는 qid가 결과에 있습니다: {extra}\n"
                         "정답 파일과 결과가 같은 데이터 버전인지 확인하세요 (--answers).")
    missing = sorted(set(golds) - set(results))
    if missing and strict:
        raise SystemExit(f"결과에 없는 qid {len(missing)}개: {missing}")

    detail = []
    for qid in sorted(golds):
        g = golds[qid]
        if qid in results:
            status, answer = results[qid]
            outcome = judge(g, status, answer)
        else:
            status, answer, outcome = None, None, "failed"
        detail.append({"qid": qid, "type": g["type"], "status": status, "answer": answer,
                       "outcome": outcome, "missing": qid not in results})

    def cnt(pred) -> int:
        return sum(1 for d in detail if pred(d))

    ans = [d for d in detail if d["type"] != "unanswerable"]
    una = [d for d in detail if d["type"] == "unanswerable"]
    n_ans, n_una = len(ans), len(una)
    tol = cnt(lambda d: d["outcome"] == "correct_tol")
    exact = cnt(lambda d: d["outcome"] == "correct_exact")
    refuse = cnt(lambda d: d["outcome"] == "correct_refuse")
    false_ref = cnt(lambda d: d["outcome"] == "false_refusal")

    def rate(k, n):
        return None if n == 0 else k / n

    by_type = {}
    for t in ("single", "multi"):
        ts = [d for d in ans if d["type"] == t]
        k = sum(1 for d in ts if d["outcome"] in ("correct_tol", "correct_exact"))
        by_type[t] = {"n": len(ts), "correct": k, "accuracy": rate(k, len(ts))}

    s = {
        "n_total": len(detail),
        "n_answerable": n_ans,
        "n_unanswerable": n_una,
        "accuracy_overall": rate(tol + exact + refuse, len(detail)),
        "answerable": {
            "correct": tol + exact,
            "correct_by_tolerance": tol,
            "correct_by_exact_match_only": exact,
            "accuracy": rate(tol + exact, n_ans),
            "accuracy_ci95": wilson(tol + exact, n_ans),
            "by_type": by_type,
            "wrong": cnt(lambda d: d["type"] != "unanswerable" and d["outcome"] == "wrong"),
        },
        "unanswerable": {
            "correct": refuse,
            "refusal_accuracy": rate(refuse, n_una),
            "refusal_accuracy_ci95": wilson(refuse, n_una),
            "answered_instead": cnt(lambda d: d["type"] == "unanswerable" and d["outcome"] == "wrong"),
        },
        "false_refusal": {
            "count": false_ref,
            "rate": rate(false_ref, n_ans),
            "rate_ci95": wilson(false_ref, n_ans),
        },
        "failed": {
            "total": cnt(lambda d: d["outcome"] == "failed"),
            "answerable": sum(1 for d in ans if d["outcome"] == "failed"),
            "unanswerable": sum(1 for d in una if d["outcome"] == "failed"),
            "missing_qids": missing,
        },
    }
    return s, detail


def pct(x) -> str:
    return "  -  " if x is None else f"{100 * x:5.1f}%"


def ci(x) -> str:
    return "" if x is None else f"  (95% {100 * x[0]:.1f}~{100 * x[1]:.1f})"


def report(name: str, s: dict) -> str:
    a, u, r, f = s["answerable"], s["unanswerable"], s["false_refusal"], s["failed"]
    lines = [
        f"■ {name}",
        f"  전체 정확도          {pct(s['accuracy_overall'])}  ({a['correct'] + u['correct']}/{s['n_total']})",
        f"  답할 수 있는 문항    {pct(a['accuracy'])}  ({a['correct']}/{s['n_answerable']}){ci(a['accuracy_ci95'])}",
        f"    허용오차(①)로 맞음  {a['correct_by_tolerance']}   사람 답 일치(②)로만 맞음  {a['correct_by_exact_match_only']}",
        f"    단일 {pct(a['by_type']['single']['accuracy'])} ({a['by_type']['single']['correct']}/{a['by_type']['single']['n']})"
        f"   다단계 {pct(a['by_type']['multi']['accuracy'])} ({a['by_type']['multi']['correct']}/{a['by_type']['multi']['n']})",
        f"  거부 정답률          {pct(u['refusal_accuracy'])}  ({u['correct']}/{s['n_unanswerable']}){ci(u['refusal_accuracy_ci95'])}",
        f"  오거절률             {pct(r['rate'])}  ({r['count']}/{s['n_answerable']}){ci(r['rate_ci95'])}",
        f"  failed (오거절에 안 셈) {f['total']}  [답할 수 있음 {f['answerable']}, 정보 부족 {f['unanswerable']}]",
    ]
    if f["missing_qids"]:
        lines.append(f"  ! 결과에 없는 qid {len(f['missing_qids'])}개를 failed로 채점했다: {f['missing_qids']}")
    return "\n".join(lines)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="FinQA 에이전트 채점기 (D04, D05)")
    ap.add_argument("--answers", required=True, help="eval_answers.jsonl 또는 dev_answers.jsonl")
    ap.add_argument("results", nargs="+", help="결과 jsonl (하나 이상)")
    ap.add_argument("--qid_field", default="qid")
    ap.add_argument("--status_field", default="status")
    ap.add_argument("--answer_field", default="answer")
    ap.add_argument("--result_field", default="result",
                    help="status와 answer를 한 겹 감싼 필드 이름 (없으면 평평한 줄로 읽는다)")
    ap.add_argument("--strict", action="store_true", help="결과에 없는 qid가 있으면 오류로 멈춘다")
    ap.add_argument("--summary_json", help="요약을 저장할 json 경로")
    ap.add_argument("--detail_dir", help="문항별 판정(jsonl)을 저장할 폴더. 결과 파일마다 한 개")
    args = ap.parse_args()

    golds = {}
    for g in read_jsonl(args.answers):
        if g["qid"] in golds:
            raise SystemExit(f"{args.answers}: qid 중복: {g['qid']}")
        golds[g["qid"]] = g
    digest = sha256_file(args.answers)
    print(f"정답 파일: {args.answers}  문항 {len(golds)}개  sha256 {digest[:16]}…\n")

    summary = {"answers": {"path": args.answers, "n": len(golds), "sha256": digest}, "runs": {}}
    for path in args.results:
        s, detail = score(golds, load_results(path, args), args.strict)
        name = os.path.basename(path)
        summary["runs"][name] = s
        print(report(name, s) + "\n")
        if args.detail_dir:
            os.makedirs(args.detail_dir, exist_ok=True)
            with open(os.path.join(args.detail_dir, name), "w", encoding="utf-8", newline="\n") as f:
                for d in detail:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
    if args.summary_json:
        d = os.path.dirname(args.summary_json)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.summary_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
