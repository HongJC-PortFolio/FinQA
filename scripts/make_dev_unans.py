"""
dev 정보 부족(unanswerable) 문항 생성 스크립트 (Adaptive FinQA Agent, 9조, 결정 D06)

배경
  평가 세트에는 정보 부족 문항이 12개 있지만, 거부 프롬프트를 다듬을 dev 세트(30문항)에는 0개다.
  평가 세트로 튜닝하면 감점 대상이므로, FinQA dev split에서 정보 부족 문항을 따로 만든다.

하는 일
  1. FinQA dev/test를 읽어 prepare_data.build_all()을 다시 돌리고, dev 30문항 파일의 바이트가
     data_processed/manifest.json의 output_sha256과 같은지 확인한다(같은 가공 규칙이라는 증거).
  2. dev split에서 dev 30문항에 쓰인 원본을 뺀 후보를 고른다. 후보 조건:
       - 정답이 숫자이고, 사람 답과 정답값이 어긋나지 않는다(label_consistent).
       - 근거 삭제 뒤에도 계산에 쓰인 숫자가 그대로 모두 남아 있지는 않다(prepare_data.unans_reason).
  3. 정답 근거(gold_inds)를 삭제해 정보 부족 문항을 만든다(평가 세트와 같은 방식).
  4. 자동 복원 검사로 걸러낸다. 아래 "복원 검사"를 참고.
  5. 새 파일 4개를 쓴다. 기존 파일(manifest.json, dev_*.jsonl 등)은 건드리지 않는다.
       dev_unans_questions.jsonl, dev_unans_answers.jsonl, dev_unans_review.csv, dev_unans_manifest.json

복원 검사 (D06: "남은 숫자 2~3개의 사칙연산이 1% 이내로 지운 값을 만드는지 전수 탐색")
  남은 숫자 풀 = 근거 삭제 뒤 남은 본문·표·질문의 모든 숫자(절댓값, 중복 제거, 0 제외).
  풀에서 서로 다른 1~3개를 골라 +, −, ×, ÷ 로 만든 값(절댓값 비교)이 목표값과 상대오차 1% 이내면
  "복원 가능"이다. 3개짜리는 (두 수 연산 결과)와 세 번째 수를 한 번 더 연산하는 모든 형태다.
  목표값은 두 가지이고, 둘 중 하나라도 복원되면 그 문항을 버린다.
    (a) 최종 정답: 채점기가 정답으로 인정하는 값. 정답값 exe_ans(is_percent이면 ×100, ÷100 포함)는
        상대오차 1%, 원본 사람 답(answer_text)은 정확히 일치(채점기 ②)로 본다.
    (b) 지워진 계산 입력: 프로그램의 숫자 인자(#참조, const_ 제외) 전부가 각각 복원되면
        (E030, E053처럼 중간값을 복원해 정답에 이르는 경로) 버린다.
  이 검사는 보수적이다(부호를 무시하고 단위 변환을 막지 않는다). 거짓 경보가 많을 수 있다.
  모든 복원 경로를 막지는 못하므로 사람 검수(dev_unans_review.csv)는 반드시 거친다.

선정 (고정 시드, 사람 손 편집 없음)
  유형(single/multi)별로 후보를 고정 난수로 섞고, 앞에서부터 위 조건과 복원 검사를 통과하는 것을
  N_PER_TYPE개 채운다. 사람 검수에서 탈락한 문항은 REVIEW_REJECTED에 finqa_id를 적고 다시 실행하면
  그 문항을 건너뛰고 다음 후보로 채운다. 그래서 결과는 항상 코드와 입력에서 재현된다.
  qid는 D031~D040 (D001~D030과 겹치지 않고, 이름만으로 유형이 드러나지 않게 한다).

모드
  기본          파일 4개를 --out_dir에 쓴다.
  --calibrate   원래 정보 부족 20문항(1차 검수 판정 있음)에 검사를 돌려 거부/통과를 비교한다. 파일은 쓰지 않는다.

사용법
  python scripts/make_dev_unans.py --finqa_dir FinQA --data_dir data_processed --out_dir data_processed
  python scripts/make_dev_unans.py --finqa_dir FinQA --data_dir data_processed --calibrate

규칙
  - LLM을 호출하지 않는다. 표준 라이브러리만 쓴다. 같은 입력이면 출력 바이트가 항상 같다.
  - 출력 파일은 바이트 모드로 쓴다(Windows 줄바꿈 변환 방지).
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
from bisect import bisect_left
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scoring"))
import prepare_data as pd  # noqa: E402
import score  # noqa: E402

# ─────────────────────────────────────────────
# 설정값 (바꾸면 문항이 바뀐다. 확정 후에는 고정)
# ─────────────────────────────────────────────
N_PER_TYPE = 5            # single 5 + multi 5 = 10문항 (D06 "약 10개")
TOL = 0.01                # 복원 허용오차. 채점기 D04 ①과 같은 1%
EXACT_TOL = 1e-9          # 사람 답과 정확히 같은 값(채점기 ②)
MAX_TERMS = 2             # 한 번에 쓰는 남은 숫자 수의 최대치 (D06 '2~3개'. --calibrate로 정함)
QID_START = 31            # D031부터
# 최종 정답 복원(목표 a)을 걸러내는 조건으로 쓸지. 끈다: 후보 숫자 약 28개의 1~3개 사칙연산은
# 어떤 목표값 근처에도 우연히 들어와서(--calibrate 결과: 정상 판정 12문항이 전부 탈락) 판별력이 없다.
# D06의 "지운 값(정답 계산에 쓰인 값)"은 계산 입력(목표 b)이다. 목표 a는 검수자 참고용으로만 남긴다.
ANSWER_FILTER = True
# 사람 검수에서 부적합 판정을 받은 원본 finqa_id (비어 있으면 아직 검수 전)
# - UNP/2014/page_35.pdf-1: 현금 증감 = 영업 + 투자 + 재무 항등식으로 지운 투자활동 현금이 남은 행에서 복원됨 (|7385-2982-154|=4249, 3개 항)
# - SYY/2019/page_9.pdf-2: totals 100% - 나머지 4개 고객군 행(9+9+8+12=38%, 8+8+9+13=38%)으로 restaurants 62%, 62% -> 변화량 0% 완전 복원 (5개 항)
REVIEW_REJECTED: list = ["UNP/2014/page_35.pdf-1", "SYY/2019/page_9.pdf-2"]

OUT_FILES = ["dev_unans_questions.jsonl", "dev_unans_answers.jsonl",
             "dev_unans_review.csv", "dev_unans_manifest.json"]
CSV_FIELDS = ["qid", "finqa_id", "question", "removed_text", "remaining_table",
              "auto_check_answer", "auto_check_inputs", "reviewer1"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ─────────────────────────────────────────────
# 복원 검사
# ─────────────────────────────────────────────
def _fmt(x: float) -> str:
    return f"{x:.6g}"


# 목표 t에서 필요한 세 번째 수 c를 푸는 식 (r은 이미 만든 값)
#   이름, 값 함수 f(r, c), 역함수 inv(r, t) → c 후보들, 표기
_OPS = (
    ("+", lambda r, c: r + c, lambda r, t: [t - r], "{r} + {c}"),
    ("-", lambda r, c: abs(r - c), lambda r, t: [r + t, r - t], "|{r} - {c}|"),
    ("*", lambda r, c: r * c, lambda r, t: [t / r], "{r} * {c}"),
    ("/", lambda r, c: r / c, lambda r, t: [r / t], "{r} / {c}"),
    ("\\", lambda r, c: c / r, lambda r, t: [t * r], "{c} / {r}"),
)


def _pair_values(a: float, b: float):
    """두 수로 만든 값과 표기 (절댓값, 0 이하는 버림)."""
    out = [(a + b, f"{_fmt(a)} + {_fmt(b)}"), (abs(a - b), f"|{_fmt(a)} - {_fmt(b)}|"),
           (a * b, f"{_fmt(a)} * {_fmt(b)}"), (a / b, f"{_fmt(a)} / {_fmt(b)}"),
           (b / a, f"{_fmt(b)} / {_fmt(a)}")]
    return [(v, s) for v, s in out if v > 0]


def closest_combo(pool, target, tol, max_terms=MAX_TERMS, early=True):
    """풀(정렬된 양수, 중복 없음)의 1~max_terms개 사칙연산이 target에 가장 가까운 값을 찾는다.
    돌려주는 값: (최소 상대오차, 값, 식). early이면 tol 이내를 처음 찾는 즉시 멈춘다.
    c를 직접 푼 뒤 풀에서 가장 가까운 이웃만 보므로 전수 탐색과 같은 결과(단조 함수)를 낸다."""
    if target <= 0 or not pool:
        return (float("inf"), None, None)
    best = [float("inf"), None, None]

    def consider(val, expr):
        err = abs(val - target) / target
        if err < best[0]:
            best[0], best[1], best[2] = err, val, expr
        return early and best[0] <= tol

    # 1개
    i = bisect_left(pool, target)
    for k in (i - 1, i):
        if 0 <= k < len(pool) and consider(pool[k], _fmt(pool[k])):
            return tuple(best)
    if max_terms < 2:
        return tuple(best)

    def near(ctarget, excluded):
        """ctarget에 가까운 풀 원소의 인덱스 (제외 인덱스 건너뜀, 양쪽 최대 3개씩)."""
        j = bisect_left(pool, ctarget)
        got, lo, hi = [], j - 1, j
        while len(got) < 2 and lo >= 0:
            if lo not in excluded:
                got.append(lo)
            lo -= 1
        while len(got) < 4 and hi < len(pool):
            if hi not in excluded:
                got.append(hi)
            hi += 1
        return got

    # 2개: 한 수 a와 푼 b
    n = len(pool)
    for ia in range(n):
        a = pool[ia]
        for name, f, inv, _ in _OPS:
            for ct in inv(a, target):
                if ct <= 0:
                    continue
                for ib in near(ct, {ia}):
                    if consider(f(a, pool[ib]), f"{_fmt(a)} {name} {_fmt(pool[ib])}"):
                        return tuple(best)
    if max_terms < 3:
        return tuple(best)

    # 3개: 두 수 (a, b)의 결과 r과 푼 c
    for ia in range(n):
        for ib in range(ia + 1, n):
            for r, rexpr in _pair_values(pool[ia], pool[ib]):
                for name, f, inv, _ in _OPS:
                    for ct in inv(r, target):
                        if ct <= 0:
                            continue
                        for ic in near(ct, {ia, ib}):
                            if consider(f(r, pool[ic]), f"({rexpr}) {name} {_fmt(pool[ic])}"):
                                return tuple(best)
    return tuple(best)


def number_pool(inp):
    """남은 입력(질문, 본문, 표)의 숫자 풀: 절댓값, 중복 제거, 0 제외, 오름차순."""
    nums = set(pd.nums_in(inp["question"]))
    for t in inp["text"]:
        nums |= pd.nums_in(t["sent"])
    for r in inp["table"]:
        for c in r["cells"]:
            nums |= pd.nums_in(c)
    return sorted(v for v in nums if v > 0)


def final_targets(lab):
    """채점기가 정답으로 인정하는 값 (값, 허용오차)."""
    out = []
    ea = lab["exe_ans"]
    if isinstance(ea, (int, float)) and not isinstance(ea, bool):
        for c in score.candidates(abs(float(ea)), bool(lab["is_percent"])):
            out.append((c, TOL))
    human = score.parse_human(lab["answer_text"])
    if human is not None:
        for c in score.candidates(abs(human), bool(lab["is_percent"])):
            out.append((c, EXACT_TOL))
    return out


def program_args(steps):
    """프로그램의 숫자 인자 (#참조, const_ 제외)."""
    out = []
    for s in steps:
        for a in (s["arg1"], s["arg2"]):
            if a.startswith("#") or a.startswith("const_"):
                continue
            v = pd.norm_num(a)
            if v is not None:
                out.append(v)
    return out


def restoration_check(pool, lab, steps, max_terms=MAX_TERMS, early=True,
                      answer_filter=ANSWER_FILTER, answer_info=False):
    """복원 가능성 검사. 돌려주는 값: dict(reason, answer, inputs).
      reason: None(통과) | 'inputs_restorable' | 'answer_restorable'(answer_filter가 켜졌을 때만)
      inputs: 계산 입력(목표 b) 각각의 가장 가까운 복원 식 요약 (CSV용)
      answer: 최종 정답(목표 a)에 가장 가까운 식 요약. answer_filter나 answer_info일 때만 계산한다."""
    best_ans = (float("inf"), None, None)
    if answer_filter or answer_info:
        for t, tol in final_targets(lab):
            r = closest_combo(pool, t, tol, max_terms, early and answer_filter)
            if answer_filter and r[0] <= tol:
                return dict(reason="answer_restorable", answer=_summ(r), inputs="")
            if r[0] < best_ans[0]:
                best_ans = r
    args = [v for v in program_args(steps) if v > 0]
    all_hit, parts = bool(args), []
    for v in args:
        r = closest_combo(pool, v, TOL, max_terms, early)
        parts.append(f"{_fmt(v)}: {_summ(r)}")
        all_hit &= r[0] <= TOL
    return dict(reason="inputs_restorable" if all_hit else None, answer=_summ(best_ans),
                inputs="; ".join(parts))


def _summ(r):
    err, val, expr = r
    if expr is None:
        return "-"
    return f"{expr} = {_fmt(val)} (오차 {err * 100:.2f}%)"


# ─────────────────────────────────────────────
# 후보와 생성
# ─────────────────────────────────────────────
def load_all(finqa_dir):
    splits = {}
    for name in ("test", "dev"):
        data, _ = pd.load_split(finqa_dir, name)
        pd.verify_split(data, name)
        splits[name] = data
    return splits


def check_dev30_identical(splits, data_dir):
    """같은 가공 규칙을 쓰는지 증명: dev 30문항 파일의 바이트가 manifest 해시와 같아야 한다."""
    files, _, parsed = pd.build_all(splits)
    with open(os.path.join(data_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    for name in ("dev_questions.jsonl", "dev_answers.jsonl"):
        got, want = sha(files[name]), manifest["output_sha256"][name]
        if got != want:
            raise SystemExit(f"[중단] {name} 해시가 manifest와 다릅니다 (재생성 {got[:12]}, "
                             f"manifest {want[:12]}). FinQA 원본이나 가공 규칙이 다릅니다.")
        with open(os.path.join(data_dir, name), "rb") as f:
            if sha(f.read()) != want:
                raise SystemExit(f"[중단] {data_dir}/{name} 가 manifest 해시와 다릅니다.")
    return manifest, {a["finqa_id"] for a in parsed["dev_a"]}


def candidate_order(dev, dev30_ids, tag, kind, stats):
    """유형별 후보를 고정 난수로 섞은 순서."""
    items = []
    for e in sorted(dev, key=lambda e: e["id"]):
        if e["id"] in dev30_ids:
            stats["in_dev30"] += 1
            continue
        if isinstance(e["qa"]["exe_ans"], str):
            stats["yes_no"] += 1
            continue
        if not pd.label_consistent(e):
            stats["label_mismatch"] += 1
            continue
        if pd.labels(e)["type"] != kind:
            continue
        items.append(e)
    pd.rng(tag).shuffle(items)
    return items


def build_dev_unans(splits, dev30_ids, rejected, verbose=True):
    dev = splits["dev"]
    stats = Counter()
    scratch = {"punct_removed": 0, "dash_replaced": 0, "dash_exception_ids": set()}
    dev_in = {e["id"]: pd.build_input(e, scratch) for e in dev}
    chosen, reasons, walked = [], Counter(), Counter()
    for kind in ("single", "multi"):
        order = candidate_order(dev, dev30_ids, f"dev-unans-{kind}", kind, stats)
        got = 0
        for e in order:
            if got == N_PER_TYPE:
                break
            walked[kind] += 1
            if e["id"] in rejected:
                reasons["review_rejected"] += 1
                continue
            inp = dev_in[e["id"]]
            r = pd.unans_reason(e, inp)
            if r:
                reasons[r] += 1
                continue
            lab = pd.labels(e)
            gold = set(lab["gold_inds"])
            rest = pd.remove_evidence(inp, gold)
            pool = number_pool(rest)
            res = restoration_check(pool, lab, e["qa"]["steps"])
            if res["reason"]:
                reasons[res["reason"]] += 1
                continue
            # 통과: 가장 가까운 식을 CSV에 남기려고 전수 탐색(early=False)을 한 번 더 한다
            res_full = restoration_check(pool, lab, e["qa"]["steps"], early=False, answer_info=True)
            chosen.append((e, lab, rest, res_full, len(pool)))
            got += 1
        if got < N_PER_TYPE:
            raise SystemExit(f"[중단] {kind} 후보가 모자랍니다: {got}/{N_PER_TYPE} "
                             f"(확인한 후보 {walked[kind]}, 탈락 사유 {dict(reasons)}). "
                             "규칙을 몰래 바꾸지 말고 팀과 상의하세요.")
    report = dict(candidate_filters=dict(stats), walked=dict(walked), rejected_by=dict(reasons))
    if verbose:
        print("[선정] 확인한 후보", dict(walked), "| 탈락 사유", dict(reasons),
              "| 후보 단계 제외", dict(stats))
    return chosen, dev_in, report


def make_files(chosen, dev_in):
    items = sorted(chosen, key=lambda x: x[0]["id"])
    pd.rng("dev-unans-qid").shuffle(items)
    qrows, arows, review = [], [], []
    for i, (e, lab, rest, res, npool) in enumerate(items, start=QID_START):
        qid = f"D{i:03d}"
        gold = sorted(lab["gold_inds"])
        qrows.append({"qid": qid, **rest})
        arows.append({
            "qid": qid, "finqa_id": e["id"], "type": "unanswerable",
            "answer_type": "unanswerable", "exe_ans": None, "is_percent": False,
            "answer_text": "", "program": None, "n_steps": None, "gold_inds": [],
            "evidence_loc": None, "uses_const": None, "removed_evidence": gold,
            "source": {k: lab[k] for k in
                       ("type", "exe_ans", "program", "n_steps", "gold_inds", "evidence_loc")},
        })
        orig = dev_in[e["id"]]
        removed = [f"[{t['id']}] {t['sent']}" for t in orig["text"] if t["id"] in set(gold)] + \
            [f"[{r['id']}] " + " | ".join(r["cells"]) for r in orig["table"] if r["id"] in set(gold)]
        review.append({"qid": qid, "finqa_id": e["id"], "question": e["qa"]["question"],
                       "removed_text": "\n".join(removed),
                       "remaining_table": pd.table_summary(rest["table"]),
                       "auto_check_answer": res["answer"], "auto_check_inputs": res["inputs"],
                       "reviewer1": ""})
    key = lambda r: r["qid"]
    files = {"dev_unans_questions.jsonl": pd.to_jsonl(sorted(qrows, key=key)),
             "dev_unans_answers.jsonl": pd.to_jsonl(sorted(arows, key=key))}
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for r in sorted(review, key=key):
        w.writerow(r)
    files["dev_unans_review.csv"] = buf.getvalue().encode("utf-8-sig")
    return files, qrows, arows, items


def validate(files, qrows, arows, dev30_ids, dev_in):
    """생성물 검사 (assert)."""
    raw = files["dev_unans_questions.jsonl"].decode("utf-8")
    for line in raw.splitlines():
        assert set(json.loads(line)) == pd.QUESTION_KEYS, "질문 파일 키 이상"
    assert "#unans" not in raw and "unanswerable" not in raw, "유형 누출"
    leaked = [a["finqa_id"] for a in arows if a["finqa_id"] in raw]
    assert not leaked, f"finqa_id 누출 {leaked[:3]}"
    assert {q["qid"] for q in qrows} == {a["qid"] for a in arows}
    assert len(arows) == 2 * N_PER_TYPE
    assert Counter(a["source"]["type"] for a in arows) == Counter(single=N_PER_TYPE, multi=N_PER_TYPE)
    assert not ({a["finqa_id"] for a in arows} & dev30_ids), "dev 30문항과 원본이 겹침"
    assert len({a["finqa_id"] for a in arows}) == len(arows)
    qmap = {q["qid"]: q for q in qrows}
    for a in arows:
        ids = pd.input_ids(qmap[a["qid"]])
        assert a["removed_evidence"] and not (set(a["removed_evidence"]) & ids), a["qid"]
    print("검증 통과: 키 구성, 누출 문자열, qid 일치, 개수, dev 30문항과 겹치지 않음, 근거 삭제")


# ─────────────────────────────────────────────
# 보정 모드
# ─────────────────────────────────────────────
JUDGED = {  # reports/unanswerable_review_summary.md
    "unsuitable": ["E030", "E053", "E079", "E086"],
    "hold": ["E003", "E056", "E057", "E089"],
    "suitable": ["E005", "E007", "E013", "E021", "E023", "E058", "E065", "E072", "E074", "E088",
                 "E091", "E096"],
}


def calibrate(splits):
    """원래 정보 부족 20문항(1차 검수 판정)에 검사를 돌린다."""
    _, _, parsed = pd.build_all(splits)
    test = {e["id"]: e for e in splits["test"]}
    by_qid = {a["qid"]: a for a in parsed["eval_a"] if a["type"] == "unanswerable"}
    qmap = {q["qid"]: q for q in parsed["eval_q"]}
    verdict = {q: v for v, qs in JUDGED.items() for q in qs}
    assert set(verdict) == set(by_qid), "원래 정보 부족 20문항과 판정 목록이 다릅니다"
    rows = []
    for max_terms in (2, 3):
        for answer_filter in (False, True):
            for qid in sorted(by_qid):
                e = test[by_qid[qid]["finqa_id"]]
                lab = pd.labels(e)
                pool = number_pool(qmap[qid])
                res = restoration_check(pool, lab, e["qa"]["steps"], max_terms=max_terms,
                                        answer_filter=answer_filter)
                rows.append((max_terms, answer_filter, qid, verdict[qid], len(pool), res["reason"]))
    print("\n[보정] 원래 정보 부족 20문항(1차 검수 판정)에 검사를 돌린 결과. 허용오차 %d%%" % round(TOL * 100))
    print("  검사가 버린 문항 수 / 판정 문항 수. 부적합과 보류는 많이 버릴수록, 적합은 적게 버릴수록 좋다.")
    print(f"  {'남은 숫자':8s} {'최종 정답 필터':14s} {'부적합 4':>9s} {'보류 4':>8s} {'적합 12':>8s}")
    for mt in (2, 3):
        for af in (False, True):
            cells = []
            for v, n in (("unsuitable", 4), ("hold", 4), ("suitable", 12)):
                sub = [r for r in rows if r[0] == mt and r[1] == af and r[3] == v]
                cells.append(f"{sum(1 for r in sub if r[5])}/{n}")
            print(f"  {mt}개      {'켬' if af else '끔':14s} {cells[0]:>9s} {cells[1]:>8s} {cells[2]:>8s}")
    print("  통과한 부적합·보류 문항(= 검사가 놓친 것):")
    for mt in (2, 3):
        for af in (False, True):
            missed = [r[2] for r in rows if r[0] == mt and r[1] == af and r[3] != "suitable" and not r[5]]
            print(f"    {mt}개, 필터 {'켬' if af else '끔'}: {missed}")
    return rows


# ─────────────────────────────────────────────
# main
# ─────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finqa_dir", default="FinQA")
    ap.add_argument("--data_dir", default="data_processed", help="입력(읽기만 함)")
    ap.add_argument("--out_dir", default="data_processed")
    ap.add_argument("--calibrate", action="store_true")
    args, _ = ap.parse_known_args()

    splits = load_all(args.finqa_dir)
    if args.calibrate:
        calibrate(splits)
        return
    manifest, dev30_ids = check_dev30_identical(splits, args.data_dir)
    print("dev 30문항 재생성 해시가 manifest와 같습니다 (가공 규칙 동일)")

    rejected = set(REVIEW_REJECTED)
    chosen, dev_in, report = build_dev_unans(splits, dev30_ids, rejected)
    files, qrows, arows, items = make_files(chosen, dev_in)
    validate(files, qrows, arows, dev30_ids, dev_in)

    # 재현성: 처음부터 다시 만들어 바이트 비교
    chosen2, dev_in2, _ = build_dev_unans(splits, dev30_ids, rejected, verbose=False)
    files2 = make_files(chosen2, dev_in2)[0]
    for k in files:
        assert sha(files[k]) == sha(files2[k]), f"재현성 실패: {k}"
    print("재현성 통과: 두 번 만든 출력 해시가 같습니다")

    out_sha = {k: sha(v) for k, v in sorted(files.items())}
    meta = {
        "decision": "D06",
        "purpose": "dev 정보 부족 문항 (거부 프롬프트 개발용). 평가 세트와 겹치지 않는다.",
        "finqa_commit": manifest["finqa_commit"],
        "source_sha256": manifest["source_sha256"],
        "main_manifest_output_sha256_dev": {k: manifest["output_sha256"][k]
                                            for k in ("dev_questions.jsonl", "dev_answers.jsonl")},
        "config": dict(N_PER_TYPE=N_PER_TYPE, TOL=TOL, EXACT_TOL=EXACT_TOL, MAX_TERMS=MAX_TERMS,
                       QID_START=QID_START, ANSWER_FILTER=ANSWER_FILTER, SEED=pd.SEED, REVIEW_REJECTED=sorted(rejected)),
        "selection": report,
        "id_map": {"dev": {a["qid"]: a["finqa_id"] for a in arows}},
        "output_sha256": {k: v for k, v in out_sha.items() if k != "dev_unans_manifest.json"},
    }
    meta_bytes = (json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    files["dev_unans_manifest.json"] = meta_bytes

    os.makedirs(args.out_dir, exist_ok=True)
    for name, b in files.items():
        with open(os.path.join(args.out_dir, name), "wb") as f:
            f.write(b)
    print("\n[저장 완료]", args.out_dir)
    for k in OUT_FILES:
        print(f" {k:28s} {sha(files[k])[:16]}…")


if __name__ == "__main__":
    main()
