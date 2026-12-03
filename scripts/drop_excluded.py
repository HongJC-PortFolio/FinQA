"""
정보 부족 문항 8개 제외 스크립트 (Adaptive FinQA Agent, 9조)

배경
  정보 부족(unanswerable) 20문항 1차 검수(reports/unanswerable_review_summary.md) 결과,
  팀 합의로 판정 보류 4문항과 부적합 4문항, 총 8문항을 평가 세트에서 뺀다.
  qid는 다시 매기지 않는다(E003 등 빈 번호가 생김). 검수 기록과 대응을 유지하기 위해서다.

하는 일
  1. 입력 5개 파일이 manifest.json의 output_sha256과 같은지 확인한다. 다르면 멈춘다.
  2. eval_questions / eval_answers / unans_review.csv 에서 8개 qid를 제거한다.
     jsonl은 남는 줄을 원본 바이트 그대로 둔다(다시 직렬화하지 않는다).
  3. manifest.json의 id_map.eval과 output_sha256을 갱신하고 exclusions 항목을 추가한다.
     config, cleaning_stats, source_sha256, finqa_commit, created_at은
     prepare_data.py 실행 기록이라 그대로 둔다.
  4. 개수, qid 일치, dev 해시 불변, 재현성을 검증한다.

규칙
  - LLM을 호출하지 않는다. 같은 입력이면 출력 해시는 항상 같다.
  - 입력 폴더에는 쓰지 않는다. --out_dir 은 반드시 입력과 다른 폴더여야 한다.
  - 이미 적용된 데이터(manifest에 exclusions가 있거나 평가가 92문항)에는 다시 적용하지 않는다.

사용법
  python scripts/drop_excluded.py --in_dir data_processed --out_dir <새 폴더>
"""

import argparse
import csv
import hashlib
import io
import json
import os
import sys

# ─────────────────────────────────────────────
# 제외 목록 (팀 합의 2026-12-03). 근거: reports/unanswerable_review_summary.md
# ─────────────────────────────────────────────
HOLD = ["E003", "E056", "E057", "E089"]          # 판정 보류: 근사 추론으로 정답 범위 도출 가능
UNSUITABLE = ["E030", "E053", "E079", "E086"]    # 부적합: 잔존 근거로 원본 정답 복원 가능
EXCLUDED = set(HOLD) | set(UNSUITABLE)
APPLIED_AT = "2026-12-03"                         # 고정값. 실행 시각을 쓰면 해시가 달라진다
REPORT = "reports/unanswerable_review_summary.md"

INPUT_FILES = ["eval_questions.jsonl", "eval_answers.jsonl", "dev_questions.jsonl",
               "dev_answers.jsonl", "unans_review.csv"]
CHANGED = ["eval_questions.jsonl", "eval_answers.jsonl", "unans_review.csv"]
UNCHANGED = ["dev_questions.jsonl", "dev_answers.jsonl"]
CSV_FIELDS = ["qid", "finqa_id", "question", "removed_text", "remaining_table",
              "reviewer1", "reviewer2"]            # prepare_data.py와 같은 열 순서


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read(d, name) -> bytes:
    with open(os.path.join(d, name), "rb") as f:
        return f.read()


def write(d, name, b: bytes):
    with open(os.path.join(d, name), "wb") as f:     # 바이너리: Windows에서 \r\n 삽입 방지
        f.write(b)


def dump_manifest(m) -> bytes:
    """prepare_data.py와 같은 방식(indent=2, sort_keys, ensure_ascii=False, 끝 줄바꿈 없음)."""
    return json.dumps(m, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")


def csv_bytes(rows) -> bytes:
    """prepare_data.py와 같은 방식(DictWriter 기본 설정, utf-8-sig)."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode("utf-8-sig")


def parse_csv(b: bytes):
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"), newline="")))


def filter_jsonl(b: bytes):
    """남는 줄은 원본 바이트 그대로. 제거한 qid 목록도 돌려준다."""
    kept, dropped = [], []
    for line in b.split(b"\n"):
        if not line:
            continue
        qid = json.loads(line)["qid"]
        if qid in EXCLUDED:
            dropped.append(qid)
        else:
            kept.append(line)
    return b"".join(line + b"\n" for line in kept), sorted(dropped)


def build(in_dir):
    manifest_raw = read(in_dir, "manifest.json")
    manifest = json.loads(manifest_raw)

    # ── 1. 입력 확인 ──
    if "exclusions" in manifest:
        raise SystemExit("이미 제외가 적용된 데이터입니다 (manifest에 exclusions 있음).")
    for name in INPUT_FILES:
        got, want = sha(read(in_dir, name)), manifest["output_sha256"].get(name)
        if got != want:
            raise SystemExit(f"입력 해시 불일치: {name}\n  디스크 {got}\n  manifest {want}\n"
                             "줄바꿈 변환(core.autocrlf)이나 파일 수정 여부를 확인하세요.")
    if dump_manifest(manifest) != manifest_raw:
        raise SystemExit("manifest.json 서식이 prepare_data.py 출력과 달라 안전하게 갱신할 수 없습니다.")
    csv_in = read(in_dir, "unans_review.csv")
    rows = parse_csv(csv_in)
    if csv_bytes(rows) != csv_in:
        raise SystemExit("unans_review.csv를 다시 쓰면 원본과 바이트가 달라집니다. 중단합니다.")

    # ── 2. 제외 목록 확인 ──
    answers = {json.loads(l)["qid"]: json.loads(l)
               for l in read(in_dir, "eval_answers.jsonl").split(b"\n") if l}
    if len(answers) != 100:
        raise SystemExit(f"평가 문항이 100개가 아닙니다: {len(answers)} (이미 적용됐을 수 있음)")
    for q in sorted(EXCLUDED):
        if q not in answers or answers[q]["type"] != "unanswerable":
            raise SystemExit(f"{q}: 정보 부족 문항이 아닙니다.")
        if q not in manifest["id_map"]["eval"]:
            raise SystemExit(f"{q}: manifest id_map에 없습니다.")
    csv_qids = {r["qid"] for r in rows}
    if not EXCLUDED <= csv_qids:
        raise SystemExit(f"검수표에 없는 qid: {sorted(EXCLUDED - csv_qids)}")

    # ── 3. 필터 ──
    out = {}
    for name in ("eval_questions.jsonl", "eval_answers.jsonl"):
        out[name], dropped = filter_jsonl(read(in_dir, name))
        if dropped != sorted(EXCLUDED):
            raise SystemExit(f"{name}: 제거된 qid가 목록과 다릅니다: {dropped}")
    out["unans_review.csv"] = csv_bytes([r for r in rows if r["qid"] not in EXCLUDED])
    for name in UNCHANGED:
        out[name] = read(in_dir, name)

    # ── 4. manifest ──
    new = json.loads(manifest_raw)
    new["id_map"]["eval"] = {k: v for k, v in manifest["id_map"]["eval"].items()
                             if k not in EXCLUDED}
    new["output_sha256"] = {k: sha(out[k]) for k in sorted(out)}
    if any(new["output_sha256"][k] != manifest["output_sha256"][k] for k in UNCHANGED):
        raise SystemExit("dev 파일 해시가 바뀌었습니다. 중단합니다.")
    remaining = [a for q, a in sorted(answers.items()) if q not in EXCLUDED]
    unans = [a for a in remaining if a["type"] == "unanswerable"]
    new["exclusions"] = {
        "applied_at": APPLIED_AT,
        "reason": "정보 부족 문항 1차 검수 결과, 팀 합의로 판정 보류·부적합 8문항 제외 (qid 재부여 없음)",
        "report": REPORT,
        "hold_qids": sorted(HOLD),
        "unsuitable_qids": sorted(UNSUITABLE),
        "previous_output_sha256": {k: manifest["output_sha256"][k] for k in CHANGED},
        "counts_before": {"eval": 100, "single": 40, "multi": 40, "unanswerable": 20},
        "counts_after": {"eval": len(remaining), "single": 40, "multi": 40,
                         "unanswerable": len(unans)},
        "unanswerable_source_type_after": {
            t: sum(a["source"]["type"] == t for a in unans) for t in ("single", "multi")},
    }
    out["manifest.json"] = dump_manifest(new)
    return out, new, answers


def verify(out, new, answers):
    eq = [json.loads(l)["qid"] for l in out["eval_questions.jsonl"].split(b"\n") if l]
    ea = [json.loads(l)["qid"] for l in out["eval_answers.jsonl"].split(b"\n") if l]
    cs = [r["qid"] for r in parse_csv(out["unans_review.csv"])]
    ids = sorted(new["id_map"]["eval"])
    assert eq == ea == ids, "qid 집합 불일치"
    assert not (set(eq) & EXCLUDED)
    kept = [answers[q] for q in ea]
    from collections import Counter
    c = Counter(a["type"] for a in kept)
    assert c == Counter(single=40, multi=40, unanswerable=12), c
    assert len(eq) == 92 and len(cs) == 12
    assert set(cs) == {a["qid"] for a in kept if a["type"] == "unanswerable"}
    return c


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data_processed")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    if os.path.realpath(args.in_dir) == os.path.realpath(args.out_dir):
        raise SystemExit("--out_dir 은 입력 폴더와 달라야 합니다. (입력 폴더는 수정하지 않습니다)")

    out, new, answers = build(args.in_dir)
    counts = verify(out, new, answers)

    out2, _, _ = build(args.in_dir)                   # 재현성
    for k in out:
        assert sha(out[k]) == sha(out2[k]), f"재현성 실패: {k}"

    os.makedirs(args.out_dir, exist_ok=True)
    for name, b in out.items():
        write(args.out_dir, name, b)

    ex = new["exclusions"]
    print("검증 통과: 제외 목록, 입력 해시, qid 일치, 개수, dev 불변, 재현성")
    print(f"평가 세트: {dict(counts)} (총 {ex['counts_after']['eval']})")
    print(f"남은 정보 부족 12문항의 원본 유형: {ex['unanswerable_source_type_after']}")
    print(f"제외: 판정 보류 {ex['hold_qids']} / 부적합 {ex['unsuitable_qids']}")
    print(f"[저장 완료] {args.out_dir}")
    for k, v in new["output_sha256"].items():
        old = ex["previous_output_sha256"].get(k)
        print(f" {k:24s} {v[:16]}…  " + ("(변경)" if old else "(그대로)"))


if __name__ == "__main__":
    main()
