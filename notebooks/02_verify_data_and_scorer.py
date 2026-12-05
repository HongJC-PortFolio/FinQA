# %% [markdown]
# # 02. 92문항 데이터와 채점기 검증 (Colab)
#
# PR #7(채점기)과 PR #8(92문항 반영)을 **Colab에서 처음부터** 다시 확인한다. (Q09의 "Colab 교차 확인", Q11)
#
# 1. 채점기 단위 테스트
# 2. FinQA 원본 → `prepare_data.py` → `drop_excluded.py`로 다시 만든 결과가 저장소의 `data_processed/`와 같은지
# 3. 92문항 구성, 질문 파일에 정답 누출이 없는지
# 4. 실제 정답 파일로 채점기 동작 확인 (정답을 그대로 내면 100%, 전부 거부하면 거부 정답률 100%)
# 5. Q11: D04 근거 숫자(12 또는 13) 다시 세기
#
# GPU가 필요 없다. 런타임 유형은 아무거나 괜찮다. **런타임 → 모두 실행** 후 맨 아래 결과를 `docs/discussions.md` Q09에 적는다.

# %%
%cd /content
!rm -rf /content/finQA /content/data_100 /content/data_92
!git clone -q https://github.com/reangma/finQA.git /content/finQA
%cd /content/finQA
!git log --oneline -1
!git clone -q https://github.com/czyssrs/FinQA.git FinQA
!git -C FinQA checkout -q 0f16e2867befa6840783e58be38c9efb9229d742 && git -C FinQA log --oneline -1

# %% [markdown]
# ## 1. 채점기 단위 테스트

# %%
!python -m unittest discover -s scoring -v 2>&1 | tail -5

# %% [markdown]
# ## 2. 데이터 재생성 (1단계 100문항 → 2단계 92문항)

# %%
!python scripts/prepare_data.py --finqa_dir FinQA --out_dir /content/data_100 | tail -8
!python scripts/drop_excluded.py --in_dir /content/data_100 --out_dir /content/data_92

# %%
import hashlib, json, pathlib
from collections import Counter

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("OK   " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


repo = load("data_processed/manifest.json")
s1 = load("/content/data_100/manifest.json")
s2 = load("/content/data_92/manifest.json")

check("FinQA 커밋", s1["finqa_commit"] == repo["finqa_commit"], s1["finqa_commit"][:12])
for k, v in repo["source_sha256"].items():
    check(f"원본 {k}", s1["source_sha256"][k] == v, v[:16])
for k, v in repo["exclusions"]["previous_output_sha256"].items():
    check(f"1단계(100문항) {k}", s1["output_sha256"][k] == v, v[:16])
for k, v in repo["output_sha256"].items():
    check(f"2단계(92문항) {k} = manifest", s2["output_sha256"][k] == v, v[:16])
    check(f"2단계(92문항) {k} = 저장소 파일", sha(f"/content/data_92/{k}") == sha(f"data_processed/{k}"))
a, b = dict(s2), dict(repo)
a.pop("created_at"); b.pop("created_at")
check("manifest 전체 (created_at 제외)", a == b)

# %% [markdown]
# ## 3. 92문항 구성과 정답 누출

# %%
EXCLUDED = {"E003", "E056", "E057", "E089", "E030", "E053", "E079", "E086"}


def jsonl(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if l]


ea, eq = jsonl("data_processed/eval_answers.jsonl"), jsonl("data_processed/eval_questions.jsonl")
da, dq = jsonl("data_processed/dev_answers.jsonl"), jsonl("data_processed/dev_questions.jsonl")
c = Counter(x["type"] for x in ea)
check("평가 92문항 (40/40/12)", c == Counter(single=40, multi=40, unanswerable=12), dict(c))
check("제외 8문항이 없음", not (EXCLUDED & {x["qid"] for x in ea}))
check("질문·정답 qid 순서 일치 (eval)", [x["qid"] for x in eq] == [x["qid"] for x in ea])
check("질문·정답 qid 순서 일치 (dev)", [x["qid"] for x in dq] == [x["qid"] for x in da])
check("dev 30문항", len(da) == 30, dict(Counter(x["type"] for x in da)))
keys = {k for x in eq + dq for k in x}
check("질문 파일 키는 qid, question, text, table뿐 (정답 누출 없음)",
      keys == {"qid", "question", "text", "table"}, sorted(keys))
unans = [x for x in ea if x["type"] == "unanswerable"]
check("정보 부족 원본 유형 단일 4 / 다단계 8 (Q10)",
      Counter(x["source"]["type"] for x in unans) == Counter(single=4, multi=8))

# %% [markdown]
# ## 4. 실제 정답 파일로 채점기 확인

# %%
import subprocess, sys
sys.path.insert(0, "scoring")
import score

pathlib.Path("/content/sanity").mkdir(exist_ok=True)


def gold_result(x):
    if x["type"] == "unanswerable":
        return {"qid": x["qid"], "status": "insufficient_evidence", "answer": None}
    ans = x["answer_text"].strip().lower() if x["answer_type"] == "yes_no" else x["exe_ans"]
    return {"qid": x["qid"], "status": "answered", "answer": ans}


def write(name, rows):
    p = f"/content/sanity/{name}"
    pathlib.Path(p).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


for split, golds in (("eval", ea), ("dev", da)):
    p = write(f"{split}_gold.jsonl", [gold_result(x) for x in golds])
    s, _ = score.score({x["qid"]: x for x in golds}, score.load_results(p, type("A", (), dict(
        qid_field="qid", status_field="status", answer_field="answer", result_field="result"))), True)
    check(f"{split}: 정답을 그대로 내면 전체 100%", s["accuracy_overall"] == 1.0, s["accuracy_overall"])
    check(f"{split}: 그때 ②로만 맞은 문항 0", s["answerable"]["correct_by_exact_match_only"] == 0)

p = write("eval_refuse.jsonl", [{"qid": x["qid"], "status": "insufficient_evidence", "answer": None} for x in ea])
r = subprocess.run([sys.executable, "scoring/score.py", "--answers", "data_processed/eval_answers.jsonl", p,
                    "--summary_json", "/content/sanity/refuse_summary.json"], capture_output=True, text=True)
print(r.stdout or r.stderr)
s = load("/content/sanity/refuse_summary.json")["runs"]["eval_refuse.jsonl"]
check("CLI 전부 거부: 거부 정답률 100%, 오거절률 100%",
      s["unanswerable"]["refusal_accuracy"] == 1.0 and s["false_refusal"]["rate"] == 1.0)
check("CLI 정답 파일 92문항 인식", s["n_total"] == 92 and s["n_unanswerable"] == 12)

# %% [markdown]
# ## 5. Q11: 사람 답이 정답값과 1% 넘게 다른 문항 수

# %%
rule, loose = [], []
for x in ea:
    if x["type"] == "unanswerable" or x["answer_type"] != "number":
        continue
    h = score.parse_human(x["answer_text"])
    if h is None or not score.is_number(x["exe_ans"]):
        continue
    if not score.match_tol(h, x["exe_ans"], bool(x["is_percent"])):
        rule.append(x["qid"])                       # D04 규칙 (is_percent 문항만 배율 변환)
    if not score.match_tol(h, x["exe_ans"], True):
        loose.append(x["qid"])                      # 모든 문항에 배율 변환 허용
n_cmp = sum(1 for x in ea if x["type"] != "unanswerable" and score.parse_human(x.get("answer_text")) is not None)
print(f"비교 가능 {n_cmp}문항 / D04 규칙 {len(rule)}개 / 모든 문항 배율 허용 {len(loose)}개")
print("차이:", sorted(set(rule) - set(loose)))
check("Q11: 비교 가능 78, 규칙대로 13, 배율 허용 12 (PR #7 주장)",
      (n_cmp, len(rule), len(loose)) == (78, 13, 12), (n_cmp, len(rule), len(loose)))

# %% [markdown]
# ## 결과 요약 → `docs/discussions.md` Q09에 기록

# %%
bad = [n for n, ok in RESULTS if not ok]
print(f"검사 {len(RESULTS)}개 중 통과 {len(RESULTS) - len(bad)}개")
print("전체 결과:", "PASS" if not bad else "FAIL")
for n in bad:
    print("  실패:", n)
print("\n기록용:", {k: v[:16] for k, v in repo["output_sha256"].items()})
