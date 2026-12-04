# Adaptive FinQA Agent (9조)

> 팀 결정 사항은 [docs/decisions.md](docs/decisions.md), 논의 중인 사항은 [docs/discussions.md](docs/discussions.md)에 기록한다.

## 디렉토리 구조

```
finqa-agent/
├── FinQA/                      # 원본 데이터 (git clone, 수정 금지)
│   └── dataset/
│       ├── train.json          # few-shot 예시용 (선택)
│       ├── dev.json            # 개발 세트 원본
│       ├── test.json           # 평가 세트 원본
│       └── private_test.json   # 사용 안 함 (정답 없음)
│
├── scripts/
│   ├── prepare_data.py         # 1단계: 데이터 가공 (100문항 생성)
│   └── drop_excluded.py        # 2단계: 정보 부족 8문항 제외 (D03) → 92문항
│
├── data_processed/             # drop_excluded.py 출력(2단계 결과). 확정 후 수정 금지
│   ├── eval_questions.jsonl    # 에이전트 입력 92문항 (qid, question, text, table)
│   ├── eval_answers.jsonl      # 채점용 정답·라벨 92문항
│   ├── dev_questions.jsonl     # 개발용 입력 30문항
│   ├── dev_answers.jsonl       # 개발용 정답 30문항
│   ├── unans_review.csv        # 정보 부족 12문항 검수표 (팀원 2명)
│   └── manifest.json           # 시드, ID 대응표, 원본·출력 SHA-256
│
├── agents/                     # (다음 단계) 공통 도구 + P0, P1, M−B, M−A, M
├── scoring/                    # score.py (채점기), test_score.py
├── results/                    # (실험 후) {조건}_run{n}.jsonl
└── reports/                    # (분석 후) 표, 그래프
```

에이전트 코드는 `*_questions.jsonl`만 읽고, 채점 코드는 `*_answers.jsonl`과 `results/`만 읽는다.

## 실행 (Colab)

```python
%cd /content
!git clone https://github.com/czyssrs/FinQA.git finqa-agent/FinQA
%cd /content/finqa-agent
# scripts/prepare_data.py 를 업로드한 뒤
!python scripts/prepare_data.py --finqa_dir FinQA --out_dir data_100                      # 1단계: 100문항
!python scripts/drop_excluded.py --in_dir data_100 --out_dir data_processed_check          # 2단계: 92문항
```

2단계 출력(`data_processed_check/`)이 저장소의 `data_processed/`와 같은지 해시로 확인한다(아래).

### 재현 절차와 해시 확인

`data_processed/`는 **2단계**를 거쳐 만들어진다. 같은 설정이면 각 단계의 출력은 항상 같다.

1. `prepare_data.py` → 평가 100문항(단일 40, 다단계 40, 정보 부족 20)
2. `drop_excluded.py` → 정보 부족 8문항(E003, E056, E057, E089, E030, E053, E079, E086) 제외, 평가 **92문항**(40/40/12)

- 저장소의 `data_processed/`는 **2단계 결과**다. `manifest.json`의 `output_sha256`이 그 해시다. 팀원끼리 이 해시를 비교해 같은 평가 세트인지 확인한다.
- **`prepare_data.py`만 다시 돌리면 100문항(1단계) 해시가 나온다.** 이것은 `manifest.json`의 `exclusions.previous_output_sha256`(`eval_questions.jsonl`, `eval_answers.jsonl`, `unans_review.csv` 3개)과 비교한다. dev 두 파일은 두 단계 모두 같다.
- `manifest.json`에는 1단계 실행 시각(`created_at`)이 들어 있어 파일 전체 해시는 다시 돌릴 때마다 다르다. 비교 대상은 `output_sha256` 값이다.
- Windows에서 `prepare_data.py`를 돌리면 `manifest.json`이 CRLF로 저장되어 `drop_excluded.py`가 서식 검사에서 멈춘다. Colab(Linux)에서 실행한다(D01).
- 제외한 문항의 qid(E003 등)는 다시 매기지 않아 빈 번호가 있다. 검수 기록과 대응을 유지하기 위해서다.
- 줄바꿈이 바뀌면 해시가 어긋난다. `.gitattributes`가 `data_processed/`를 변환하지 않도록 지정한다. 이 설정이 생기기 전에 이미 클론한 폴더는 `git checkout -- data_processed`로 다시 받아야 한다(로컬에 고친 파일이 없을 때만).

## 가공 규칙 요약

| 단계 | 규칙 |
|---|---|
| 본문 | 구두점만 있는 문장 제거(원본 번호 유지). 깨진 문자 복원: 2019s→’s, 201c/201d→“ ” |
| 표 | 모든 행에 table_0부터 원본 번호. 데이터 칸의 "2014"/"$ 2014"는 "—"(값 없음)으로 치환. 계산식이 2014를 쓰는 문항은 예외 |
| 라벨 오류 | 사람이 쓴 답(answer)과 정답값(exe_ans)이 어긋나는 문항은 추출 후보에서 제외 (×100, ÷100, 반올림 허용) |
| 평가 세트 | test에서 단일 40 + 복합 40 + 정보 부족 20, 시드 42. 이후 정보 부족 8문항을 제외해 **92문항**(정보 부족 12, D03) |
| 정보 부족 | 평가 80문항과 겹치지 않는 test 문항에서 정답 근거(gold_inds) 행·문장 삭제. 지워도 계산 숫자가 문서에 모두 남는 문항은 제외 |
| 개발 세트 | dev에서 단일 15 + 복합 15 |
| ID | 질문 파일은 익명 qid(E001~, D001~)만. 원본 FinQA id는 정답 파일과 manifest에만 |

## 파일 형식

### `*_questions.jsonl` (에이전트 입력)
```json
{"qid": "E001",
 "question": "what was total rent expense for fiscal years 2010 to 2012 , in millions?",
 "text": [{"id": "text_0", "part": "pre", "sent": "abiomed , inc ."}],
 "table": [{"id": "table_0", "cells": ["fiscal year ending march 31,", "operating leases ( in $ 000s )"]},
           {"id": "table_1", "cells": ["2013", "1473"]}]}
```
- `text[].id`, `table[].id`가 에이전트가 인용하는 출처 ID다. FinQA `gold_inds`와 같은 체계다.
- `table_0`은 보통 열 이름(헤더)이지만, 헤더 없이 첫 행부터 데이터인 표도 있다.

### `*_answers.jsonl` (채점·분석)
| 키 | 내용 |
|---|---|
| qid / finqa_id | 익명 번호 / FinQA 원본 id |
| type | single, multi, unanswerable |
| answer_type | number, yes_no, unanswerable |
| exe_ans | 정답값 (정보 부족은 null) |
| is_percent | 퍼센트 문항. FinQA는 퍼센트를 0.25로도 25로도 저장하므로 채점 때 ×100, ÷100 모두 허용 |
| answer_text | 사람이 쓴 반올림 정답 |
| program, n_steps | 정답 계산식, 단계 수 |
| gold_inds, evidence_loc | 정답 근거 ID, 근거 위치(table/text/both) |
| uses_const | 계산식에 문서에 없는 상수(const_100 등) 사용 여부 |
| removed_evidence, source | 정보 부족 문항에서 지운 근거, 원본 정답 정보 |

## 채점

규칙은 [D04, D05](docs/decisions.md)를 따른다. 표준 라이브러리만 쓰고 LLM을 호출하지 않는다.

```bash
python scoring/score.py --answers data_processed/eval_answers.jsonl results/P0_run1.jsonl
python -m unittest discover -s scoring -v      # 채점기 테스트
```

- 답할 수 있는 문항: 정답값 대비 상대오차 1% 이내, 또는 원본 사람 답과 정확히 같은 값이면 정답. 퍼센트 변환(×100, ÷100)은 `is_percent` 문항에만 적용한다. 사람 답으로만 맞은 문항 수를 따로 보고한다.
- 정보 부족 문항: `status`가 `insufficient_evidence`여야 정답. 근사 답변과 부분 점수는 없다.
- 오거절률 = 답할 수 있는 문항 중 `insufficient_evidence`로 답한 비율. `failed`는 오답이지만 오거절로 세지 않고 따로 센다.
- 결과 파일은 한 줄에 한 문항이다. 기본 필드는 `qid`, `status`, `answer`(홍종찬 님 `feat/agent-harness`의 `AgentResult`와 같은 이름)이고, `{"qid": ..., "result": {"status": ..., "answer": ...}}`처럼 한 겹 감싸도 된다. 결과 파일 형식이 합의되면 `--qid_field` 등으로 맞추거나 기본값을 고친다.
- 결과에 없는 qid는 `failed`로 채점하고 경고한다(`--strict`면 오류). 정답 파일에 없는 qid나 중복 qid는 항상 오류다.
- 출력에 정답 파일의 sha256이 찍힌다. 결과를 표로 옮길 때 같은 데이터 버전인지 확인하는 용도다.
