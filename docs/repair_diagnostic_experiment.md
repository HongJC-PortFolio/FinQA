# 전략 B 독립 오류 수정 능력 진단 실험

M의 성능을 올리는 실험이 아니라, **Qwen이 잘못된 계산 계획을 고치지 못하는 원인**을 나누어 보는 독립 진단 실험이다. 운영 코드(M, A1_B5, 검증기, 스키마, 계산기, 프롬프트)는 바꾸지 않고 가져다 쓴다. 결과는 M의 최종 성능·비용과 섞어 보고하지 않는다.

- Phase 1: 합성 데이터, 오류 주입, R0/R1/R2 입력 구성, CPU 검증
- Phase 2: 고정 데이터 파일, 중립 진단 지시문, C0 조건, GPU Runner, 분석 CSV, Colab 노트북 21/22, Fake 엔진 CPU 검증
- 실제 GPU 실행은 사용자 승인 후 Colab에서 진행한다.

## 조건 (총 260회, 실행마다 LLM 정확히 1회)

| 조건 | 대상 | 입력 | 호출 |
|---|---|---|---|
| C0 | 70문항 전체 | A1 최초 프롬프트 + 전체 근거(`read_evidence`), 검색 없음 | 최초 계획 생성(`plan_response` 문법). 실행 후 check_inputs는 기록만, Repair 없음 |
| R0 | 오류 60문항 | 같은 문맥 + 사전 생성 오류 계획 + 실행·검증 관찰 + 중립 검토 지시 | Repair 1회(B5 계약, `planned_or_insufficient_response_arity`) |
| R1 | 오류 60문항 | R0 + 오류 위치·유형 | Repair 1회 |
| R2 | 오류 60문항 | R1 + 근거 대응 정보(출처 행·열, 연도, 단위, 값 존재 여부) | Repair 1회 |
| CTRL | 정상 10문항 | R0와 같은 형식(정상 계획, 진단 블록 없음) | Repair 1회 |

- C0 출력은 R 조건의 최초 계획으로 쓰지 않는다. R0/R1/R2는 같은 사전 생성 오류 계획을 공유하고, 입력 차이는 진단 블록 하나뿐이다.
- R 조건은 검증 결과와 무관하게 Repair를 1회 강제한다. 운영 M이라면 Repair가 일어났을지는 `would_repair_in_m`으로 기록한다.
- R1·R2의 정보는 합성 데이터를 만들 때 아는 **진단용 Oracle 정보**이며, 운영에서 자동 생성할 수 있다고 가정하지 않는다. 정답, 올바른 계산식, 올바른 피연산자 값은 어느 조건에도 주지 않는다.
- R2에서도 고치지 못하면 모델 또는 Repair 응답 계약의 수정 능력 한계로 본다.

## 파일

| 파일 | 역할 |
|---|---|
| `experiments/repair_diagnostic/synthetic.py` | 가상 금융 데이터, 정상 계획, 독립 기대 정답, 오류 1개 주입, R1/R2 진단 문장 (Phase 1, 변경 없음) |
| `experiments/repair_diagnostic/data.py` | 고정 데이터 쓰기(1회)·읽기·해시 검증·재생성 일치 확인 |
| `experiments/repair_diagnostic/data_v1/` | `inputs.jsonl`(모델 입력용), `evaluation.jsonl`(평가 전용), `manifest.json` |
| `experiments/repair_diagnostic/feedback.py` | 공통 문맥, 중립 진단 지시문, Repair 요청, Repair 후 실행·재검증·B5 수용 규칙 |
| `experiments/repair_diagnostic/runner.py` | GPU Runner(저장·재개·무결성), 기존 `runner_storage` 형식 재사용 |
| `experiments/repair_diagnostic/scoring.py` | 실행별 판정(형태 제거/실제 수정/새 오류/후보·수용 정답/단위), C0 계획 진단 |
| `experiments/repair_diagnostic/analysis.py` | 분석 CSV 13종 |
| `notebooks/21_Repair_Diagnostic_Runner.ipynb` | Colab T4 Runner (Smoke 6회 → 정식 260회) |
| `notebooks/22_Repair_Diagnostic_Analysis.ipynb` | Colab CPU 분석 |
| `tests/test_repair_diagnostic.py`, `tests/test_repair_diagnostic_runner.py` | CPU 검증 (Fake 엔진) |

## 고정 데이터

- seed `20261217`, 70문항(7그룹 × 10), 데이터 SHA-256 `3355e8f4ab6f2a2c206d92e3e965ccf2cd53e0bd5d9ac41c832856eccadf4f38`(Phase 1과 동일).
- `data_v1/`에 한 번 쓰고 이후에는 검증만 한다. 파일 해시는 줄바꿈을 LF로 맞춘 뒤 계산한다(Windows·Colab 동일). 해시나 재생성 결과가 다르면 중단하며, 결과를 본 뒤 문항을 고치지 않는다.
- `inputs.jsonl`: qid, QuestionInput, 사전 생성 최초 계획, R1/R2 진단 문장. Runner는 이 파일만 연다.
- `evaluation.jsonl`: 그룹, 템플릿, 근거 형태, 정상 계획, 기대 정답, 주입 오류 정보. 분석에서만 연다.
- 모든 회사명·값·문장·표는 seed로 생성한다. FinQA dev/eval 문항·수치·문장·gold program은 읽지도 복제하지도 않는다.
- 근거 형태(열=연도 표, 행=연도 표, 문장) 그룹별 4/3/3, 단일 5 + 다단계 5. 비율 문항의 정상 계획은 단위 없는 비율로 답한다(D07: 0.12와 `12 %`는 같은 답).

### 오류 유형과 주입 방식

정상 계획을 먼저 만들고 원인 오류 하나만 넣는다. 오류 계획의 답은 기대 정답과 2% 넘게 다르다.

| 그룹 | 주입 |
|---|---|
| year_selection | 같은 항목의 다른 연도 값 (근거에 실제로 있음) |
| item_selection | 같은 연도의 다른 항목 값 (근거에 실제로 있음) |
| formula | 핵심 단계 연산자 교체 (add↔subtract, divide→subtract) |
| operand_order | subtract·divide 단계 피연산자 순서 교체 |
| unit_scale | 배율 환산 오류 (100·1,000,000으로 나눔, 곱함, 환산 생략) |
| value_not_in_evidence | 인용 값을 근거에 없는 값으로 변경 |
| control | 정상 계획 그대로 (LLM에 정상이라고 알리지 않음) |

기존 검증기 기준 검출: 오류 60문항 중 **검출 13 / 미검출 47**(분석 시 다시 계산해 확인). 검출 = 오류 계획이 failed이고 같은 문항의 정상 계획에는 없는 오류 코드가 있음.

## 공통 문맥과 Repair 입력

1. A1 최초 프롬프트(`variant_messages(question, 'A1')`)
2. `read_evidence`로 모든 원본 근거를 한 번에 읽은 관찰(검색 없음, 추가 검색·조회·LLM 호출 없음)
3. (R·CTRL) 사전 생성 최초 응답을 assistant 메시지로 추가 → `parse_response` → `execute_plan` → `check_inputs`(B5의 CHECK_OPTIONS)
4. (R·CTRL) 기존 `request_repair`로 Repair 1회: B5 계약 `PlannedOrInsufficientResponse`, 문법 `planned_or_insufficient_response_arity`, 전환 허용 `insufficient_evidence`
5. Repair 후 `parse_response` → 종류 규칙 → `execute_plan` → `check_inputs` → B5 수용 규칙(재검증 failed면 `repair_validation_failed`로 실패 처리)

### 진단 전용 중립 지시문 (진단 R0 ≠ 운영 B5)

운영 B5 지시문은 현재 응답에 오류가 있다고 단정한다. 진단에서는 정상 대조군과 미검출 문항에도 Repair를 강제하므로, B5 프롬프트 빌더의 출력에서 아래 문구만 정확히 1회씩 치환한다(`feedback.NEUTRAL_REPLACEMENTS`). `agents/verification.py`와 운영 B5 프롬프트는 바꾸지 않는다.

| 운영 B5 | 진단 |
|---|---|
| `ONE REPAIR ONLY` / `Correct the listed failures. Return the ENTIRE corrected response…` | `ONE REVIEW ONLY` / `Review the current calculation plan against the question, the supplied evidence and the feedback below. Preserve the plan if it is correct; otherwise correct the identified issues. Return the ENTIRE response…` |
| `FAILURES AND AFFECTED FIELDS` | `AUTOMATIC CHECK FEEDBACK` |
| `CURRENT TARGET (contains the errors; do not blindly repeat it)` | `CURRENT RESPONSE (to be reviewed)` |
| `…correct the existing response using that evidence.` | `…keep the existing response if it is correct; otherwise correct it using that evidence.` |
| `(1) The entire corrected calculation:` | `(1) The entire calculation, unchanged if correct, otherwise corrected:` |
| `Return every step of a corrected plan in order;` | `Return every step of the plan in order;` |

출력 계약, 전체 응답 반환, 근거 제한, 제약 디코딩, 계산기 규칙 문장은 그대로다. 같은 중립 지시문을 R0/R1/R2/CTRL에 동일하게 쓴다. Phase 1의 `REVIEW REQUEST` 블록(failed가 아닌 문항에만 추가)은 중립 지시문으로 대체되어 제거했다.

## 판정 지표

정답 판정은 수치 비교(상대 1%, D04 첫 기준; 비율↔퍼센트 동치, D07)이며 JSON 일치를 쓰지 않는다. 공식 D04 채점기는 사용·수정하지 않는다.

| 지표 | 뜻 |
|---|---|
| `repeated_initial` | 사전 생성 최초 응답을 그대로 반환 |
| `error_form_removed` | 주입 오류의 표면 형태(값·연산자·순서·환산)가 사라짐. 실제 수정의 근거가 아님 |
| `injected_error_fixed` | yes/no/unverifiable. 정상 관계가 복원됨(참조 값·근거 ID 복원, 참조 단계 복원, 올바른 환산, 또는 참조와 같은 문서 값으로 정답인 등가 계획). 다른 오답 값으로 교체, 문서 값을 상수로 적음(`document_to_constant`)은 no. 자동 판정이 어려우면 unverifiable + `manual_review` |
| `new_error_introduced` | 주입 오류는 고쳤지만 답이 틀림(다른 오류 추가). 대조군은 응답이 바뀌고 답이 틀림 |
| `candidate_answer_correct` | Repair 후 실행 결과가 기대 정답과 같음 |
| `accepted_answer_correct` | B5 정책으로 수용된 최종 결과가 정답(재검증 failed면 False) |
| `unit_status` | match/mismatch/missing/unverifiable (수치 판정과 별도) |

C0는 정답 여부 외에 파싱·계획 생성·정보 부족 전환·실행 성공, 근거 ID 선택, 문서 피연산자 값, 연도·항목 대응(`correspondence`), 연산자·순서, 단위, check_inputs 판정을 기록한다. C0는 형식·문법·프롬프트에 묶인 초기 계획 생성 결과이며 모델의 본질적 이해도를 측정하지 않는다.

## 측정 범위

- `run.metrics`: 한 실행의 전체(공통 문맥 도구 호출 포함). 토큰·LLM 지연·도구·검증 지연·총 시간·최대 문맥·GPU 메모리.
- `diagnostic.setup`: Repair 호출 전(사전 계획 실행·검증) 시간과 도구 수. history의 `repair_cost`: Repair 호출부터 끝까지.
- 합성 계획과 R1/R2 진단 문장 생성은 오프라인(data_v1)에서 끝났으며 어떤 비용에도 포함되지 않는다.
- warmup 1회는 결과에서 제외. 모델은 세션당 1회 로딩, seed 42 고정 무작위 순서, 실행별 seed, gc_cuda.

## 저장 (Runner)

- `DRIVE_ROOT/shard-*/`: 기존 `runner_storage` 형식(체크섬, 즉시 저장, writer lock). 한 Python 프로세스 = 한 shard. 재개 시 새 shard에 남은 실행만 수행.
- 실행 키 `(qid, 조건, 1)`. 설계 밖 키, 중복, 손상, 코드·데이터·프롬프트 정의·문법·모델 revision·설정 불일치는 오류로 중단.
- 실행 기록: 모델 입력 메시지, 원 출력, 최초 계획과 검증 보고서, 진단 블록, Repair 응답·실행·재검증, 종료 사유, 후보·최종 결과, 호출 수와 callback 일치, 기대 문법과 실제 문법, 토큰·지연·메모리, session ID, fingerprint, Git SHA, 데이터 SHA.
- 고정 revision `a09a35458c702b33eeacc393d103063234e8bc28`이 아니거나 제약 디코딩·제약 Repair·두 문법이 없으면 실행하지 않는다(대체 경로 없음).

## 분석 CSV

`condition_summary`, `per_run`, `by_error_type`, `by_detection`, `by_steps`, `by_layout`, `transitions`(C0–R0, R0–R1, R1–R2, C0–R2; 후보·수용 기준, 정확 McNemar), `control`, `form_vs_fix`, `candidate_vs_accepted`, `c0_diagnostics`, `integrity`, `cost`.

짝지은 설계: 같은 오류 60문항이 C0·R0·R1·R2에 반복되므로 260행을 독립 표본으로 해석하지 않는다. C0와 R의 차이는 최초 계획 출처와 프롬프트·문법이 함께 다르므로 단일 원인 효과로 해석하지 않는다. 대조군은 따로 보고한다.

## 알려진 한계

- 검색 단계를 생략하고 모든 근거를 읽힌다. 실제 M보다 근거 누락이 없고 문맥이 짧다.
- 근거가 작고 깔끔한 가상 표·문장이라 실제 FinQA보다 쉽다. 절대 수치보다 조건 간 차이를 본다.
- 진단 R0의 지시문은 운영 B5와 다르다(중립화). 운영 B5 Repair 성능으로 바로 옮겨 해석하지 않는다.
- unit_scale은 환산 단계가 있는 템플릿에만 넣을 수 있어 템플릿 구성이 다른 그룹과 다르다.
- C0의 연도·항목 대응 판정은 이 생성기의 표·문장 형식에 맞춘 규칙이다. 위치를 특정하지 못하면 `not_located`로 남긴다.
- `injected_error_fixed`의 자동 판정은 보수적이다. unverifiable 건은 수동 검토가 필요하다.
- 그룹당 10문항이라 유형별 비율의 불확실성이 크다.
