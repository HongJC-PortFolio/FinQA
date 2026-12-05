# 4번 안건 보충: dev 드라이런 failed 30건 로그 분석과 수정 범위 제안

[pre_main_run_decisions.md](./pre_main_run_decisions.md) 4번("P1+A, P1+B, M의 failed 처리 범위")에서 미확인으로 남겼던 **개별 failed 출력 30건**을 실제 드라이런 로그에서 전수 확인하고, 본실험 전에 팀이 합의해 고칠 범위를 정리한 논의용 초안이다.

- **분석 대상:** 2026-12-05 Colab T4 dev 드라이런(`Drive 06_기말프로젝트/지능형소프트웨어/dev_dryrun/export_full_20261205_105342/results.jsonl`, `analysis_full_20261205_105342/analysis.json`) 중 `P1+A` 9건, `M` 9건, `P1+B` 12건(총 30건).
- **원칙:** dev 30문항 출력만 읽었으며 평가셋(`eval_*`)은 열지 않았다. 아래 수정 범위는 **제안(미합의)**이며 팀 합의 전에는 코드를 바꾸지 않는다.

---

## 핵심 요약

1. **`P1+B` 정답률 0%의 주원인은 모델 풀이 실패보다 검증기·수정 단계의 오탐과 버그다.**
   - `P1`은 `failed` 0건, 정답 6건(`D002, D021, D023, D024, D029, D030`)이었다.
   - 이 중 **4문항(`D021, D023, D024, D029`)은 `P1+B`도 정답 수치까지 계산했고**(`D002`도 부호만 반대인 `-296048` 계산), 모두 검증기(`check_inputs`)·수정(`repair`) 단계에서 `failed`로 종료됐다.
2. **`P1+B`의 수정(`repair`) 단계에서 두 가지 구조적 문제가 확인됐다.**
   - `execute_plan` 검증 실패 3건(`D004, D010, D014`)은 모두 `b_tool`의 **스키마 불일치** 때문에 `schema_validation_failure`로 끝났다.
   - `repair_validation_failed` 8건 중 **6건(`D006, D016, D021, D023, D024, D029`)은 수정 턴에서 모델이 직전 JSON을 한 글자도 바꾸지 않고 그대로 반복**했다.
3. **`P1+A`와 `M`은 1차 출력이 동일한 7건이 실행 전에 JSON·스키마 마찰로 탈락했다.**
   - `M`에서 실제 자동 수정(`repair`)이 발동한 6건 중 **4건(`D008, D016, D020, D021`)은 정상 복구**됐고, 실패한 2건도 끝 백틱(```` ``` ````) 1개(`D030`)와 `unit:"fraction"` 검증 거부(`D024`)가 원인이었다.

---

## 1. 조건별 failed 30건 전수 원인 분류

### 1-1. `P1+B` failed 12건 (정답률 0.0%)

| 원인 유형 | 건수 | 문항 | 로그에서 확인한 실제 내용 |
|---|---:|---|---|
| **① 단위 검증 과잉 엄격** | **5건** | `D002`*, `D016`, `D017`, `D021`*, `D024`* | • `D017`: 모델이 `"dollars"`를 냈는데 검증기가 `"$"`와 다르다며 실패 처리([`numbers.py:29-30`](../agents/tools/numbers.py#L29-L30)에 `dollars ↔ $` 별칭 없음). 수정 턴에서 부호까지 뒤집혀 재실패.<br>• `D016`, `D021`*: `"million"` vs `"$ million"` 불일치. 수정 턴에서도 동일 JSON 반복.<br>• `D002`*: `"thousand dollars"` vs `"$"` 불일치 → 수정 시도 중 `evidence_ids` 앞 따옴표 1개 누락(`repair_output_failure`).<br>• `D024`*: 정답 비율 `0.03127833...`에 `"unit":"portion"`을 붙였다가 `dimensionless` 위반으로 거부. 수정 턴에서도 동일 JSON 반복. |
| **② 수치 `1e-12` 비교·퍼센트 변환 거부** | **3건** | `D006`, `D023`*, `D029`* | • **`D023`***(`P1`·`P1+A`·`M` 모두 정답): `7673266 * 81.77`의 정확한 값은 `627442960.82`지만 Python float 실행 결과가 `627442960.8199999`(정확히 **1 ULP**, 차이 `1.19e-7`, 상대오차 `1.9e-16`)였다. [`numbers.py:101-122`](../agents/tools/numbers.py#L101-L122)의 절대 상한(`RESULT_ABS_CAP = 1e-12`)이 큰 수의 1 ULP보다 작아서, 모델이 쓴 정확한 값 `627442960.82`를 `answer_mismatch`로 거부했다.<br>• `D006`, `D029`*(`P1`·`P1+A`·`M` 정답): `execute_plan`에서 `divide`만 수행(`0.13153478...`)한 뒤 최종 답을 `×100` 퍼센트(`13.153478... %`)로 적자 `answer_mismatch`로 거부. 수정 턴에서도 동일 JSON 반복. |
| **③ `b_tool` 수정 스키마 충돌 (구현 버그)** | **3건** | `D004`, `D010`, `D014` | 3건 모두 동일 패턴: `P1+B`는 ReAct(`{"action":"..."}`) 계약만 학습한 상태인데, `execute_plan` 검증 실패 시 [`strategies.py:137-146`](../agents/strategies.py#L137-L146)가 갑자기 `PlannedResponse`(`{"kind":"plan",...}`) 스키마를 요구한다. 모델이 3건 모두 `{"action":"final","result":{...}}`로 응답해 `schema_validation_failure`로 종료됐다. |
| **④ 모델 계획 생성 오류** | **1건** | `D022` | binary `add`에 피연산자 5개를 입력(`arity` 오류). 수정 턴에서도 동일하게 5개를 입력해 재실패. |

- 표에서 `*`는 `P1`에서 정답(`correct_tol`)이었던 문항이다.
- `P1+B`에서 `repair_validation_failed`로 끝난 8건 중 **6건(`D006, D016, D021, D023, D024, D029`)은 수정 턴 출력이 직전 출력과 바이트 단위로 완전히 같았다.** [`verification.py:34-38`](../agents/verification.py#L34-L38)가 수정 지시·전체 근거·중첩 오류 목록·JSON Schema를 한 줄짜리 거대한 JSON(`{"repair_request": ...}`)에 담아 보내는 구조라, 7B 모델이 어떤 필드를 고쳐야 하는지 파악하지 못하고 이전 응답을 그대로 반복한 것으로 보인다.

---

### 1-2. `P1+A` (9건) 및 `M` (9건) failed 전수 분류

`P1+A`와 `M`은 1차 계획 프롬프트가 같고 greedy 설정(`do_sample=False`)이므로, **7건(`D005, D006, D007, D010, D012, D017, D028`)은 두 조건이 완전히 같은 원문 출력으로 실행 전에 탈락**했다.

| 원인 유형 | `P1+A` | `M` | 문항 | 로그에서 확인한 실제 내용 |
|---|---:|---:|---|---|
| **① JSON 끝에 ```` ``` ````만 붙임** | 1 | **2** | `D017`, `D030`(M 수정) | 유효한 JSON 끝에 닫는 백틱 ```` ``` ````만 붙어 `Extra data` 실패([`output_parser.py:47-51`](../agents/output_parser.py#L47-L51)는 시작 ```` ``` ````이 없으면 코드 블록으로 인식하지 않음). `M`의 `D030`은 `unit:"million"` → `"$"` 수정에 성공하고도 끝 ```` ``` ```` 때문에 실패했다. |
| **② JSON 문법 깨짐** | 2 | 2 | `D005`, `D028` | `D005`는 두 번째 step 앞 `{`와 `]` 위치 오류, `D028`은 `constant` 안에 `"unit":"%"`를 넣고 `}`를 하나 더 닫음. |
| **③ 사소한 스키마 위치·태그 혼동** | 4 | 4 | `D006`, `D007`, `D010`, `D012` | • `D006`: `"unit":"percent"`를 최상위가 아니라 `plan` 내부에 넣어 `extra_forbidden`.<br>• `D007`: 표 근거 피연산자 `kind`에 `"document"` 대신 `"table"`을 기입.<br>• `D010`: `constant` 피연산자 안에 `"unit":"euro"`를 넣어 `extra_forbidden`.<br>• `D012`: 최상위 `kind`에 `"plan"` 대신 `"planned_response"` 기입(프롬프트에 덤프된 Pydantic 스키마의 `"title": "PlannedResponse"` 영향으로 보임) + `constant.unit`. |
| **④ `operator:"document"` 오류** | 2 | **1** | `D008`, `D024` | • `D008`: `P1+A`는 `plan_execution_failed`였으나, **`M`에서는 B 수정이 정상 복구해 `answered`로 완료.**<br>• `D024`: **`M`에서 B 수정이 `operator:"divide"`로 고쳐 정답 수치(`0.03127833...`)까지 계산했으나, `unit:"fraction"` 때문에 재검증에서 `final_unit_mismatch`로 실패.** |

---

## 2. 팀이 정해야 할 구체적 수정 범위 (제안)

전략의 본질(**A = 1회 일괄 계획, B = 결정적 검증 + 문항당 최대 1회 수정**)은 그대로 두고, 로그에서 확인된 **구현 버그·포맷 마찰·명백한 오탐 5가지**로 수정 범위를 한정하는 방향을 제안한다.

### 수정 제안 항목 (5개)

| # | 대상 파일 | 수정 내용 (제안) | 해결 기대 건수 (dev 기준) | 성격 |
|---|---|---|---|---|
| **4-1** | [`agents/strategies.py:137-146`](../agents/strategies.py#L137-L146) | `P1+B` `b_tool`의 `execute_plan` 수정 단계가 `PlanResponse`(`kind:"plan"`) 대신 `P1+B`가 원래 사용하는 형식(예: `execute_plan` `PlanArgs` 또는 명확히 안내된 단일 스키마)과 일치하도록 수정 | `P1+B` 3건 (`D004, D010, D014`) | 구현 버그 |
| **4-2** | [`agents/verification.py:34-38`](../agents/verification.py#L34-L38) | `request_repair`를 거대한 단일 JSON 덩어리 대신, 이미 대화에 있는 근거·장황한 스키마 중복을 줄이고 **"실패 사유와 수정해야 할 필드"를 읽기 쉬운 짧은 지시문**으로 전달하도록 정리 | `P1+B` 동일 JSON 반복 6건 완화 (`D006, D016, D021, D023, D024, D029`) | 프롬프트/인터페이스 버그 |
| **4-3** | [`agents/tools/numbers.py`](../agents/tools/numbers.py), [`agents/tools/check_inputs.py`](../agents/tools/check_inputs.py) | 명백한 오탐 수정 및 정책 확정:<br>① **`same_calculated_number`**: 큰 수의 1 ULP 표현 오차(`D023`: `627442960.8199999` vs `627442960.82`)를 오답 처리하지 않도록 `RESULT_ABS_CAP`과 ULP 조건 점검<br>② **단위 별칭**: `$` ↔ `dollar`/`dollars`/`USD` 동일 단위 매핑 추가 (`D017`)<br>③ **(팀 선택 필요)** 무차원 비율의 `portion`/`fraction`, `million` vs `$ million`, `divide` 후 최종 답 `×100` 퍼센트 표기를 `error`(강제 실패)로 유지할지, 일부를 `unverifiable`(`partial`)로 둘지 결정. **`×100` 퍼센트 표기는 `%` 단위를 붙였을 때만 같은 값으로 보기로 확정됨 → [D07](./decisions.md)** | `P1+B` 최대 7~8건 + `M` 1건 (`D024`) | 오탐 버그 + 정책 합의 |
| **4-4** | [`agents/output_parser.py:46-52`](../agents/output_parser.py#L46-L52) | 시작 ```` ``` ```` 없이 JSON 끝에만 닫는 ```` ``` ````이 붙은 경우 trailing fence만 보수적으로 제거 허용 (다중 JSON·주변 설명·잘린 JSON은 계속 실패 유지) | `P1+A` 1건 (`D017`), `M` 2건 (`D017, D030`) | 포맷 마찰 |
| **4-5** | [`agents/plan_once.py:17-25`](../agents/plan_once.py#L17-L25), [`agents/prompt_policy.py:50-57`](../agents/prompt_policy.py#L50-L57) | `PlanResponse` 프롬프트에서 혼동을 부르는 장황한 raw `model_json_schema()`(`PlannedResponse` title 등)를 간결하게 정리하고, ① `kind`는 `"plan"`만(not `"planned_response"`), ② 피연산자 `kind`는 표여도 `"document"`(not `"table"`), ③ `unit`은 최상위에만 두고 `plan`·`constant` 안에 넣지 말 것 명시 | `P1+A`·`M` 각 최대 4건 (`D006, D007, D010, D012`) | 프롬프트 명확화 |

### 고치지 않을 것 (합의선)

- **`P1+A`에 계산·검증 자동 재시도 루프를 추가하지 않는다.** (전략 A의 "1회 일괄 계획" 절제 정의를 훼손함. 단, JSON 문법 깨짐 자체를 대상으로 한 공통 형식 재시도나 제약 디코딩 도입 여부는 [discussions.md](./discussions.md)의 **Q12**에서 별도 안건으로 함께 판단한다.)
- **`B`의 "문항당 최대 1회 수정" 상한과 공통 예산(LLM 8 / Tool 8)을 바꾸지 않는다.**
- **`D022`(`add` 피연산자 5개) 같은 실제 모델 계획 오류나 연도·항목 선택 실수를 코드로 보정하지 않는다.**
- **dev 특정 문항의 수치·표현에 맞춘 예시나 힌트를 프롬프트에 넣지 않는다.**
- **파서나 정규화가 계산 계획 내부(피연산자·연산자·수치)를 임의로 수정하지 않는다.**

### 수정 종료 기준 (제안)

- 위 합의 항목을 반영한 뒤 **dev에서 1회 재실행**하여 다음을 확인하면 동결한다(수치 최적화 반복 금지):
  1. 합의한 원인 분류(4-1~4-5)가 의도대로 해소되었는지
  2. `P1+B`가 `P1`에서 맞힌 문항을 검증기 오탐·수정 버그로 불필요하게 `failed` 처리하지 않는지
  3. (권장 참고선) 포맷·파싱 기인 `failed`가 10% 이하(dev 30문항 중 3건 이하)인지
- 본실험 보고서에는 [pre_main_run_decisions.md](./pre_main_run_decisions.md) 제안대로 **정답률과 `failed` 비율을 항상 나란히 표기**한다.

---

## 3. 팀 논의에서 정할 체크리스트

1. **4-1 ~ 4-5 반영 여부 확정** — 특히 **4-3 ③**(비율 단위 `portion`/`fraction`, `million` vs `$ million`, 최종 답 `×100` 퍼센트 표기를 `check_inputs`에서 `error`로 둘지 `partial`로 둘지)
2. **수정 담당자 지정** — 에이전트 하네스·도구 담당자 확인
3. **재확인 범위** — dev 30문항만으로 확인할지, D06(`dev_unans` 10문항) 사람 검수를 먼저 끝내고 40문항으로 함께 확인할지
4. **반영 후 기록** — 합의된 항목을 [decisions.md](./decisions.md)에 D번호로 기록하고, [pre_main_run_decisions.md](./pre_main_run_decisions.md) 4번에서 이 문서를 링크
