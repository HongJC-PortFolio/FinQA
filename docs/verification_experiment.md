# M 검증기·Repair 개선 비교 실험 (탐색적 후속 실험)

최초 프롬프트 비교 실험([prompt_experiment.md](prompt_experiment.md))의 후속입니다. 팀 확정 정책(D04~D12), 기존 결과 v1/v2/V3는 바꾸지 않습니다. 새 조건(B1~B9)은 M 실행 시 옵션을 명시했을 때만 켜집니다.

**예외: 괄호 수치 파싱 수정(`fb80673`, `agents/tools/numbers.py`)은 옵션이 아니라 공통 수정입니다.** 설명용 괄호 안의 수치(예: `(approximately $100)`)를 추출하도록 바뀌어, P1·P1+B·기본 M을 포함한 모든 조건에서 `check_inputs` 판정이 달라질 수 있습니다. 회계식 음수 `(100)`과 단위 라벨 `(USD 100)` 처리는 그대로입니다. 공식 결과 v1/v2/V3는 이 수정 이전 커밋에서 실행했으므로, 그 커밋에서 재현합니다.

## 조건

| 실험 ID | Agent | 최초 프롬프트 | 검증기 | Repair 프롬프트 | 결과 출처 |
|---|---|---|---|---|---|
| `P1` | P1 | 기존 ReAct | 기존 | 기존 | 13번 결과 재사용 |
| `A0_B0`, `A1_B0` | M | A0 / A1 | 기존 | 기존 | 13번 결과 `A0`, `A1` 재사용 |
| `A0_B1`, `A1_B1` | M | A0 / A1 | 개선 | 기존 | 15번 신규 |
| `A0_B2`, `A1_B2` | M | A0 / A1 | 개선(B1과 동일) | 절충형 | 15번 신규 |

- 신규 실행은 4조건 × (dev 30 + dev_unans 10) = 160회, 문항당 1회입니다. 비교 대상은 기존 결과를 포함해 총 280건입니다.
- B0은 새로 실행하지 않습니다. 현재 코드에는 괄호 수치 파싱 수정이 이미 들어 있으므로, 기존 저장 결과만 B0로 사용합니다.
- **B0 → B1** 비교에는 다음 두 변경이 함께 들어 있어 각각의 효과를 분리할 수 없습니다.
  - 설명용 괄호 안 수치 파싱 수정(`agents/tools/numbers.py`)
  - 화폐 생략 partial 처리
- **B1 → B2** 비교에는 여러 Repair 문구 변경이 함께 들어 있어, 문구 하나하나의 효과는 주장하지 않습니다.

## B1 — 화폐 정보만 생략한 경우 partial 처리

`check_inputs(..., currency_omission_partial=True)`로 켜며, 기본값은 `False`입니다. B1·B2에서 실행할 때 호스트가 `Session.check_options`로 이 옵션을 전달합니다. LLM이 보는 메시지나 도구 인자에는 들어가지 않습니다.

아래 조건을 **모두** 만족할 때만, 기존 `final_unit_mismatch`(error) 대신 다음 issue를 기록합니다.

- 기록 내용: `final_unit_unverifiable`(status `unverifiable`), `details={'reason': 'currency_omitted', 'expected', 'actual'}`
- 조건 1: 검증기가 확정한 단위가 정확히 `<화폐> <배율>` 두 토큰입니다.
  - 화폐와 배율은 `canonical_unit()`이 기존에 만들던 형태만 인정하며, 새 별칭은 추가하지 않았습니다.
  - 화폐: `$ € £ ¥ eur gbp jpy euro pound yen`
  - 배율: `thousand million billion`
- 조건 2: 모델이 제출한 단위를 `canonical_unit()`으로 정규화한 결과가 **그 배율 하나와 정확히 같습니다**. 예를 들어 `million`, `millions`, `Millions`가 해당합니다.

적용 범위:
- 계산 계획 경로와 직접 조회 경로(operand 경로, evidence_id만 있는 경로)에 같은 규칙을 적용합니다.
- 다른 오류가 하나라도 있으면 결과는 그대로 failed입니다.
- 다른 issue는 생략하거나 바꾸지 않습니다.
- 답변 문자열과 `AgentResult.unit`도 바꾸지 않습니다.

그대로 오류로 남는 경우:
- 다른 화폐: `EUR million`과 `$ million`
- 배율이 다름
- 배율이 빠짐: `$`
- 출처 단위에 배율이 없음: 출처 단위가 `$`
- 출처 단위에 화폐가 없음: 출처 단위가 `million`
- 단위가 없음: `None`
- 다른 단위가 추가됨: `million shares`

D07(비율↔퍼센트), 상수 검증, 원본 수치 검증 규칙도 바꾸지 않았습니다.

## B2 — 절충형 Repair 프롬프트

- 구현: `agents/verification_variants.py: compromise_repair_prompt`
- 대체 방식: 기존 `_repair_prompt`의 지시문을 **대체**합니다(덧붙이지 않음). `request_repair(prompt_builder=...)`를 통해 호출하며, 기본값은 `None`이고 이 경우 기존 프롬프트를 그대로 씁니다.
- 바뀌지 않는 것: Repair 발생 조건(최초 검증 failed), 최대 1회, 예산 예약, 재실행·재검증, 실패 종료(`repair_validation_failed`, `repair_execution_kind_changed`), `close_repair` 비용 기록은 기존 `verify_m`과 같습니다.

프롬프트 구성:
- **issue 그룹:** `Issue.status`에 따라 `ERRORS TO CORRECT` / `BLOCKED CHECKS` / `UNVERIFIABLE ITEMS`로 나눕니다.
  - 각 issue는 원래 dict 전체를 한 줄로 그대로 넣습니다(코드, 상태, 단계, 피연산자 위치, 근거 ID, details).
  - 그룹 안의 순서는 report 순서와 같고, 빈 그룹은 생략합니다.
- **`CORRECTION GUIDANCE`:** status가 `error`인 issue의 코드 가운데 아래 5개에 대해서만, 코드마다 한 번씩 넣습니다.
  - 해당 코드: `unsupported_operator`, `arity`, `value_mismatch`, `final_unit_mismatch`, `answer_mismatch`
  - 넣는 순서: 처음 나온 순서
  - 그 밖의 코드에는 지시를 추가하지 않습니다.
- **기존 요소 유지:**
  - `Available evidence IDs`
  - 응답 계약: Top-level fields/Required 목록과 annotation을 제거한 JSON Schema
- **direct 응답 대상:** 계획 전용 문장은 넣지 않습니다.
  - "reconstruct the plan" 대신 "select the document value that does"를 씁니다.
  - 점검 목록에서 연산자/참조 항목을 뺍니다.
- **넣지 않는 것:** 원래 질문과 근거는 기존 대화 history에 이미 있으므로 다시 넣지 않습니다.

## 재현성 기록

- `common.settings`: `prompt_variant`(A0/A1), `verification_variant`(B1/B2)
- `common.prompt`: 최초 프롬프트 원문과 SHA-256(기존과 같음)
- `common.verification`: `verification_definition()`
  - 조건과 `check_options`
  - `repair_prompt`(existing/compromise)
  - `repair_guidance_sha256`
  - `repair_sample_sha256`: 고정된 합성 입력으로 만든 Repair 문구의 해시
  - `parser_fix_applied`: 괄호 수치 파싱 수정이 실제로 동작하는지 확인한 결과. False이면 실행하지 않습니다.
- 그 밖에 기존 Runner가 기록하는 항목: commit, source hash, 모델·토크나이저 revision, 데이터 해시, seed·순서, 생성·제약 디코딩 설정, GPU·라이브러리, 세션

## 실행 — `notebooks/15_Verification_Experiment_Runner.ipynb` (Colab T4)

1. 실험 코드를 커밋해 push한 뒤, 그 커밋을 `COMMIT`에 넣습니다.
2. 먼저 `SMOKE = True`로 실행합니다.
   - 결과는 `..._smoke` 폴더에 저장됩니다.
   - 분할별 앞쪽 문항(dev 2개, dev_unans 1개)만 실행합니다.
   - 마지막 셀에서 다음 항목을 확인합니다.
     - 검증 상태
     - Repair 여부와 Repair 변경 유형
     - 화폐 생략 partial 건수
     - callback 일치
     - B1·B2 최초 원본 응답 일치
3. `SMOKE = False`로 정식 실행합니다(160회).
4. 끊겼을 때: `RESUME = True`로 다시 실행하면, 새 `shard-*`에 누락된 문항만 실행합니다(13번과 같은 방식).
   - 조건·프롬프트·검증 정의·코드·데이터가 다르면 오류를 내고 멈춥니다.

## 분석 — `notebooks/16_Verification_Experiment_Analysis.ipynb` (CPU)

실행 함수: `experiments.verification_analysis.analyze(repo, PROMPT_ROOT, DRIVE_ROOT, answers, output)`.
- `PROMPT_ROOT`: 13번 결과 루트이며 읽기만 합니다.
- `DRIVE_ROOT`: 15번 정식 결과 루트입니다.

shard가 여러 개이면 분석용 작업 폴더에서 기존 `merge`로 합칩니다. 원본 폴더는 바꾸지 않습니다.

| 출력 | 내용 |
|---|---|
| `final_performance` | 7개 조건의 최종 정확도, 일반·정보 부족 정확도, 오거절률, 실패율 / 평균 지연·토큰·LLM 호출·Tool 호출 / 최대 VRAM·최대 컨텍스트 / callback 불일치, 측정 coverage |
| `vs_p1` | P1 대비 각 M 조건: 같은 qid끼리 짝지은 정확도 차이, 정오답 전환, 지연·토큰·호출 수·VRAM·컨텍스트 변화와 감소율(M은 Repair 포함 전체 비용) |
| `pairwise` | B0→B1(A0, A1), B1→B2(A0, A1), A0→A1(B0, B1, B2) |
| `initial_performance` | 최초 답변 정확도, 출력 오류, 계산 성공률 |
| `verification_repair` | 최초 검증 상태 / 화폐 생략 partial 건수 / Repair 횟수·비율, 재검증 결과 / 정오답 전환 / Repair 추가 토큰·지연 / Repair 변경 유형 |
| `error_codes` | 단계별 오류 코드. 화폐 생략은 `reason=currency_omitted`로 따로 표시 |
| `per_question(.csv/.jsonl)`, `per_question_wide` | 문항별 최초·최종 결과 |
| `initial_identity` | B1과 B2(참고로 B0과 B1)의 최초 원본 응답, 최초 계획, 최초 검증 상태, 최초 오류 코드, Repair 발생 여부 일치 |
| `validation_crosstab` | 검증 상태와 공식 정오의 교차표 |
| `integrity`, `compatibility` | 누락 실행, callback 불일치, 측정 불완전 건수 / 기존 결과 재사용 호환성 |

**Repair 변경 유형**은 같은 실행에서 최초 `plan` 이벤트(repair=0)와 Repair `plan` 이벤트(repair=1)의 파싱된 구조화 응답을 비교해 정합니다.

| 유형 | 기준 |
|---|---|
| `identical` | 두 응답이 완전히 같음 |
| `unit_only` | 최상위 `unit`만 다름 |
| `plan_or_operand_changed` | 그 밖의 차이(계획·피연산자·직접 조회 값·응답 종류 변경) |
| `no_valid_repair_response` | Repair 응답을 파싱하지 못함 |

**재사용 호환성 기준:**
- 같아야 재사용하는 항목(다르면 오류):
  - 데이터: 질문·정답·manifest 해시와 qid
  - 모델·토크나이저 revision
  - 생성 설정
  - 제약 디코딩 정보(`compile_seconds` 제외)
  - 고정 실험 설정, loading, limits, measurement
- 별도 확인: 최초 프롬프트 해시는 `check_store`가 현재 A0/A1 원문과 대조합니다.
- 달라도 재사용하는 항목: commit, source hash, 라이브러리 버전, GPU·드라이버. 차이는 `soft_differences`에 기록합니다.

측정하지 못한 값은 0으로 채우지 않습니다. 평균에서 제외하고 측정된 건수(`measured_*`)를 함께 보고합니다.

## B3 — Repair에서 `insufficient_evidence` 전환 허용

기준선은 B1입니다. B1과 다른 점은 아래 두 가지뿐입니다.

1. **Repair 응답 계약**
   - 최초 응답이 `plan`이면 Repair는 `plan` 또는 `insufficient_evidence`, `direct`이면 `direct` 또는 `insufficient_evidence`만 낼 수 있습니다.
   - `plan`↔`direct` 전환, Tool 호출 응답, 새 응답 종류는 허용하지 않습니다.
   - 같은 조합을 세 곳에 똑같이 씁니다.

| 위치 | 구현 |
|---|---|
| 프롬프트 계약 | `agents/verification_variants.py`의 `PlannedOrInsufficientResponse`, `DirectOrInsufficientResponse`(기존 모델의 discriminated union) |
| XGrammar 문법 | `agents/constrained_decoding.py`의 `planned_or_insufficient_response`, `direct_or_insufficient_response`(기존 `PlannedResponse`/`DirectResponse`/`InsufficientResponse` 정의를 그대로 `anyOf`로 묶음) |
| Python 검사 | `verify_m`: 기존 `PlanResponse` 파싱 후, 원래 종류이거나 B3에서 허용한 `InsufficientResponse`가 아니면 기존과 같이 `repair_execution_kind_changed`로 실패 |

2. **Repair 프롬프트**
   - B1의 기존 `_repair_prompt`를 그대로 쓰고, 기존 `REQUIRED RESPONSE FORMAT`의 guidance 칸에만 두 가지를 넣습니다.
     - 근거 재검토 안내(`B3_RECHECK`): 계산 오류, 지원하지 않는 연산, 계획 작성의 어려움은 그 자체로 근거 부족이 아니라는 내용
     - 두 응답 형태 안내(`B3_SHAPES`)
   - 질문, 근거, 정보 부족 문항에 관한 정보는 다시 넣지 않습니다.

**`insufficient_evidence`로 전환한 뒤의 처리** (기존 `InsufficientResponse` 경로)
- `execute_node`가 `execution=None`으로 초기화하므로 `execute_plan`을 다시 호출하지 않습니다.
- 최초 계획의 실행 결과는 새 응답에 연결되지 않습니다. 재검증 `check_inputs`는 `plan=None`, `direct_operand=None`으로 호출합니다.
- 재검증 결과는 기존 정책대로 `nonanswer_unverifiable`(partial)이며, passed로 강제하지 않고 추가 Repair도 없습니다.
- `close_repair`가 비용을 기록합니다.
- 최초 계획과 실행 기록은 history에 그대로 남습니다. 남는 것은 `plan` 이벤트(repair=0), `initial_result`, 최초 `execute_plan` 도구 이벤트입니다.

**바뀌지 않는 것**
- 최초 계획 입력, 검증기, Repair 발생 조건, 횟수·예산, 재검증·실패 정책은 B1과 같습니다.
- B1/B2의 검증 정의는 키와 값이 이전과 같아 기존 저장 결과를 그대로 재사용합니다.

**문법 추가의 영향**
- 엔진은 모든 문법을 미리 컴파일하므로, 이 커밋 이후의 모든 엔진 메타데이터 `schemas`에 새 문법 2개가 추가됩니다.
- 기존 7개 문법은 바뀌지 않았습니다(`BASE_SCHEMA_NAMES`).
- 분석의 호환성 검사는 기존 7개만 hard check로 비교하고, 전체 목록은 `soft_differences`의 `constrained_schemas`로 기록합니다.

**실행과 분석**
- `notebooks/17_Verification_B3_Runner.ipynb`: 신규 80회. 15번과 같은 루트의 `A0_B3`/`A1_B3` 폴더에 저장합니다.
- `notebooks/18_Verification_B3_Analysis.ipynb`: P1, B0, B1, B2, B3를 비교합니다. 출력 위치는 `analysis/b3_v1`입니다.

**분석 지표 추가**
- `repair_change`
  - 응답 종류가 바뀌면 `plan_to_insufficient_evidence` / `direct_to_insufficient_evidence`로 따로 집계합니다. 계획 변경이나 파싱 실패로 세지 않습니다.
  - B0~B2에서는 문법이 종류 변경을 막으므로 해당 건수가 0이고, 기존 집계는 그대로입니다.
- `verification_repair`에 추가된 열

| 열 | 내용 |
|---|---|
| `repair_plan_to_insufficient` | `plan`에서 근거 부족으로 전환한 건수 |
| `repair_direct_to_insufficient` | `direct`에서 근거 부족으로 전환한 건수 |
| `repair_to_insufficient_dev` | 일반 문항에서의 전환(오거절 가능성) |
| `repair_to_insufficient_dev_unans` | 정보 부족 문항에서의 전환(의도한 정상 거부) |
| `repair_to_insufficient_correct` | 전환 후 공식 채점에서 정답인 건수 |
| `repair_to_insufficient_revalidation` | 전환 후 재검증 상태 |
| `initial_correct_preserved_rate` | 최초 정답이 최종까지 유지된 비율 = C→C / (C→C + C→W) |
