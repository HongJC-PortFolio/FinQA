# Repair 구조 개선 비교 실험 (B4·B5·B6)

탐색용 후속 실험이다. 팀의 기존 공식 실험 조건(P1, V3 P1+B, 기본 M)은 바꾸지 않는다.
기준선은 A1_B3(`docs/verification_experiment.md`의 B3)이며, Repair 1회의 입력 문맥(H04)과 생성 제약(H03)만 바꾼다.

## 1. 조건

| 조건 | H04 Repair 입력 중복 제거 | H03 계산기 연산자·피연산자 수 제약 | 실행 |
|---|---|---|---|
| A1_B3 | OFF | OFF | 기존 결과 재사용 (17번) |
| A1_B4 | ON | OFF | 신규 40회 |
| A1_B5 | OFF | ON | 신규 40회 |
| A1_B6 | ON | ON | 신규 40회 |

- 비교 대상 P1은 13번 결과를 재사용한다. 신규 GPU 실행은 120회(dev 30 + dev_unans 10, 조건별 1회)이다.
- 모든 조건이 B3와 같은 것: 최초 A1 프롬프트, 최초 응답 스키마·문법(`plan_response`), 검색·조회, 계산기, B1 검증기(괄호 수치 파서 수정, 화폐 생략 partial), Repair 발생 조건(최초 검증 failed), Repair 프롬프트(B3), 전환 허용 범위(plan→plan/insufficient, direct→direct/insufficient), 재실행·재검증·실패 정책, LLM 최대 2회·Repair 1회, Tool 예산.
- 독립성: B3↔B5와 B4↔B6은 Repair 모델 입력이 같고, B3↔B4와 B5↔B6은 Repair 문법이 같다(CPU 테스트, 그리고 실제 실행은 `repair_identity` 표로 확인).

## 2. B4 — H04 Repair 입력 중복 제거 (`agents/repair_input.py`)

Repair 호출 1회의 **모델 입력 복사본**만 다시 구성한다. `session.messages`(저장되는 전체 대화)는 바뀌지 않고, 실제 입력은 `repair_input` 기록(`messages`, `removed`, 문자 수, 구성 시간)으로 따로 저장된다. 엔진·callback·토큰·최대 컨텍스트 측정은 실제 입력 기준이며, 구성 시간은 Repair 비용과 전체 시간에 포함된다.

값은 **바뀌지 않는 다른 메시지에 같은 내용이 그대로(같은 JSON 직렬화 문자열로) 들어 있음이 확인될 때만** 제거한다. 요약·재해석·병합·문구 추가는 없다. 메시지 역할과 순서는 유지되고, 바뀌는 메시지는 두 종류뿐이다.

| 메시지 | 제거하는 값 | 남아 있는 위치 |
|---|---|---|
| 검증 보고서(check_inputs, Repair 대상) | `issues` | Repair 요청(B3 지시문)에 각 오류가 그대로 포함 |
| 〃 | `execution` | execute_plan 관찰 메시지 |
| 〃 | `repair_context.question` | 질문 메시지 |
| 〃 | `repair_context.plan` | Repair 요청의 현재 응답(CURRENT TARGET) |
| 〃 | `repair_context.provided_evidence`의 각 근거 | read_evidence 관찰 메시지(ID·종류·원문이 모두 같을 때만) |
| 검색 결과(search_evidence) | 각 항목의 원문 | read_evidence 관찰 메시지(같은 항목 전체가 있을 때만). ID·종류와 검색 순서는 남김 |

- 그대로 남기는 것: 시스템 정책·계산기 규칙, 질문, read_evidence 전체(근거 원문, 표 헤더, 단위, column bindings, context), 최초 응답, 계산 실행 결과, B3 Repair 지시문(오류 전체 세부 정보, 근거 부족 안내, 응답 계약), 보고서의 `status`·`qid`·`validation_scope`·`final_result`.
- 같은 원문이라도 근거 ID가 다르거나 내용이 하나라도 다르면 제거하지 않는다. 존재를 확인할 수 없는 값은 남긴다.
- 저장된 A0/A1_B3 Repair 20건에 읽기 전용으로 적용한 결과: 위 6종만 제거되었고 입력 문자 수가 건별 21~32% 줄었다(평균 26,074자 → 18,855자). 실제 토큰 감소는 B4/B6 실행 결과로 측정한다.

## 3. B5 — H03 Repair 계산기 문법 (`agents/constrained_decoding.py`)

- 새 문법 `planned_or_insufficient_response_arity` = B3 계획 문법(`planned_or_insufficient_response`)에서 계산 단계만 다음으로 제한한 부분집합.
  - 이항 단계: `operator` ∈ {add, subtract, multiply, divide, power, greater, less, equal, max, min, log}, 피연산자 정확히 2개
  - 단항 단계: `operator` ∈ {sqrt, abs}, 피연산자 정확히 1개
  - 두 단계 모양을 `anyOf`로 묶고 `minItems = maxItems = 피연산자 수`. 피연산자 정의·단계 참조·응답 구조·`insufficient_evidence`는 기존 그대로.
- 연산자 표는 `agents/tools/execute_plan.py`의 `_ARITY`에서 직접 만든다(단일 기준). 계산기 연산자는 바꾸지 않았다.
- 계획 Repair에만 적용한다. direct Repair는 계산 단계가 없어 B3 문법(`direct_or_insufficient_response`)을 그대로 쓴다. 최초 생성 문법과 기존 문법 9종은 바이트 단위로 같다(테스트에 해시 고정).
- Repair 프롬프트에 보이는 계약과 Python 검사(PlanResponse 파싱, 종류 검사, 실행기 arity 검사)는 B3와 같다. 문법을 벗어난 출력을 Python이 고치지 않는다(치환·피연산자 추가/삭제·분해 없음).
- 문법은 엔진 초기화 때 다른 문법과 함께 한 번 컴파일된다(`compile_seconds`, 모든 조건 공통). 문항 처리 중 문법 마스크 계산은 기존과 같이 생성 시간에 포함된다. 조건별 사용 문법 이름과 해시는 저장소 정의(`repair_formats`, `repair_grammar_sha256`)에 기록된다.

## 4. B6

B4의 입력 구성과 B5의 문법을 그대로 조합한다. 추가 프롬프트·정책·예외는 없다.

## 5. 실행 (Colab)

1. 19번 `19_Repair_Structure_Runner.ipynb` (T4 GPU)
   - `COMMIT`에 실험 코드 커밋을 넣는다.
   - 실행 전 확인: 패키지 버전, 모든 문법 컴파일, **H03 문법 동작 확인**(모든 연산자에서 정확한 피연산자 수만 허용, 미지원 연산자·direct 거부, `insufficient_evidence` 허용). 하나라도 다르면 멈춘다.
   - `SMOKE = True`: A1_B3에서 Repair가 일어난 문항 중 dev 2개·dev_unans 1개를 `..._smoke` 폴더에 실행하고, A1_B3와 최초 응답 일치, B3↔B5·B4↔B6 Repair 입력 일치, Repair 문법, 입력 문자 수를 출력한다.
   - `SMOKE = False`: 120회. `RUN_LABELS`로 조건별 실행 가능. 끊기면 `RESUME = True`.
2. 20번 `20_Repair_Structure_Analysis.ipynb` (CPU)
   - `PROMPT_ROOT`(P1), `B3_ROOT`(A1_B3), `DRIVE_ROOT`(B4~B6)를 읽기만 하고 `DRIVE_ROOT/analysis/v1/`에 CSV를 저장한다.

## 6. 분석 표 (`experiments/repair_structure_analysis.py`)

- 기존 표(`verification_analysis.analyze` 재사용): `final_performance`, `vs_p1`, `pairwise`(B3→B4, B3→B5, B3→B6, B4→B6, B5→B6), `initial_performance`, `verification_repair`, `error_codes`, `per_question`, `initial_identity`(B3 대비 B4/B5/B6), `validation_crosstab`, `integrity`, `compatibility`.
- `repair_detail`: 최초 정답·오답 수, 최초 검증 상태, 최초 계산 실패, Repair 수, 동일 응답·단위만 변경·계획 변경·정보 부족 전환·유효 응답 없음, 수정 계획 실행 성공·실패(정보 부족 전환은 따로), 재검증 passed/partial/failed, 수정 후 unsupported_operator·arity·value_mismatch(재실행 또는 재검증 오류에 있는 실행 수), 최초 오류 유지·신규 오류, Repair 문항 W→C/C→W/W→W/C→C, 분할별 복구율, 최초 정답 보존율, Repair당 토큰·시간, Repair 입력 문자 수와 제거량.
- `validation_completeness`(보조 지표, 판정 정책 불변): 최종 검증 = 재검증이 있으면 재검증, 없으면 최초 검증. 수치 답변(최종 status answered)에 대해 passed/(passed+partial), passed 정밀도, passed 재현율, partial 정답률, 오답 통과율. 정보 부족 답변은 partial 그대로 두고 따로 센다. 분모 0은 None.
- `factor_effects`: B4−B3, B5−B3, B6−B3, B6−B4, B6−B5의 차이(정확도는 %p). 가중치·종합 점수·자동 우열 판정은 없다.
- `repair_identity`: 두 조건이 모두 Repair한 문항에서 B3↔B5·B4↔B6 Repair 모델 입력, B3↔B4·B5↔B6 Repair 문법 일치 여부.

## 7. 한계와 확인되지 않은 것

- 로컬에는 XGrammar가 없어 H03 문법의 실제 토큰 단위 제약은 로컬에서 검증하지 못했다. CPU 테스트는 스키마 구조(연산자 표가 `_ARITY`와 같음, 피연산자 수, 기존 정의 재사용, B3 문법의 부분집합)와 JSON Schema 의미(소형 검증기)를 확인했다. XGrammar가 있으면 `CalculatorXGrammarTests`가 실행되고, 19번 노트북이 같은 항목을 실행 전에 확인한다.
- H04 제거 대상은 현재 M 메시지 구조(검색 → 조회 → 응답 → 실행 → 검증 → Repair 요청)에서 확인한 중복이다. 구조가 달라 확인되지 않는 값은 제거하지 않는다.
- 40문항 탐색 실험이므로 한 문항이 2.5%p이다.
