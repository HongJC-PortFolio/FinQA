# 후속 탐색 실험: M 최초 계획 생성 프롬프트 비교 (A0~A3)

v1 공식 본실험, v2 제약 디코딩 후속 실험, V3 P1+B 결과는 **그대로 둔다.** 이 실험은 그 결과를 대체하지 않는
dev 40문항 탐색 실험이며, MAIN/Eval 결과와 직접 비교하지 않는다. 평가셋은 사용하지 않는다.

- 상태: 구현·CPU 테스트 완료, Colab T4 실행 전
- 기준 코드: `upstream/main` `2fcb8e9` + 이번 변경
- 실행 노트북: `notebooks/13_Prompt_Experiment_Runner.ipynb` / 분석: `notebooks/14_Prompt_Experiment_Analysis.ipynb`

## 1. 실험 구성

| 실험 ID | 실행 Agent | 최초 프롬프트 | dev | dev_unans | 합계 |
|---|---|---|---:|---:|---:|
| `P1` | P1 | 기존 ReAct 프롬프트 | 30 | 10 | 40 |
| `A0` (M-A0) | M | 기존 `planning_messages()` 그대로 | 30 | 10 | 40 |
| `A1` (M-A1) | M | A0 + 계산기 인터페이스 지시문 | 30 | 10 | 40 |
| `A2` (M-A2) | M | A0의 기존 단일·복합 JSON 예시를 질문·근거·응답 예시 2개로 제시 | 30 | 10 | 40 |
| `A3` (M-A3) | M | A0 + Step-by-step Planning 지시문 | 30 | 10 | 40 |

A0~A3는 새 Agent가 아니라 `M`의 최초 프롬프트 조건이다. 저장소에는 `condition='M'`, `prompt_variant='A0'..'A3'`로 기록된다.
각 조건은 A0 대비 한 요소만 바꾸며 서로 결합하지 않는다. 문항당 1회 실행, 기본 200회.

공통 조건(v2 Track A / V3 ON과 동일): Qwen2.5-7B-Instruct 4-bit nf4, 모델·토크나이저 SHA
`a09a35458c702b33eeacc393d103063234e8bc28`, greedy, `max_new_tokens=768`, XGrammar 제약 디코딩
(`v1-strict-schema`, `constrained_repair=True`), R5-Y4-C4 검색(Top-K 10), `seed=42`, `order='random'`,
`warmup_calls=1`, `cache_policy='gc_cuda'`, `synchronize=True`, 검증기·Repair 프롬프트·채점기(D04) 변경 없음.
M의 호출 예산은 기존 그대로다(최초 계획 1회 + 조건부 Repair 최대 1회).

## 2. 프롬프트 (`agents/prompt_variants.py`)

- 팀 프롬프트(`planning_messages`, `PLAN_OUTPUT_RULES`)는 바꾸지 않는다. 변형은 A0 메시지를 복사해 만든다.
- 질문은 user 메시지에만 들어가므로 system 메시지가 조건별 고정 프롬프트다. 그 원문과 SHA-256이 저장소
  `manifest.json`의 `common.prompt`에 기록되고 fingerprint에 포함된다.
- A1/A3: A0 system 메시지 끝(형식 예시 다음)에 빈 줄 하나를 두고 지시문을 덧붙인다.
- A2: 기존 `PLAN_OUTPUT_RULES`의 예시 부분만 바꾼다. 단일(`24 ÷ 2`)·복합(`(24 + 6) ÷ 2`) JSON 예시 앞에
  합성 질문과 근거를 붙이고, 직접 조회·정보 부족 예시는 "Other format examples (one per line):" 아래 그대로 둔다.
  출력 JSON 예시는 기존 4개 그대로이며 중복되지 않는다. 안내 문구는 `Each line below` → `Each example below`만 바꿨다.
- A2·A3는 각각 기존 형식 예시가 있는 A0 위에서의 변화이므로 A0를 순수 zero-shot이라고 부르지 않는다.
  A3는 출력 없이 절차만 안내하는 Step-by-step Planning이며, 자연어 Chain-of-Thought 출력 실험과 같다고 보지 않는다.

## 3. Repair 통제와 해석 주의

검증 시점·조건·허용오차·partial 처리·Repair 프롬프트·Repair 스키마·최대 1회는 모두 그대로다.
다만 M의 Repair는 최초 대화 이력을 유지한 채 진행되므로 **Repair 전용 지시는 같아도 Repair 호출의 전체 입력
(최초 system 프롬프트와 최초 응답)은 조건마다 다르다.** 대화 이력을 지우거나 새 세션을 만들지 않고,
최초 결과와 Repair 이후 결과를 분리 기록·분석한다.

## 4. 기록

- 최초 결과: `prompt_variant`가 지정된 실행에서만 history에 `initial_result` 이벤트(응답 종류, 실행 상태,
  검증·Repair 전 `AgentResult`)를 남긴다. 기존 실행(조건 미지정)의 동작·기록은 바뀌지 않는다.
  JSON 파싱 실패·스키마 실패·시스템 오류처럼 후보가 없으면 이벤트가 없고, 분석에서 `failed`로 채점해 분모에 넣는다.
- 비용: 최초·Repair 호출은 기존 `llm`(attempt 1/2)·`repair_cost` 이벤트로 나눈다. 새 측정 구간은 추가하지 않았다.
  Peak VRAM은 문항 전체 값이며 최초 단계만의 값이 아니다.

## 5. 저장·재개

`DRIVE_ROOT/<P1|A0..A3>/<dev|dev_unans>/shard-<런타임 시각>/` 아래 기존 Runner 저장소 형식으로 저장한다.
같은 런타임에서는 같은 shard를 재개한다. 새 런타임은 새 shard에 아직 어느 shard에도 없는 문항만 실행한다
(재로딩한 엔진의 XGrammar `compile_seconds`가 달라 기존 Runner가 같은 폴더 재개를 거부하기 때문).
shard는 분석 때 기존 `merge`(compile_seconds 정규화 포함)로 합친다. 조건·프롬프트 해시·데이터·코드가 다른 shard는 거부한다.
A0~A3는 같은 `condition='M'`이므로 같은 문항의 실행 seed와 실행 순서가 조건 간에 같다. 조건은 섞지 않고 블록 단위로 실행한다.

## 6. 분석 (`experiments/prompt_analysis.py`)

공식 채점기(`scoring.score.load_results`, `score`)를 그대로 쓴다. 산출물: `initial_performance.csv`,
`verification_repair.csv`, `final_efficiency.csv`, `vs_p1.csv`, `per_question.csv/jsonl`, `per_question_wide.csv`,
`error_codes.csv`, `validation_crosstab.csv`, `integrity.csv`, `analysis.json`.

- 계산 실행 성공률의 분모는 최초 `execute_plan`을 실제로 호출한 문항이다. 직접 조회·정보 부족·파싱 실패는 별도 집계한다.
- 검증 결과와 공식 채점의 교차표는 검토 후보 표시용이다(오탐·미탐 확정 아님). partial은 통과로 보지 않는다.
- P1 대비 효율은 Repair를 포함한 M 전체 비용으로 계산한다. 측정되지 않은 값은 0으로 바꾸지 않고 측정 건수를 함께 낸다.
- 한 문항 = 2.5%p. 작은 차이로 우열을 정하지 않으며, 종합 점수·자동 선정·유의성 검정은 넣지 않았다.
