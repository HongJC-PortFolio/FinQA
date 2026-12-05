# Step 13: P1+A, P1+B, M

기준 커밋 `ecabaed1ed5f361e35e19b5c17529da864a0796c`, 브랜치 `feat/agent-harness`.
기존 P0/P1와 공통 Engine, 파서, 측정, 도구 및 LangGraph를 재사용한다.
검색 R5-Y4-C4/K=10, 공통 모델/생성 설정, `agents/schemas.py`는 변경하지 않는다.

## 인터페이스와 실행 경로

```python
from agents.plan_once import run_p1_a
from agents.strategies import run_p1_b, run_m

# 세 함수 모두 같은 인자와 반환 계약
run_p1_a(question, engine, *, experiment=True, memory_monitor=None,
         callbacks=(), clock=time.perf_counter) -> AgentRun
run_p1_b(question, engine, *, experiment=True, memory_monitor=None,
         callbacks=(), clock=time.perf_counter) -> AgentRun
run_m(question, engine, *, experiment=True, memory_monitor=None,
      callbacks=(), clock=time.perf_counter) -> AgentRun
```

모델은 외부에서 한 번 생성하여 재사용한다. 함수는 파일을 읽거나 결과를 저장하지 않는다.

| 조건 | 실행 경로 | LLM / 계산 실행 제한 | 자동 수정 |
|---|---|---|---|
| P1+A | 검색 → Batch Read → 전체 계획 → 실행 → Python 최종 구성 | 1 / 1 | 없음 |
| P1+B | 기존 ReAct + 각 계산 및 최종 출력 검증 | 공통 LLM 8, Tool 8 이내 | 문항 전체 최대 1회 |
| M | A 경로 + B 검증, 실패 시 전체 계획 수정·재실행·재검증 | 정상 1 / 1, 수정 포함 2 / 2 | 문항 전체 최대 1회 |

직접 조회와 근거 부족에는 계산기를 호출하지 않는다. A/M의 최종 답변용 추가 LLM 호출도 없다.
비교는 기존 연산자의 yes/no 결과를 사용한다. A에는 B 자동 검증이 없다.

`actions.PlanResponse`는 `kind=plan`(기존 CalculationPlan, unit),
`kind=direct`(DocumentOperand, unit), `kind=insufficient_evidence`의 판별 union이다.
상충 필드는 거절한다. `plan_once.assemble`은 실제 계산 기록/직접 선택값으로 AgentResult를 만든다.
계산 근거 ID는 성공적으로 실행된 단계의 document 피연산자에서 수집한다.

## 공통 도구와 신뢰 경계

`read_evidence(question, evidence_id)`를 유지하고 `evidence_ids=[...]`를 추가했다.
일괄 호출은 Tool 1회이며 `processed_evidence_count`는 중복 요청을 제거한 처리 ID 수다
(존재하지 않는 ID도 처리 요청에 포함). 원본 Evidence는 ID별로 중복 제거하고 항목별
header/context ID 및 명확한 동일 열 대응을 보존한다. 수치/단위 변환은 하지 않는다.

`check_inputs(..., execution=host_record)`는 선택적 호스트 전용 인자다.
`execute_plan`이 정확한 계획과 실제 실행 결과에 대해 프로세스 내부 HMAC receipt를 생성한다.
계획/기록 변조 및 JSON 재구성 기록은 재사용을 거절한다. receipt는 JSON에 포함되지 않는다.
이는 임의 Python 코드를 실행할 수 있는 공격자를 막는 격리 장치가 아니라 LLM JSON 신뢰 경계다.
기존 호출은 기록 없이도 동작한다. Harness는 일치하는 최근 실행/검증 기록이 있으면 재사용한다.
원본 수치/출처/단위/최종 출력 검증은 매번 수행하며 계산만 생략한다.

직접 조회는 `plan=None`과 final_result, 선택적으로 direct_operand를 받는다.
계산 없이 출처의 유효성/실제 제공 여부, 완전한 수치 리터럴, 명시 단위를 검사한다.
P1+B 최종 답변에 여러 인용이 있으면 적어도 한 인용에서 수치가 일치해야 하며
모든 인용 ID는 유효하고 제공된 것이어야 한다. 직접 조회 CheckResult.execution은 None이다.
LLM 행동 Schema에는 실행 기록이나 제공 이력 주입 인자가 없다.

## 검증·수정·예산

`verification.validate`는 valid/invalid/partial을 passed/failed/partial로 대응한다.
passed/partial은 진행하고 명확한 failed만 수정 대상으로 삼는다. 검증 불가능을 성공으로
바꾸지 않는다. 자동 check_inputs도 Tool 호출이며 시간은 Validation Latency에만 누적한다.
계산/검색/읽기 시간은 Tool Latency에만 누적한다.

`request_repair`는 문항 공통 카운터와 필요한 잔여 LLM/Tool 예산을 먼저 검사한다.
원본 질문, 실제 제공된 원본 근거, 전체 기존 계획 또는 최종 답변, 모든 검출 오류를 전달한다.
수정 응답은 계획/최종 답변 Schema만 허용하며 검색·추가 읽기는 실행하지 않는다.
계획은 처음부터 실행·검증하고 최종 답변 불일치는 LLM의 새 최종 답변으로만 교체한다.
수정 후 재실패 또는 두 번째 수정 필요 시 failed로 종료한다.
P1+B의 자율 check_inputs에서 검출한 오류에도 같은 수정 카운터를 적용한다.
이 경로는 새 계획이면 기존 checker 내부 실행을 사용하고, 일치 기록이 있으면 재사용한다.

P1+B는 계획 수정 시 이후 최종 LLM/검증에 필요한 예산도 검사한다.
필수 검증 또는 수정 예산이 부족하면 failed이며 검증되지 않은 답변을 반환하지 않는다.
마지막 LLM 호출은 기존 P1처럼 최종 전용이다. 일반 JSON/행동 Schema 오류는 기존 ReAct
정책을 유지하고 자동 수정으로 세지 않는다. A/M의 초기 구조 오류, 수정 응답의 구조 오류,
시스템 오류/OOM에는 자동 재시도를 하지 않는다.
M의 수정 응답은 최초 실행 유형(plan/direct)을 유지한다. 유형을 바꾸는 출력은
`repair_execution_kind_changed`로 종료한다. 계획을 직접 조회로 대체해 검사를 회피하지 않는다.

## 실험/실사용 기록

다섯 비교군 모두 `experiment=True`가 기본이다. AgentRun에는 qid, result(status 포함),
ExecutionMetrics, 종료 사유, coverage, 별도 GPU 지표, callback_counts,
messages/history, 실제 제공 근거 ID가 있다. history에는 최초/수정 계획, 실행 결과,
자동 검증 결과, repair_llm 및 repair_cost(호출·토큰·시간)가 포함된다.
LangChain 콜백 카운터와 실제 Engine/Tool 누적값을 대조한다. 원격 tracing은 끈다.

`experiment=False`에서는 같은 프롬프트/컨텍스트/계산/검증/예산을 사용하되
상세 history/messages 반환, GPU 샘플링, 측정 콜백을 끈다. 실행 중 필요한 컨텍스트는
메모리에 유지한다. 경량 비용/호출 카운터는 유지하고 미측정 GPU 값은 None이다.
어느 모드도 영구 저장을 수행하지 않는다. 비교군/반복 회차/통합 저장 형식은 Step 14 범위다.

## 확정 정책과 한계

`prompt_policy.ANSWER_POLICY`를 P0/P1/A/B/M에 공통 적용한다. 필요한 문서 수치가 있으면
정상적인 다단계 계산·역산을 허용하고 없으면 insufficient_evidence로 답한다.
명시된 근사 수치는 사용할 수 있으나 문서에 없는 값을 추정하지 않는다.
중간 반올림을 추가하지 않으며 failed와 근거 부족을 구분한다.

D04의 1% 상대오차, answer_text 수치 일치 예외, is_percent에 한정한 백분율 정규화 및
적용 규칙 기록은 사후 채점 정책이다. Agent 프롬프트/계산에 넣지 않았고 채점기는 수정하지 않았다.
D06의 별도 정보 부족 Dev 생성/전수 탐색/인적 검수는 데이터 작업이며 수행하지 않았다.
데이터, manifest, 검색 결과는 변경하지 않았다. 정답 파일 내용은 확인하지 않았다.
파일 존재 여부만 확인한 결과 `data_processed/dev_unans_questions.jsonl`과
`data_processed/dev_unans_answers.jsonl`은 현재 작업 트리에 없다. 생성이나 채점기 반영은 하지 않았다.

검증기는 연도/항목의 의미적 대응, 근거 충분성, 상수 의도, 문맥 단위 적용 범위를 보장하지 않는다.
이 경우 partial로 기록하며 상수를 문서 수치 검증 성공으로 취급하지 않는다.
Python float 정밀도 한계 및 기존 수치 파서/단위 정책은 유지한다. 실제 T4에서 JSON 생성률,
최대 컨텍스트, 모델 revision, 메모리 측정 및 실제 비용은 별도로 확인해야 한다.

## CPU 검증 (2026-12-04)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_strategies.py -v
```

신규 합성 테스트 27개 통과, 실패 0. 기존 회귀는 baselines.md의 감사 훅/제외 명령을 사용하되
`old` 필터를 `not t.id().startswith('test_strategies.')`로 바꾸어 실행했다.
기존 159개(이전 공통 136 + P0/P1 23) 통과, 실패 0. 총 186개 통과.
기존 테스트 파일은 수정하지 않았으며 다음 3개는 이번 실행에서만 제외했다.

- `test_existing_question_files_roundtrip_without_changes`: eval 질문 접근(기존 합의).
- `test_first_two_dev_direct_regressions_all_seven_pairs`: dev 정답 접근.
- `test_existing_dev_subset_reproduces_saved_baseline`: dev 정답 접근.

후자의 검색 회귀 2개는 독립 평가 단계에서 재실행한다. 실제 정답/eval 질문 접근은
감사 훅으로 차단했다. 합성 임시 데이터 기반 기존 smoke 검증은 수행했으며 정식 실험은 하지 않았다.
신규 의존성과 공통 `agents/schemas.py` 변경은 없다. 행동/도구 결과 Schema는 위 호환 확장만
적용했다. GPU 실행/모델 다운로드/commit/push도 수행하지 않았다.
