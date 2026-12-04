# Step 11: P0 / P1 Baseline

Step 13 호환 확장: `run_p0`/`run_p1`에 `experiment=True` 선택 인자를 추가했다.
실사용 모드와 공통 답변 원칙, P1 Batch Read/직접 조회 검증 인자는
[전략 문서](strategies.md)에 정리했다. P0/P1에 자동 검증·수정은 추가하지 않았다.
아래 Step 11 완료 기록은 당시 기준을 보존한다.

기준 브랜치 feat/agent-harness, 시작 커밋 6241aa0. 기존 Schema/Tool/Engine/측정/검색 구현은 수정하지 않는다.
이번 구현은 Agent 실행 연결이며 전략 A/B, 자동 검증·수정, 컨텍스트 압축을 추가하지 않는다.

## 실행 인터페이스

```python
run_p0(question: QuestionInput, engine, *, memory_monitor=None, callbacks=(), clock=time.perf_counter) -> AgentRun
run_p1(question: QuestionInput, engine, *, memory_monitor=None, callbacks=(), clock=time.perf_counter) -> AgentRun
build_p0_prompt(question) -> str
parse_p0_response(raw) -> tuple[AgentResult, error_or_none]
build_p1_messages(question) -> list[dict]
build_p1_graph() -> CompiledStateGraph
parse_action(raw) -> tuple[ToolAction | FinalAction | None, error_or_none]
AgentRun.to_dict() -> dict
```

Engine과 모델은 문항 외부에서 한 번 로드해 재사용한다. 실행 함수는 파일을 열지 않으며
QuestionInput만 받는다. 정답 파일 경로/프로그램/라벨은 Agent 인터페이스에 없다.
AgentRun은 result, termination_reason, ExecutionMetrics, coverage, 별도 GPU memory,
callback_counts, 전체 messages/history 및 실제 제공 evidence ID를 보존한다.
계산 결과와 실패 기록은 history의 원본 Tool 응답에 있으며 요약하지 않는다.

파일 구성: actions.py는 재사용 가능한 행동 계약, harness.py는 Session/예산/dispatch/측정,
p0.py는 팀원 P0 연결, p1.py는 기본 ReAct 그래프이다. 공통 Tool은 그대로 호출한다.

## P0 재사용과 차이

로컬 origin/baseline/p0의 b09150e agents/p0.py를 검토했다. 표·본문의 원본 ID와 내용 배치,
금융 질문 지시, 도구 없이 스스로 계산, INSUFFICIENT_INFORMATION 응답을 유지했다.
마지막 출력 지시에 yes/no를 추가했다. 전체 원본 문서가 한 번의 user 메시지로 들어간다.
검색·Tool·check_inputs·재호출은 없다. 공통 숫자 리터럴 파서로 **전체 응답**만 변환하며
설명문/복수 숫자에서 임의 값을 추출하지 않는다. 숫자/yes/no/근거 부족을 AgentResult로 변환하고
파싱 실패는 failed와 원본 응답/사유로 남긴다. evidence_ids=[] 및 calculation_summary=None을 허용한다.

팀원 코드의 직접 model.generate(max_new_tokens=128) 대신 공통 Engine의 768/greedy 설정을 사용한다.
latency는 생성만 재던 기존 방식 대신 template/tokenize/generate/decode를 포함하는 공통 기준이다.
원본 팀원 파일을 병합하거나 기존 로더를 다시 작성하지 않았다.

## P1 그래프와 행동

실제 LangGraph StateGraph: START → decide → (tool → decide 반복 | decide | END).
초기 컨텍스트는 공통 지시/행동 Schema와 원본 질문이다. 전체 문서를 미리 넣지 않으며
검색·조회 여부는 LLM이 결정한다. 필요한 경우 아무 Tool 없이 바로 최종 답변도 가능하다.

```json
{"action":"tool","tool":"search_evidence","arguments":{"query":"revenue 2023"}}
{"action":"tool","tool":"read_evidence","arguments":{"evidence_id":"table_20"}}
{"action":"tool","tool":"execute_plan","arguments":{"plan":{"steps":[{"step_id":"a","operator":"add","operands":[{"kind":"constant","value":1},{"kind":"constant","value":2}]}]}}}
{"action":"final","result":{"status":"answered","answer":3,"unit":null,"evidence_ids":[],"calculation_summary":null}}
```

위 줄들은 별도 응답 예시이며 한 응답에는 하나만 허용한다. 모든 입력은 기존 JSON 파서 후
별도 행동 Schema 및 인자 Schema로 검증한다. 인자 Schema는 기존 CalculationPlan/AgentResult를 참조한다.
계획은 여러 단계를 가질 수 있다. 검색 가중치와 K를 LLM 인자로 받지 않는다.
check_inputs의 question/provided_evidence_ids는 호스트가 주입하며 LLM은 선언할 수 없다.
호스트가 JSON/필드를 수정하거나 연산을 추가하지 않는다.

잘못된 JSON/행동/인자는 action_error로 기록하고 일반 observation으로 전달한다.
이후 decide는 정규 ReAct 호출이며 같은 예산을 소비한다. 잘못된 인자 때문에 Tool 함수가
실행되지 않았다면 tool_calls는 증가하지 않는다. 실행된 Tool의 구조화된 오류(0 나눗셈 등)는
그대로 전달하며 예상하지 못한 Tool 예외도 tool_exception 관찰로 전달한다.
OOM/모델 추론/Context 초과 등 Engine 시스템 오류는 즉시 failed로 종료한다.
check_inputs는 선택 호출만 허용하며 자동 호출/결과에 따른 강제 수정은 없다.
execute_plan의 반환값은 observation이고 다음 LLM이 최종 답변 여부를 선택한다.
최종 답변은 구조만 검증한다. 인용·수치·정답의 일치 여부를 자동 검증하지 않는다.

## 컨텍스트와 예산

모든 assistant 원문과 Tool 결과를 누적한다. Qwen Engine의 role/content 계약에 맞춰
Tool 결과는 user 역할의 observation JSON으로 표현한다. 요약/압축/선별은 하지 않는다.
검색/조회가 반환한 원본 근거를 대기 이력에 넣고, 다음 실제 model.generate 호출에 해당
컨텍스트를 전달한 뒤 제공 이력에 반영한다. Context 검사에서 거절되어 model_called=False이면
그 근거를 제공 완료로 표시하지 않는다. 대기 근거 내용도 messages/history에는 보존된다.
전체 문서를 제공하는 P0도 같은 기준이다.

LLM 상한 8, Tool 상한 8을 적용한다. 모델에 들어가기 전 실패한 시도는 실제 LLM 호출 0으로
측정하지만 시스템 오류로 종료하므로 숨겨진 재시도가 없다. 마지막 8번째 호출은 최종 행동만
허용하며 추가 Tool 요청은 실행하지 않고 failed(tool_forbidden_final_call)로 종료한다.
따라서 한 응답당 한 Tool, 최종 호출 예약을 함께 적용하면 현재 P1에서 실제 도달 가능한
Tool 횟수는 최대 7이다. Tool 자체 상한 8도 dispatch에서 독립적으로 검사한다.
8번째의 JSON/출력 실패는 failed(final_output_failure)이며 9번째 호출은 없다.
예산 소진을 호스트가 insufficient_evidence로 바꾸지 않는다. 정상 LLM 최종 상태는 그대로 보존한다.

## 측정 및 실제 LangChain 콜백

langgraph==1.2.25, langchain-core==1.9.0을 requirements-agents.txt에 고정했다.
필수 전이 의존성은 pip가 설치하며 LangSmith SDK가 포함되지만 추적 서비스는 사용하지 않는다.
직접 생성한 CallbackManager와 BaseCallbackHandler로 실제 on_llm_start/end/error 및
on_tool_start/end/error 이벤트를 전달한다. 외부 사용자 콜백도 callbacks 인자로 받을 수 있다.
LangGraph의 chain 이벤트와 Engine의 llm 이벤트는 중복 계산하지 않는다.
Graph 실행은 tracing_context(enabled=False)로 원격 추적을 명시적으로 비활성화한다.
직접 제공하는 사용자 콜백은 로컬 처리용이어야 한다.

on_llm_start는 Engine 시도 수다. Engine 내부 Context 사전 검사 때문에 generate가 0회일 수
있으므로 terminal 콜백의 실제 model_called와 토큰 측정값으로 llm_calls를 집계한다.
이는 Engine 측정값 전달의 독립 이벤트 집계 검증이며 GPU 자체의 독립 하드웨어 계수는 아니다.
callback_counts.matches_engine_and_tools는 Engine 누적 비용/실행 Tool 카운터와 비교한 결과이다.
Engine이 계약 밖 예외로 측정값 없이 탈출하면 coverage.calls_complete=False 및
unreported_engine_attempts로 비용 미확인을 명시한다. 이를 실제 0 비용으로 해석하면 안 된다.

Total Latency는 함수 시작부터 프롬프트/그래프 처리, 메모리 종료, 반환 기록 구성까지 포함한다.
LLM 시간은 기존 Engine 측정값이다. JSON/Schema/P0 출력 파싱은 Validation Latency,
명시적인 check_inputs 전체 시간도 Validation Latency에만 넣는다.
나머지 Tool 실행 시간은 Tool Latency에만 넣는다. 내부 안전 검사는 해당 Tool 실행 비용에
포함되지만 동일 시간을 별도로 다시 더하지 않는다. Tool Calls는 check_inputs도 포함한다.
호출/콜백/메모리/그래프 오버헤드 때문에 세부 시간 합이 Total과 같을 필요는 없다.
P0/P1 Repair Count는 항상 0이다. 일반 ReAct 오류 대응을 전략 B 수정으로 세지 않는다.
메모리 주/보조 지표와 None 정책은 기존 GpuMemoryMonitor 그대로다.

공식 API 참고:
- https://reference.langchain.com/python/langgraph/graph/state/StateGraph
- https://reference.langchain.com/python/langchain-core/callbacks/manager/CallbackManager

## GPU 파일럿 연결 예시 (이번 작업에서는 실행하지 않음)

```python
from agents.llm_engine import QwenEngine
from agents.schemas import QuestionInput
from agents.p0 import run_p0
from agents.p1 import run_p1

# 이미 준비된 동일 모델/토크나이저 캐시와 실제 고정 commit SHA 사용.
engine = QwenEngine.from_pretrained(revision="<MODEL_COMMIT_SHA>", local_files_only=True)
question = QuestionInput.model_validate(question_payload)  # 질문 데이터만 전달
p0 = run_p0(question, engine)
p1 = run_p1(question, engine)
records = [p0.to_dict(), p1.to_dict()]
```

Colab T4에 기존 NF4/FP16 로딩 의존성이 필요하다. nvidia-smi 장치와 CUDA device 대응,
실제 context 용량, JSON 행동 생성 성공률, 메모리/호출 카운터 및 revision을 확인해야 한다.
Agent 함수는 모델 다운로드, 데이터 파일 읽기, 결과 덮어쓰기를 수행하지 않는다.

## CPU 테스트와 제외 항목

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-agents.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_baselines.py -v
```

기존 테스트 파일은 수정하지 않는다. 이번 실행에서만 다음 테스트를 필터링한다.

- `test_existing_question_files_roundtrip_without_changes`: 기존 합의에 따른 eval 질문 접근 제외. 기존 138개 집계에도 포함되지 않았음.
- `test_first_two_dev_direct_regressions_all_seven_pairs`: 실제 dev_answers.jsonl 접근.
- `test_existing_dev_subset_reproduces_saved_baseline`: 실제 dev_answers.jsonl 접근.

후자의 2개는 이번 Step 11에서 사용자 승인을 받아 추가 제외했으며, 추후 독립 평가 단계에서
재실행한다. 따라서 기존 138개 중 136개 실행/2개 제외로 보고한다. 신규 합성 테스트는 별도 집계한다.
기존 테스트의 임시 synthetic dev_answers.jsonl은 실제 데이터 정답이 아니므로 계속 검증한다.
Agent 및 이번 실제 추론/테스트 경로에서 저장소 dev/eval 정답 파일을 열지 않는다.

기존 회귀 테스트를 수정하지 않고 실행 시 제외하는 PowerShell 명령이다.
감사 훅으로 실제 정답 파일 및 eval 질문 접근도 차단한다.

```powershell
@'
from pathlib import Path
import sys
import unittest
root = Path.cwd()
blocked = {(root/'data_processed'/name).resolve() for name in ('dev_answers.jsonl', 'eval_answers.jsonl', 'eval_questions.jsonl')}
def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        if path in blocked:
            raise RuntimeError('Forbidden dataset access: ' + path.name)
sys.addaudithook(guard)
excluded = {'test_existing_question_files_roundtrip_without_changes', 'test_first_two_dev_direct_regressions_all_seven_pairs', 'test_existing_dev_subset_reproduces_saved_baseline'}
def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item
all_tests = list(flatten(unittest.defaultTestLoader.discover('tests')))
old = [t for t in all_tests if not t.id().startswith('test_baselines.') and t._testMethodName not in excluded]
print('Excluded only for this run:', [t.id() for t in all_tests if t._testMethodName in excluded])
print('Existing regression cases:', len(old))
result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(old))
sys.exit(not result.wasSuccessful())
'@ | .\.venv\Scripts\python.exe -
```

## 완료 검증 기록 (2026-12-04)

Python 3.13.9에서 다음 결과를 확인했다.

| 구분 | 통과 | 실패 | 제외 |
|---|---:|---:|---:|
| 기존 138개 회귀 기준 | 136 | 0 | 2 (dev 정답 접근) |
| 신규 Baseline 합성 테스트 | 23 | 0 | 0 |
| 기존 기준 밖 eval roundtrip | 0 | 0 | 1 (기존 합의) |

신규 테스트는 실제 LangGraph 및 LangChain 콜백에 Fake Engine을 연결한다.
자동 검증 부재, 전체 컨텍스트 보존, 오류 이후 자율 결정, 8번째 최종 전용 호출,
실제 호출/토큰 집계 대조, 메모리 종료 및 원격 tracing 비활성화까지 검증했다.
기존 136개는 위 감사 훅을 적용해 통과했으며 기존 테스트 파일은 수정하지 않았다.

작업 중단 직전 구현 및 위 테스트가 완료되었다. 재개 후 브랜치/기준 커밋/미커밋 파일을
재확인하고 코드를 검토했으며 `python -m pip check`에서 의존성 충돌이 없음을 확인했다.
실행 코드 변경 없이 검증 기록과 재실행 명령만 보완했으므로 이미 통과한 테스트를 반복하지 않았다.
기존 추적 파일의 수정은 없으며 신규 파일 7개만 추가된 상태다.
실제 GPU 파일럿, 모델 다운로드, 전략 A/B, commit/push는 수행하지 않았다.
