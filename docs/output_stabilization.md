# Phase 1: 출력 형식 안정화

기준: `feat/agent-harness`, `6cbc7b05f033a041841d3234bafda8ca838f2472`.
기존 Runner 미커밋 파일 4개는 보존했다. 새 요청에 따라 Runner 구현/수정은 중단했으며,
이 문서는 Phase 1만 다룬다. GPU 재검증 및 사용자 승인 전 Phase 2를 진행하지 않는다.

## 확인한 실패 원인

`Action`은 최상위 `action=tool|final`, `PlanResponse`는 최상위
`kind=plan|direct|insufficient_evidence`를 요구한다. 기존 프롬프트는 JSON Schema와
설명 위주였으며 wrapper 및 실제 출력 예시 안내가 부족했다.
`toolAction` wrapper/도구 이름을 action에 쓴 응답, bare AgentResult는 기존 Action 검증에서
거절되었다. A/M 파일럿 형태는 wrapper 외에도 $ref, document 연산자, 이후 단계 참조가 있어
최상위 형식을 바꾸더라도 기존 계획 Schema를 통과할 수 없다.
연도/항목의 의미적 수치 선택 문제는 형식 처리로 해결하지 않는다.

## 변경과 처리 순서

- `prompt_policy.py`: 실제 문항과 무관한 합성 JSON 예시, 정확한 필드·구분자·선행 참조 안내.
  P1/P1+B는 같은 ReAct 안내, A/M은 같은 계획 안내를 사용한다. P0 답변 정책은 그대로다.
- `output_parser.py`: `normalize_output(raw, *, profile, validator, record=None)`.
  JSON 파싱 → 기존 엄격한 검증 → 실패한 경우에만 한 차례 최상위 형식 변환 → 같은 검증.
- `actions.py`: Tool 인자까지 검증한 뒤 유효 응답은 형식 변환 없이 반환한다.
- `p1.py`, `plan_once.py`, `strategies.py`: 공통 처리를 초기 출력과 해당 수정 출력 경로에 연결한다.
- `tests/test_output_normalization.py`: 17개 단위/통합 테스트.

## 허용한 규칙의 전체 목록

모든 변환은 해당 출력 계약에서만 적용하며 이후 기존 Schema를 통과해야 실행된다.

| 대상 | 입력 형식 | 변환 |
|---|---|---|
| Action | 단일 `Action`, `toolAction`, `ToolAction`, `finalAction`, `FinalAction` dict wrapper | 한 겹 제거 |
| Action | 단일 `AgentResult` wrapper 또는 status와 answer를 가진 bare AgentResult | action=final/result envelope |
| Action | tool_name, args | 각각 tool, arguments로 변경. 기존 이름도 있으면 변환하지 않고 엄격 검증 실패 |
| Action | action이 tool과 같은 허용 도구 이름 또는 tool_call | tool과 arguments가 존재하는 경우 action=tool |
| Action | action=final_answer | result가 존재하는 경우 action=final |
| PlanResponse | 단일 PlanResponse dict wrapper | 한 겹 제거 |
| PlanResponse | CalculationPlan 필드와 선택적 unit만 존재 | 필드명을 plan으로 변경하고 kind=plan |
| PlanResponse | plan과 선택적 unit만 존재 | kind=plan envelope 완성 |
| PlanResponse | steps만 존재 | 기존 CalculationPlan을 kind=plan/plan envelope에 넣음 |
| PlanResponse | type=plan/direct/insufficient_evidence, kind 없음 | type을 kind로 변경 |

계획 내부는 순회하거나 변경하지 않는다. 여러 wrapper를 재귀적으로 벗기지 않는다.
이미 유효한 응답은 원문 그대로 기록하며 예전부터 적용하던 Pydantic 기본 필드 처리만 유지한다.
CheckArgs 수정 응답은 같은 로깅/검증 함수를 사용하지만 별칭 변환 규칙은 없다.
P0는 일반 텍스트 계약이므로 JSON 정규화를 적용하지 않는다.

## 복구하지 않는 오류

복수 JSON, 중복 JSON 키, 잘린 JSON, 비유한 수치, 임의 주변 설명, 다중/모호한 wrapper,
상충 필드, 누락된 답변·피연산자·단위 의미, 잘못된 자료형은 그대로 실패한다.
`$ref`를 result operand로 고치거나 document 연산자를 피연산자로 재구성하지 않는다.
계산 순서·수치·연도·연산자·근거 ID를 변경하지 않는다. 이후/자기 참조도 그대로 거절한다.
형식 변환 후보가 만들어져도 엄격 검증 실패 시 실행값으로 반환하지 않는다.

## 로그·비용·전략 보존

실험 history의 `output_normalization`에는 profile, raw_response, normalized_response,
rules, success, applied, error_code를 기록한다. 실패한 변환 후보도 기록하되 applied=False다.
변환 없는 유효 응답은 rules=[]/success=True/applied=False이다.
기존 LLM 원문 로그와 컨텍스트도 보존한다.

전체 형식 처리/검증 및 해당 기록 생성은 기존 파싱 측정 구간 안에서 실행하므로
Validation Latency와 Total Latency에 반영된다. Tool Latency에 다시 합산하지 않는다.
LLM 호출이나 Tool 실행, B 수정 카운터는 추가하지 않는다. 기존 오류 후 ReAct 정책,
A 1회 계획, B 문항당 1회 수정, M 최대 2회 계획/실행 및 공통 예산을 유지한다.
실사용 모드에서는 같은 처리 경로로 동작하되 기존 정책대로 상세 로그/측정 콜백을 반환하지 않는다.

핵심 Schema, 도구, 검색, Engine 생성 파라미터, 모델 로더, 데이터, 채점기와 의존성은 변경하지 않았다.

## CPU 검증

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_output_normalization.py -v
```

전체 회귀는 기존 테스트 파일을 수정하지 않고 아래 실행 필터를 적용했다.

```powershell
@'
from pathlib import Path
import sys, unittest
root = Path.cwd()
blocked = {(root/'data_processed'/n).resolve() for n in
           ('dev_answers.jsonl','eval_answers.jsonl','eval_questions.jsonl','dev_unans_answers.jsonl')}
def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        if path in blocked: raise RuntimeError('Forbidden dataset access: ' + path.name)
sys.addaudithook(guard)
excluded = {'test_existing_question_files_roundtrip_without_changes',
            'test_first_two_dev_direct_regressions_all_seven_pairs',
            'test_existing_dev_subset_reproduces_saved_baseline'}
def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite): yield from flatten(test)
        else: yield test
tests = list(flatten(unittest.defaultTestLoader.discover('tests')))
old = [t for t in tests if not t.id().startswith(('test_output_normalization.', 'test_experiment_runner.'))
       and t._testMethodName not in excluded]
new = [t for t in tests if t.id().startswith('test_output_normalization.')]
a = unittest.TextTestRunner().run(unittest.TestSuite(old))
b = unittest.TextTestRunner().run(unittest.TestSuite(new))
sys.exit(not (a.wasSuccessful() and b.wasSuccessful()))
'@ | .\.venv\Scripts\python.exe -
```

결과: 기존 186개 통과/실패 0, 신규 17개 통과/실패 0, 총 203개 통과.
eval roundtrip 1개와 dev 정답 접근 2개는 기존 합의대로 제외했다.
진행 중이던 Phase 2 Runner 테스트 16개는 이번 Phase 1 회귀 범위에서 제외했다.
실제 데이터 정답 접근, GPU 실행, 모델 다운로드, commit/push는 수행하지 않았다.

GPU에서는 합성 예시 추가에 따른 실제 입력 길이, canonical JSON 생성률, A/M 계산 도달 여부,
정규화 로그 및 callback 일치 여부를 확인해야 한다. 형식 개선이 의미적 정답률을 개선했다고
주장하지 않는다. 모델 revision 기록/생성 설정 중복 경고 검토는 명세대로 Phase 2에 남겨 두었다.
