# 공통 도구 계약

모든 도구 기반 조건(P1, P1+A, P1+B, M)에 같은 함수를 제공한다. 전략별 분기,
계획 생성, LLM 호출·수정, Runner 또는 LangGraph 통합은 없다.
기존 `agents/schemas.py`는 변경하지 않았다. 실행 단계는 기존 CalculationStep/Operand로
각각 검증해 잘못된 전체 계획에서도 독립적인 오류를 수집한다.

## 인터페이스

```python
search_evidence(question: QuestionInput, query: str | None = None) -> list[Evidence]
read_evidence(question: QuestionInput, evidence_id: str | None = None,
              *, evidence_ids: list[str] | None = None) -> ReadResult | BatchReadResult
execute_plan(plan: CalculationPlan | dict) -> ExecutionResult
check_inputs(question: QuestionInput, plan: CalculationPlan | dict | None,
             provided_evidence_ids: Collection[str],
             final_result: AgentResult | dict | None = None,
             *, execution=None, direct_operand: DocumentOperand | dict | None = None) -> CheckResult
```

QuestionInput은 호스트가 주입하며 파일 경로·정답·평가 프로그램을 받지 않는다.
`provided_evidence_ids`도 호스트가 실제로 전달한 근거 ID 이력으로 관리해야 한다.
LLM이 임의로 제공 이력을 선언하도록 노출하면 이 검증 경계가 무효가 된다.
조회 시 반환한 header/context 역시 Agent에 실제 전달했을 때만 이력에 추가한다.

Step 13 호환 확장: 개별 ID와 ID 목록은 배타적이다. Batch Read는 한 호출로 처리하고,
중복 제거한 원본 Evidence와 요청별 header/context ID, 명확한 열 대응 및 처리 ID 수를 반환한다.
`execution`은 Python이 생성한 정확한 계획/실행 기록의 receipt를 검증한 뒤 계산 재실행만
생략하는 호스트 전용 인자다. LLM JSON 기록은 신뢰하지 않는다. 기존 기록 없는 호출도 유지한다.
`plan=None`은 직접 조회 검증이며 `CheckResult.execution=None`이다. 원본 출처/수치/단위 검사는
계속 수행한다. 자세한 경계와 Agent 집계 정책은 [Step 13](../../docs/strategies.md)을 참조한다.

검색은 기존 R5-Y4-C4 및 K=10 고정이다. 질의가 없으면 원본 질문을 사용한다.
순서가 순위를 나타내며 점수·진단 정보는 반환하지 않는다. 검색기의 원본 Evidence 복사본만 반환한다.

조회는 R3의 보수적 헤더 탐지기를 재사용한다(검색 자체는 R5의 원래 R2 정책 유지).
첫 제공 행이 식별 가능한 헤더이며 같은 열 수로 연결될 때만 header를 반환한다.
인접 표 행은 반환하지 않는다. R4의 명시적 표 설명 문맥 중 단위가 직접 쓰인 문장은
원본 ID와 함께 별도로 제공한다. 단위 관찰은 단위가 모든 행/열에 적용된다는 주장이 아니다.
텍스트 문맥은 동일 pre/post 내 구조적 순서의 앞뒤 최대 1문장이다. 경계는 연결하지 않는다.
알 수 없는 ID는 `unknown_evidence`; 헤더 식별 불가는 `header_unavailable`이다.

## 실행

이항 add/subtract/multiply/divide/power/greater/less/equal/max/min/log,
단항 sqrt/abs만 허용한다. log 순서는 진수, 밑이다. 고정 분기로 실행하며 동적 등록은 없다.
마지막 단계가 최종 출력이다. 비교는 yes/no 문자열이며 숫자로 재사용할 수 없다.
Python int/float 및 math의 결과를 그대로 반환하며 별도 반올림·자동 백분율 환산을 하지 않는다.
정수는 정확히 계산하되 자원 보호를 위해 입력/출력 4096bit 제한과 power 사전 크기 검사를 둔다.
실수 연산에는 Python 부동소수점 정밀도 한계가 있다.

단계마다 operator, 해결된 inputs, result, status(ok/error/blocked), issues를 기록한다.
잘못된 참조, 중복 ID, 피연산자 개수, 연산자, 자료형, 정의역, 0 나눗셈, 오버플로,
비유한 수치를 보고한다. 독립 단계는 앞 단계 실패 후에도 검사/실행한다.
누락된 입력이 있는 연산은 실행하지 않되, 별도로 확인 가능한 0 제수 등은 함께 보고한다.
하나라도 실패하면 전체 result는 null이다. 실행은 문서 수치의 진위를 승인하지 않는다.

## 파싱·단위 검증 경계

`parse_number(raw)`는 원본 raw, value(int/float), unit을 보존한다.
`extract_numbers(text)`는 완전한 수치 토큰만 추출한다. 잘못된 쉼표 그룹을 쪼개거나
부분 문자열을 수치 일치로 인정하지 않는다. 날짜/범위 안의 숫자를 부분 추출하지 않는다.
쉼표, +/−/-, 괄호 음수, .455, $, €, £, ¥, %, USD/EUR/GBP/JPY 및 고정 영문 단위를 지원한다.
백분율 `5%`는 value=5/unit=%이다. `2 million`도 value=2이며 2000000으로 바꾸지 않는다.
퍼센트 비율화·단위 환산이 필요하면 LLM 계획에 명시적 연산이 있어야 한다.
int/float Schema로 표기 정밀도를 보존할 수 없는 리터럴은 거부한다.
수치 후보는 선택된 근거에서 검증 시 추출하며 질문 전체를 사전 정규화하지 않는다.

단위는 수치에 직접 붙은 표기를 우선한다. 제공 이력에 있는 명확한 단위 전용 헤더
(예: USD millions)는 내부 열 대응으로 사용할 수 있다. LLM에 열 번호를 요구하지 않는다.
같은 값이 여러 단위로 반복되면 모호함을 보고한다. 명시 단위가 없으면 무차원으로 가정하지 않는다.
기본 단위 토큰은 소문자 및 단복수만 통일한다. $를 USD로 추정하거나 통화를 환산하지 않는다.
동일 명시 단위의 덧셈/차이/비교, abs, 동일 단위 나눗셈의 무차원 결과 등만 전달한다.
복합 차원, 설명 문장의 단위 적용 범위, 상수를 통한 환산 의도는 확인 불가로 남긴다.

## 검증 결과와 한계

`CheckResult.status`는 valid / invalid / partial이다.
valid는 구현된 기계적 검사에 오류나 미확인 항목이 없다는 뜻이며 의미적 적합성·정답 판정이 아니다.
오류가 있으면 invalid, 오류 없이 미확인/차단 항목만 있으면 partial이다.
각 Issue는 code/status/message/step_id/operand_index/evidence_id/details를 갖는다.
독립 오류를 모으고 선행 근거·실행 검증 실패에 따른 후속 단계 차단도 기록한다.
최종 계산 답은 먼저 정확 비교하고, 서로 다른 비정수 유한 float끼리는 상대 차이와 절대 차이가
모두 1e-12 이하일 때만 표현 오차로 인정한다. 정수(정수값 float 포함), 0, yes/no는 기존 정확
비교를 유지한다. 원본 근거 수치와 직접 조회도 계속 정확 비교한다. 임의 반올림·백분율 변환은
하지 않으며 공식 채점 허용오차와는 별개다. [근거와 한계](../../docs/team_sync_numeric_fix.md)를 참고한다.
정보 부족/실패 상태의 타당성이나 미제공 최종 출력은 성공으로 판정하지 않는다.

ConstantOperand는 실행 가능하지만 스키마에 사용 목적·승인 정책이 없어 모든 상수 사용에
`constant_provenance_unverifiable`를 남긴다. 따라서 문서 수치를 상수로 위장해도 valid가 되지 않는다.
상수 허용 목록이나 목적 필드를 임의로 추가하지 않았다. 정상적인 환산 상수가 포함된 계획도
partial이 될 수 있으며, 향후 승인 정책은 별도 합의가 필요하다.

repair_context에는 원본 질문/qid, 실제 제공 근거의 원본 복사본, 전체 계획, 최종 출력 및 검증 범위가 있다.
issues 전체와 함께 전략 B에 전달할 수 있으나 이 모듈은 재호출하지 않으며 수정 횟수를 결정하지 않는다.
JSON이 허용하지 않는 NaN/Infinity는 진단 스냅샷에 문자열 표식으로 보존한다.
4096bit 초과 정수는 비트 길이로 표시한다. 정상 입력 계획은 값 그대로 보존한다.

새 외부 의존성은 없다. 합성 데이터 테스트:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_tools.py -v
```

기존 검색 회귀 테스트는 test_retrieval*.py를 실행한다. 기존 합의대로 스키마의
test_existing_question_files_roundtrip_without_changes는 eval 질문 접근 때문에 제외한다.
저장소에는 별도의 팀 제안서 원문이 없어 이번 요청 및 docs/schemas.md를 기준으로 구현했다.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_retrieval*.py' -v
.\.venv\Scripts\python.exe -c "import sys, unittest; sys.path.insert(0, 'tests'); import test_schemas; names=unittest.defaultTestLoader.getTestCaseNames(test_schemas.SchemaTests); suite=unittest.TestSuite(test_schemas.SchemaTests(n) for n in names if n != 'test_existing_question_files_roundtrip_without_changes'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"
```
