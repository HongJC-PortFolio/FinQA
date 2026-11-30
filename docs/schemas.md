# 공통 스키마 계약과 미확정 사항

`agents/schemas.py`는 Pydantic v2 기반의 구조 검증만 수행한다. 파일 읽기,
평가 정답 접근, 수치 추출, 실행기, 전략 B의 의미 검증이나 수정은 포함하지 않는다.
모든 모델은 필수 필드, 엄격한 자료형, 미정의 필드 금지, NaN/Infinity 금지를 적용한다.
문자열 숫자나 bool을 수치로 변환하지 않는다. 생성 및 model_validate 계열이 검증 경계이며,
model_construct, 검증 없는 model_copy(update=...), 생성 후 리스트 변경은 사용하지 않아야 한다.
변경한 입력은 다시 model_validate로 검증해야 한다.

## 입출력

| 모델 | 필드 및 자료형 |
|---|---|
| TextEvidence | id: str, part: Literal[pre, post], sent: str |
| TableEvidence | id: str, cells: list[str] |
| QuestionInput | qid: str, question: str, text: list[TextEvidence], table: list[TableEvidence] |
| Evidence | evidence_id: str, source_type: Literal[table, text], raw_content: str 또는 list[str] |
| CalculationPlan | steps: list[CalculationStep] (1개 이상, 순서 보존) |
| CalculationStep | step_id: str, operator: str, operands: list[Operand] (1개 이상) |
| DocumentOperand | kind: Literal[document], value: int 또는 float, evidence_id: str |
| ConstantOperand | kind: Literal[constant], value: int 또는 float |
| ResultOperand | kind: Literal[result], step_id: str |
| AgentResult | status: Literal[answered, insufficient_evidence, failed], answer: int 또는 float 또는 Literal[yes, no] 또는 None, unit: str 또는 None, evidence_ids: list[str], calculation_summary: str 또는 None |
| ExecutionMetrics | total_latency, llm_latency, tool_latency, validation_latency: float; llm_calls, tool_calls, input_tokens, output_tokens, max_context_length, repair_count: int; peak_vram: float 또는 None |

QuestionInput은 본문과 표 전체에서 중복 ID를 거부한다. ID 패턴, 연속성, 헤더,
열 개수, 숫자/단위 의미는 가정하지 않는다. 빈 근거 배열도 허용한다.
문자열, 공백, 표 셀 및 배열 순서를 보존하며 JSON의 키 순서/공백까지 보존하는 것은 아니다.
평가 관련 필드는 다른 미정의 필드와 동일하게 모든 중첩 모델에서 거부한다.

Evidence는 표면 table이면 원본 cells 배열, text이면 원본 sent 문자열을 받는다.
원본 ID 이외의 정보는 중복 저장하지 않는다. 주변 문맥이 필요하면 도구가 별도의
Evidence 목록으로 전달할 수 있다. 문맥 응답 포맷은 이번 범위에 포함하지 않는다.

AgentResult의 status와 answer는 필수다. answered에는 유한 수치 또는 소문자 yes/no가
필요하고 나머지 두 상태는 명시적 null이 필요하다. unit과 calculation_summary는
기본 None, evidence_ids는 기본 빈 리스트로 P0를 지원한다. 이 필드는 호출 측에서
구성할 수 있으며 모든 필드를 LLM이 생성할 필요가 없다. 정답 여부를 판단하지 않는다.

## 계산 계획: 구조와 실행 정책의 경계

현재 필드명과 kind/step_id 객체는 구조 검증을 위한 **잠정 표현**이다.
최종 LLM 프롬프트/실행기용 참조 문법으로 확정한 것이 아니다.
`#0` 등의 문자열 참조 DSL은 도입하지 않았다. 참조는 앞서 등장한 고유 step_id만
허용하여 누락/자기/미래 참조 및 순환을 막으며 중간 결과 재사용은 가능하다.
문서 수치의 위치는 원본 행/문장 evidence_id 수준까지만 표현한다.

다음 사항은 추가 논의가 필요하다.

- 전체 연산자 목록과 연산별 인자 수/의미: 현재 operator는 코드 표현식이 아닌 ASCII
  식별자 형태만 검증한다. 알 수 없는 이름의 구조적 통과는 실행 허가가 아니다.
- 상수 허용 정책: constant 종류는 구분하지만 특정 값 목록이나 사용 조건은 정하지 않는다.
  임의의 유한 수치를 담을 수 있다는 것은 실험에서 그 상수가 허용된다는 뜻이 아니다.
- 최종 참조 문법 및 셀/문자 범위 선택자: 현재 원본 ID와 단계 ID만 사용한다.
  한 문장/행에 여러 숫자가 있을 때 정확한 위치 선택 방식은 미확정이다.
- 최종 단계 결과 선택 및 연산의 수치 정밀도/반올림 정책은 실행기 설계에서 결정해야 한다.

실행 코드는 없다. 향후 실행기는 합의된 연산자 허용 목록과 상수 정책을 먼저 적용하고
고정된 Python 함수로 dispatch해야 한다. operator나 입력을 eval/exec에 넘겨서는 안 된다.
스키마 통과만으로 실행 가능한 계획이라고 간주하지 않는다.
근거 존재/수치 일치, 단위 일관성, 결과-답변 일치, 오류 수정은 구현하지 않았다.

## 측정 계약

모든 측정 필드는 필수이며 음수를 허용하지 않는다. 시간은 초, peak_vram은 MB다.
peak_vram=None은 GPU 미사용/측정 불가, 0은 실제 0 측정이다.
호출/토큰/시간은 초기 실행과 수정 작업을 합산한다. max_context_length는 호출별 최댓값,
peak_vram은 문항 실행 중 최댓값이며 합산하지 않는다.
repair_count 상한은 공통 구조에서 강제하지 않고 전략 B가 최대 1회를 통제한다.

llm_latency, tool_latency, validation_latency는 서로 배타적인 시간 구간이다.
도구 안에서 검증하더라도 검증 시간은 validation_latency에만 포함한다.
total_latency는 문항 전체 경과 시간이며 오버헤드/병렬 실행 때문에 하위 시간의 합과
같다고 강제하지 않는다. 스키마만으로 실제 중복 계측 여부를 확인할 수는 없으며
추후 계측 코드가 이 계약을 준수해야 한다.

## 의존성과 테스트

런타임 의존성은 `requirements-schemas.txt`의 `pydantic>=2.12,<3`이다.
테스트는 표준 라이브러리 unittest로 실행하므로 테스트 전용 의존성이 없다.
Python 3.13 이상에서 사용 가능한 문법을 사용한다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-schemas.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_schemas.py -v
```

테스트는 GPU, 모델, 외부 API 없이 실행한다. 기존 dev/eval 질문 파일 130건만 읽고
원본 값의 무손실 roundtrip을 확인하며 정답 파일/manifest는 읽지 않는다.
