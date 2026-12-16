# B8: 단위 환산 누락 검증 (후속 연구용 독립 옵션)

B8 = B5 + Python 검증 1개(`scale_conversion_missing`). 기본 동작과 A1_B5를 비롯한 기존 조건은 그대로입니다.
B8을 선택했을 때만 새 검증이 적용됩니다. B7(H08)은 보류 중이라 번호만 비워 둡니다.

## B5와의 차이

| 항목 | B5 | B8 |
|---|---|---|
| 최초 프롬프트·문법 | A1, `plan_response` | 같음 |
| check_inputs 옵션 | `currency_omission_partial` | 같은 옵션 + `scale_conversion_check=True` |
| Repair 조건 | 검증 `failed` | 같음 (새 오류도 `failed`) |
| Repair 프롬프트·계약·문법 | `b3_repair_prompt`, PlannedOrInsufficient, `planned_or_insufficient_response_arity` | 같음 |
| 호출 예산 | 최초 1회 + Repair 최대 1회 | 같음 |
| 수용 정책 | B5 | 같음 |

`verification_definition('B8')`은 B5 정의와 `variant`, `check_options`, `scale_check` 세 키만 다릅니다.
`scale_check`는 오류 코드와 `agents/tools/scale_check.py`의 SHA-256(LF 정규화)입니다.
저장된 B1–B6 manifest의 정의는 변경 후에도 그대로 일치합니다.

## 검증 규칙 (`agents/tools/scale_check.py`)

아래 조건이 모두 확정될 때만 오류 1개를 추가합니다. 하나라도 확정되지 않으면 아무것도 추가하지 않고, 기존 검증 결과가 그대로 남습니다.

1. **요구 배율**: 질문에 명시적인 결과 단위 표현이 정확히 1종 있어야 합니다(`in millions`, `in thousands of dollars`, `in $ millions`, `into billions`). 또한 질문의 다른 곳에 다른 배율 단어가 없어야 합니다. `in millions of <달러 이외>`(예: shares)는 복합 단위로 보고 제외합니다.
2. **원천 배율**: 경로의 모든 문서 피연산자가 같은 명시적 배율을 가져야 합니다. 배율은 숫자 자체의 단위(`$ 1,234 million`)에서 가져옵니다. 숫자에 단위가 없으면 표의 열 단위 라벨이나 표 캡션에서 가져옵니다. 표 캡션은 `detect_general_header`가 그 행과 연결한 헤더 행의 첫 칸이 단위만 있는 칸(예: `( in thousands )`)이고, 헤더 행도 실제로 제공된 경우에만 씁니다. `%`·주식·복합 단위 값은 추정하지 않습니다.
3. **경로**: 마지막 단계부터 결과 참조만 따라갑니다. 최종 결과와 무관한 단계는 보지 않습니다. 허용하는 단계는 세 가지입니다.
   - 같은 배율 금액끼리의 add/subtract
   - 금액 1개와 1000의 거듭제곱 상수의 multiply/divide (환산, 양방향)
   - 금액 1개를 작은 정수 개수(2–10, 예: 평균)로 나누는 divide

   이 밖의 경로(비율, 금액끼리의 곱·나눗셈, 그 밖의 상수·연산자)를 만나면 판단을 중단합니다.
4. 경로에 환산이 없고 원천 배율이 요구 배율과 다를 때만 `scale_conversion_missing`(error)를 추가합니다.

환산 단계가 하나라도 있는 경로는 방향·결과와 상관없이 이 검증에서 판단하지 않습니다. 따라서 1000이 있다는 이유만으로 통과시키거나 오류로 판정하지 않으며, 그런 경로는 기존 검증에 맡깁니다.

오류 메시지에는 요구 배율, 원천 배율, "계산 경로에서 환산을 찾지 못함"만 적습니다. 정답 값, 수정된 계획, 상수 값은 제공하지 않습니다.
details에는 `source_scale`, `required_scale`, `evidence_ids`, `path_steps`가 들어갑니다.

다음 경우에는 적용하지 않습니다.
- 직접 조회(direct) 경로. 기존 의미를 확장하지 않습니다.
- 실행이 실패한 계획
- 수치로 답하지 않은 답변(`insufficient_evidence` 등)

## 실험

- **실험 A** (`experiments/repair_diagnostic/c0_repair.py`): 21번 진단의 저장된 C0 계획 70개를 대상으로, B5는 실패가 아니고 B8만 실패하는 계획(`new`)에 B8 Repair를 1회 호출합니다.
  - 최초 계획은 다시 호출하지 않습니다.
  - 저장된 C0 출력 원문을 같은 A1 메시지 뒤에 다시 넣고, Python이 계획을 새로 실행해 B5·B8 검증을 다시 계산합니다. 저장된 실행 기록은 신뢰하지 않습니다.
  - 다시 계산한 B5 상태가 저장값과 다르면 중단합니다.
  - 진단 결과이며 M 결과가 아닙니다.
  - 결과 루트는 `finQA_b8_c0_repair/`입니다.
- **실험 B** (`experiments/scale_check_experiment.py`): A1_B8 전체 M을 dev 30 + dev_unans 10에 실행합니다.
  - 기존 Runner·저장 방식을 그대로 씁니다. 결과 루트는 `finQA_scale_check_experiment/A1_B8/<split>/<shard>/`입니다.
  - 분석은 P1·A1_B5(읽기 전용)와 비교합니다. `initial_identity`, `compatibility`, `scale_check` 표를 만듭니다.
- 노트북: `notebooks/23_Scale_Check_Runner.ipynb`(GPU; 기본값 실험 A만), `notebooks/24_Scale_Check_Analysis.ipynb`(CPU).

## 한계

- 단위가 본문 문장에만 있는 rows 배치의 값은 전파하지 않습니다(미검출 1/17). "표와 무관한 문장의 단위를 전파하지 않는다"는 원칙에 따른 것입니다.
- 표 캡션 규칙(헤더 행 첫 칸의 단위 전용 문구)은 기존 열 단위 라벨 규칙에 더한 B8 전용 해석입니다. 기존 check_inputs 단위 전파에는 쓰지 않습니다.
- 개수 나눗셈 범위 2–10은 설계상 선택입니다. 이 범위를 벗어나는 경로는 판단하지 않습니다.
- 질문 표현 규칙은 영어 단위 표현에 한정됩니다. 배율이 질문에 명시되지 않으면 추정하지 않습니다.
- 검출은 정답 복구가 아닙니다. Repair 후 정답 전환은 실험 A/B에서 따로 측정합니다.
