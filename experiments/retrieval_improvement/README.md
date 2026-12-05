# FinQA Retrieval Improvement Experiment

기존 검색 베이스라인을 보존한 독립 CPU 연구 모듈이다. 운영용 search_evidence,
Strategy A/B, Agent는 변경하지 않는다. 문항 ID를 검색 규칙에 사용하지 않으며 R5는 없다.

## 구성과 재사용

- `retrieval_methods.py`: 조건 생성, 기존 BM25 재사용, 독립 보정, M1/M2/M3 및 순위.
- `additional_information.py`: 고정 유효 토큰 정책, 보수적 일반 헤더 판별, 문맥 선택.
- `run_experiment.py`: 측정, 기존 평가 함수와 토크나이저 재사용, 결과 저장, R0 비교.
- `tests/test_retrieval_improvement.py`: 합성 데이터 및 dev 앞 2문항 검증.

기존 `experiments/retrieval/`, 스키마, 데이터, 결과, 의존성 파일은 수정하지 않는다.
기존 `build_index`, `rank`, `original_evidence`, `score_sources`, 직렬화, `stats`,
`TokenCounter` 등을 import한다. 정규화·토큰화·연도 정의 및 BM25의 부동소수 합산
순서를 유지한다. 기본 점수 계산에는 불용어 정책을 새로 적용하지 않는다.
추가 필수 라이브러리는 없다. 토큰 측정 라이브러리는 기존 선택 의존성을 사용한다.

## 조건 수와 점수

| 실험 | 조건 | 개수 |
|---|---|---:|
| R0 | 기존 S3-H1 | 1 |
| R1 | BM25 / +Bigram / +Year / +둘 다 × H0/H1 | 8 |
| R2 | 기존 연도 헤더 범위의 독립 보조 점수 × M/가중치 | 12 |
| R3 | 일반 열 헤더의 독립 보조 점수 × M/가중치 | 12 |
| R4 | 명시적으로 연결된 표 문맥 보조 점수 × M/가중치 | 12 |

총 45개 검색 조건이다. K={5,10,15}이므로 문항당 135개 평가 레코드,
현재 30문항에서 예상 4,050개다. 코드는 실제 문항 수로 계산하며 30을 강제하지 않는다.
M1은 lambda 3개, M2는 lambda 3개×tau 2개, M3는 lambda 3개다.
lambda={0.5,1.0,2.0}, tau={0.1,0.3}; tau는 M2에만 사용한다.

BM25 k1=1.5, b=0.75, Bigram/Year 가중치는 각각 0.5다. R1의 꺼진 구성 요소는
0점으로 기록한다. R2~R4의 S는 원본 근거 S3-H0이며 헤더/문맥을 문서 문자열에
삽입하지 않는다. 따라서 원본 tf/df/문서 길이/평균 길이는 동일하다.

- `S_norm = S / max(S)`, 문항의 최대 S가 0이면 0.
- M1: `S + lambda*A`.
- M2: `S_norm >= tau`이면 `S + lambda*A`, 아니면 S.
- M3: `S + lambda*A*S_norm`.

모든 원본 Evidence를 대상으로 A를 계산한다. S=0이어도 M1은 검색 후보에 들어갈 수
있다. M2의 현재 양수 tau와 M3는 S=0의 후보를 승격하지 않는다. 최종 양수만 반환하며
동점은 기존대로 table 입력 순서→text 입력 순서다. 원본 Evidence는 변경하지 않는다.

## 보조 점수의 분모와 토큰 정책

R2: `|질문 고유 연도 ∩ 헤더 고유 연도| / |질문 고유 연도|`.
기존 years()를 사용하므로 `2,023`을 정규화하여 새 연도로 만들지 않는다.

R3: `|질문 고유 유효 토큰 ∩ 헤더 유효 토큰| / |질문 고유 유효 토큰|`.
후보 헤더 전체 셀의 토큰 합집합을 연결된 각 행에 적용한다. 헤더 자신과 본문에는
보조 점수를 적용하지 않는다.

R4: `|질문 고유 유효 내용 토큰 ∩ 선택 문맥의 유효 내용 토큰 합집합| /
|질문 고유 유효 내용 토큰|`. 선택한 문맥은 최대 2개이며 같은 토큰을 중복 가산하지
않는다. 모든 표 행에 동일한 문맥 A를 적용하고 본문에는 0이다. 문맥이 없거나
어느 실험에서든 분모가 비면 A=0이다.

유효 토큰은 기존 tokenize()를 재사용한 뒤, 영숫자가 전혀 없는 기호 토큰과 아래
고정 일반어만 제외한다. R3/R4 보조 정보 및 문맥 연결 판별에만 적용한다.

```text
a an the and or of to in on at by for from with as
is are was were be been being do does did have has had
it its this that these those what which who whom whose when where how please s
```

net, profit, margin, revenue, income, growth, average, total, difference, per,
share, million, billion 등 금융·비교·단위 단어는 제거하지 않는다. 숫자 토큰과 붙어
있는 부호/백분율도 유지한다. Stemming, 동의어 확장, 수치 해석/환산은 없다.
R4의 '내용 토큰'은 여기에 아래 표 설명 표현 구성 단어를 추가로 제외한다.
이는 표 설명 표현 자체로 문맥이 선택되거나 A가 높아지는 것을 방지한다.

```text
following table below above summarized summarised presented shown set forth
```

## R2와 R3 헤더

R2는 기존 첫 제공 행의 연도 헤더 판별을 그대로 사용한다. 이후 같은 열 수의 행만
연결하며 원본 검색 문자열은 H0다. 기존 H1 인덱스를 추가로 만들지 않는다.

R3도 첫 제공 행만 후보로 보지만 ID가 table_0인지 검사하지 않는다.

1. 2열 이상이며 첫 셀은 빈 값 또는 숫자 없는 문자 항목명/단위다.
2. 나머지 각 셀은 1900~2100 범위의 순수 4자리 연도, `12/31/2023` 또는 `2023-12-31` 같은 날짜 형태,
   월 이름/약어와 숫자, 연도와 문자 항목명의 결합, FY/Q 숫자 표기, 숫자 없는
   문자 항목명·단위, 또는 단일 `%/$/€/£/¥` 기호 중 하나여야 한다.
3. 같은 열 수의 후속 행 중 데이터 열에 숫자 셀이 있는 행이 적어도 하나 있어야 한다.
   숫자 셀은 부호·통화·괄호·쉼표·소수·%를 허용하는 표면형이다. `.455`, `-.455`,
   `(.455)`처럼 정수 부분이 생략된 소수도 포함한다. 값을 변환하지 않는다.
4. 확정 후 같은 열 수의 후속 행만 연결한다. 후보 자신은 연결하지 않는다.

빈 첫 셀, 2열 표, 복합 날짜, `Revenue (millions)`, `Revenue 2023`을 지원한다.
일반 숫자 데이터 행, 숫자로 시작하는 첫 셀, `Item 12`처럼 의미가 불명확한 셀,
단일 열, 후속 수치 행이 없는 후보는 제외하고 reason을 기록한다. 열 수 불일치
행은 excluded_rows에 기록한다. 날짜는 형태만 확인하며 달력 유효성이나 다중 헤더를
해석하지 않는다. 의미 판단이 없는 휴리스틱이므로 텍스트만 있는 표 등은 놓칠 수 있다.

R3의 연도 범위는 실행 날짜와 무관한 고정값 1900~2100(양 끝 포함)이다. 범위 밖
4자리 숫자가 있는 후보 셀은 혼합 항목명/FY/날짜 경로에서도 거부한다. `2,023`처럼
쉼표로 그룹화된 금액은 정규화 후 2023이 되어도 순수 연도로 인정하지 않는다.
순수 연도 셀이 포함된 행은 첫 셀에 year/years/fiscal/period/periods/date/dates 중
하나가 있거나, 첫 셀이 빈 값/단위이고 나머지 열 전체가 서로 다른 연도 2개 이상의
단조 증가·감소 수열(인접 차이 1~10년)일 때만 허용한다. 단일 `Metric | 2023`,
`Revenue | 2023 | 2024` 등은 ambiguous_year_header_structure로 거부한다.
범위 내 금액이 연도 수열과 같은 구조를 가질 수 있어 연도임을 확정하는 규칙은 아니다.
반대로 실제 단일 연도 헤더나 10년을 넘는 간격의 헤더를 놓칠 수 있다.
이 제한은 R3 헤더 판별 전용이며 기존 S3 및 R2/R4 연도·토큰 정책은 바꾸지 않는다.

## R4 문맥 선택 (확정 정책)

본문의 pre/post와 원본 배열 순서를 사용한다. 페이지 좌표나 실제 거리는 없으므로
**물리적 인접성을 주장하지 않는다**. 선택에는 질문·gold·program·문항 유형을 쓰지 않는다.

우선순위는 **pre 전체를 역순으로 검사 → post 전체를 정순으로 검사**다. 원본 ID의
숫자 크기로 정렬하지 않는다. 양쪽을 합쳐 처음 적격한 최대 2개를 선택한다.
따라서 pre에서 2개가 선택되면 post는 선택하지 않는다.

소문자 및 공백 정리 후 다음 고정 표현을 단어 경계로 검사한다.

```text
following table
table below
table above
summarized below
summarised below
presented below
shown below
set forth below
```

적어도 하나의 표현이 있고 **문장과 표 전체 셀 사이에 공통 내용 토큰이 1개 이상**
있어야 한다. 일반 기능어와 위 표현 구성 단어, 순수 기호는 공통 토큰으로 인정하지
않는다. 금융/단위/숫자 토큰은 의미를 임의 제거하지 않고 인정한다.

context_info에 선택 ID, 검사 순서, 원래 배열 위치, matched_phrases, shared_tokens,
선택 여부와 사유를 기록한다. 선택 사유는 explicit_reference_and_shared_content다.
미선택 사유는 no_table, no_table_content_tokens, no_explicit_table_reference,
no_shared_content_tokens, selection_limit_reached다. 전체 미적용에는 no_table,
no_text, no_eligible_context를 기록한다. 적절한 문맥이 없으면 A=0이다.

## 평가·측정·결과

전체 조건의 순위를 확정한 뒤에만 dev_answers.jsonl과 기존 결과를 읽는다.
정답 파일 해시도 이 시점에 계산한다. 검색 함수에는 QuestionInput만 전달된다.
eval 파일은 읽지 않는다. gold 검증, Recall/Precision/All Evidence Hit/RR은 기존
함수를 사용한다. MRR은 문항별 RR 평균이다. Table/Text는 해당 source gold가 있는
문항만 포함하며 Top-K 후 source별 필터링과 그 내부 RR 순위 정책도 유지한다.

그룹은 all/single/multi/table/text/header_eligible이다. 마지막 그룹은 R0의 H1 적용
qid를 모든 조건에서 공통으로 사용한다. 데이터 오류는 별도 기록하고 유효 집계에서
제외한다. 현재 전체 요약 행 수는 45×3×6=810이다.

각 문항·조건마다 기준 순위 1개를 생성하여 K 세 개에서 재사용한다. 시간은 기존처럼
perf_counter, 워밍업 1회·본 측정 10회, 초 단위, 모집단 표준편차다. index는 원본
인덱스와 보조 정보 선택, search는 질문 처리·점수·정렬·점수 진단 구성까지 포함한다.
정답 평가, 파일 저장, JSON 직렬화, Qwen 토큰 측정은 제외한다. v1과는 진단/구성
비용도 다르므로 실행 시간의 직접적인 개선을 주장하지 않는다.
시간은 전체 순위 생성 기준이며 Top-K마다 합산하지 않는다.

반환 문자/토큰은 기존 Evidence 목록 JSON(`ensure_ascii=False`, compact separators)을
동일하게 사용한다. 문자는 Unicode 코드 포인트 수다. Qwen tokenizer.json은 실행당
한 번만 **로컬 캐시**에서 로드한다. special/chat token 없이 반환 JSON만 센다.
캐시/라이브러리가 없으면 null과 원인을 기록하며 추정하지 않는다. 이 runner는
외부 API나 다운로드를 호출하지 않는다. `--tokenizer off`로 명시적 생략도 가능하다.

결과 디렉터리는 기존 경로가 존재하면 실행 전 거부한다. 덮어쓰기 옵션은 없다.

- summary.csv: 조건·집계별 정확도, 시간 평균/표준편차, 반환 크기·유효 수.
- per_question.jsonl: 기존 형식에 condition/experiment ID, 전체 순위, 원본 반환,
  header_info/context_info, score_details를 추가한다. score_details는 0점/미반환
  근거도 포함하며 BM25, Bigram, Year, 원본 S, header/context A, S_norm, 최종 점수를 담는다.
- failures.jsonl: 유효 문항의 All Evidence Hit=0만, 누락 원문·검색 결과·추가 정보 사유.
- data_validation_errors.jsonl: 잘못된 gold 등 데이터 오류. 실패 원인은 자동 추론하지 않는다.
- experiment_config.json: 45조건, 실제/전체 예상 레코드 수, 데이터 해시, Git/환경,
  고정 제외 목록과 선택 표현, 파라미터, 측정/직렬화/토크나이저 상태.
- baseline_reproduction.json: 저장된 v1 S3-H1와 선택 문항의 R0 비교.

R0의 로컬 기존 코드 대비 점수는 정확 일치를 검증한다. 저장된 Colab 결과와는 먼저
정확 일치 여부를 기록하고, 점수에 한해서 절대 오차 1e-12·상대 오차 0으로 별도
compatible_match를 기록한다. ID·순위·원문·정확도 지표·기존 헤더 필드는 정확 일치해야
한다. 실제 로컬에서 기존 코드 자체도 v1 저장값과 약 1e-15 차이가 있어 허용 오차를
분리했다. exact_match=false를 숨기지 않으며 모든 점수 차이를 저장한다. 시간은 비교하지 않는다.
소규모 검증만 실행하며 전체 30문항 재현이나 개선 효과를 검증했다고 주장하지 않는다.

## 실행

저장소 루트의 기존 Python 3.13 환경:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_retrieval*.py -v
.\.venv\Scripts\python.exe -m experiments.retrieval_improvement.run_experiment --limit 2 --output results/retrieval/v2_improvement/smoke_NEW --tokenizer cache
```

기존 스키마 테스트는 eval 질문을 읽는 1개만 제외한다.

```powershell
.\.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'tests'); from test_schemas import SchemaTests; names=unittest.defaultTestLoader.getTestCaseNames(SchemaTests); suite=unittest.TestSuite(SchemaTests(n) for n in names if n != 'test_existing_question_files_roundtrip_without_changes'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"
```

향후 Colab CPU 전체 실행 명령(이번 작업에서는 실행하지 않음):

```python
# CPU 런타임, 저장소 루트에서 실행
!python -m pip install -r requirements-schemas.txt
# 토큰 수가 필요하면 기존 선택 의존성과 Qwen tokenizer.json 로컬 캐시를 미리 준비
!python -m pip install -r experiments/retrieval/requirements-tokenizer.txt
!python -m experiments.retrieval_improvement.run_experiment --full-run --output results/retrieval/v2_improvement/full_run_01 --tokenizer cache
```

정식 실행은 --full-run을 명시해야 하며 smoke는 --limit을 사용한다. 캐시가 없으면
토큰 지표만 null이 되고 검색·평가를 계속한다. 토크나이저 revision 기본값은 저장된
v1의 `a09a35458c702b33eeacc393d103063234e8bc28`이다.

## 한계

보수적 표면형 헤더·문맥 규칙은 다중 헤더, 여러 표 설명, 암시적인 관계를 놓치거나
오인할 수 있다. 표와 문장 간 공통 토큰 1개는 의미 관계의 증명이 아니다. pre 우선
정책은 물리적 거리 추정이 아니다. R4 동일 보조 점수가 여러 행에 적용되어 M1이
표를 과도하게 올릴 가능성은 M2/M3와 비교해야 한다. D025 같은 암시적 계산 피연산자
추론을 별도로 해결하지 않는다. D011의 gold 날짜 불일치 가능성은 데이터 한계로만
기록하며 정답을 변경하지 않는다. R1~R4 분석 전에는 조합 R5를 구현하지 않는다.
