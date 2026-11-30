# 근거 검색 알고리즘 사전 비교 실험

운영용 `search_evidence`의 알고리즘을 고르기 위한 CPU 개발 실험이다.
S1/S2/S3 × H0/H1 × K={1,3,5,10,15}의 30개 조건을 비교한다.
전체 개발 데이터 비교는 Colab에서 실행한다. 로컬 최소 실행은 `--limit`으로 구분한다.
모델 가중치, GPU, LLM, 외부 추론 API는 사용하지 않는다.

## 파일과 의존성

- `retrieval_methods.py`: QuestionInput만 사용하는 정규화, 인덱스, 순위 생성.
- `evaluation.py`: qid/gold 검증 및 검색 정확도 평가. 검색 모듈은 이를 import하지 않는다.
- `run_experiment.py`: 시간 측정, 선택적 토크나이저, 집계 및 UTF-8 결과 저장.
- `requirements-tokenizer.txt`: 토큰 측정에만 필요한 선택 의존성.
- `../../tests/test_retrieval.py`: 합성 데이터 기반 CPU unittest.

기본 검색에는 기존 Pydantic 외 추가 라이브러리가 없다. BM25, 평가, 테스트는
Python 표준 라이브러리로 구현했다. 선택적 `tokenizers`, `huggingface-hub`는 Qwen의
`tokenizer.json` 한 파일을 로드하는 데만 사용한다. torch/transformers는 필요하지 않다.

## 검색 통제와 수식

검색 대상은 문항 내 표의 각 행과 본문의 각 문장이다. 동점 순서는 **입력 table 배열의
순서, 이어서 입력 text 배열의 순서**로 고정한다. pre/post를 별도로 재정렬하지 않는다.
원본 ID를 유지하며 배열 위치를 ID로 사용하지 않는다. 0점은 제외하고 점수 내림차순으로
안정 정렬한다. 같은 근거는 한 번만 반환한다. ID 중복 입력은 QuestionInput이 거부한다.

- **S1**: `|unique(query_tokens) ∩ unique(document_tokens)|`. 가중치와 길이 보정 없음.
- **S2**: `Σ IDF(t) * tf(t,d)*(k1+1) / (tf(t,d)+k1*(1-b+b*len(d)/avgdl))`.
  `IDF(t)=ln(1+(N-df(t)+0.5)/(df(t)+0.5))`, `k1=1.5`, `b=0.75`.
  합산은 질문의 고유 토큰 기준이다(질문 반복 횟수 가중치 없음).
  N, df, avgdl은 현재 문항의 표·본문 검색 대상에서만 계산한다.
- **S3**: `BM25 + alpha*B + beta*Y`, `alpha=beta=0.5`.
  B는 일치하는 고유 인접 토큰 쌍 수, Y는 일치하는 고유 4자리 연도 형태 수다.

모든 알고리즘은 같은 검색 대상, 정규화, 헤더 정책을 사용한다. 하이퍼파라미터는
설정 객체와 CLI 인자로 관리하며 자동 튜닝하지 않는다. 빈 입력, 빈 질문, avgdl=0이면
해당 점수 계산을 안전하게 건너뛴다. 부동소수 합산도 토큰 정렬 순서로 고정한다.

`build_index(question, header_condition="H0", *, algorithm="S1")`은 시작 시
특징 계산 방식을 선택한다. S1은 토큰과 고유 토큰 집합만, S2는 토큰 빈도·문서 빈도·
평균 길이까지, S3는 이에 Bigram·연도를 더한다. 질문도 S3에서만 Bigram·연도를
계산한다. 미계산 특징은 None이며 `rank`의 알고리즘과 인덱스의 알고리즘이 다르면
ValueError를 발생시킨다. S2/S3 호출자는 algorithm을 명시해야 한다.
독립 실행 시간에는 각 알고리즘에 필요한 특징 계산만 포함된다.

`original_evidence(question)`는 표→본문 순서의 새 Evidence 목록을 만든다.
표 셀을 복사하여 반환 객체 변경이 입력을 바꾸지 않으며, 인덱스와 평가가 공통으로
사용한다. 평가는 문항당 한 번 원본 조회 맵을 만들고 검색 인덱스를 재구축하지 않는다.

## 정규화와 토큰화

검색용 문자열만 소문자화하고 연속 공백을 하나로 줄인다. `1,234,567.50`처럼
올바르게 3자리씩 그룹화된 숫자의 내부 쉼표만 제거한다. `12,34`는 바꾸지 않는다.
연도, 소수, 백분율, 부호, 괄호, 통화 기호, million/billion 등 단위와 불용어를 유지한다.

인덱스의 검색 문자열은 한 번만 정규화하고 그 결과를 내부 토큰화와 search_text에
재사용한다. 외부 tokenize()의 동작은 동일하다. S3 연도 추출은 이 재사용 경로와
분리하여 반드시 정규화 이전 문자열을 사용한다.

토큰은 단어, 부호를 포함한 수치(소수 및 붙어 있는 % 포함), 나머지 개별 기호로 나눈다.
예: `$ (1,234.5%) -20` → `['$', '(', '1234.5%', ')', '-20']`.
기호도 검색 토큰이므로 BM25 길이와 S1 교집합에 포함된다. Bigram은 이 토큰열의
연속된 두 토큰으로 정의하며, 사이의 기호를 건너뛰어 단어를 연결하지 않는다.
표 셀은 ` | `로 연결하며 H0/H1 모두 같은 정책을 사용한다.

연도 보정은 원래 문자열에서 독립된 ASCII 숫자 4자리를 찾는다. 연도 범위를 임의로
제한하거나 실제 연도인지 의미 판별하지 않는다. `2023`, `(2023)`, `2023.`은 포함하며
`FY2023`, `12023`, `2023.5`, `2023%`, `-2023`, `$2023`, `2,023`은 제외한다.
쉼표 제거 전 형태를 검사하여 `2,023`을 연도로 바꾸지 않는다. 붙어 있지 않은 부호/통화
기호는 의미 분석하지 않는다. 따라서 일반 4자리 수를 연도로 오인할 수 있는 한계가 있다.

Stemming, lemmatization, 금융 동의어, 임베딩, 단위 환산, 괄호의 음수 변환은 없다.
반환 Evidence는 원래 문자열·공백·기호·셀 배열이며 검색 문자열을 반환하지 않는다.

## 헤더 정책

- H0: 행과 문장만 사용한다.
- H1: **첫 제공 행**을 후보로 검사한다. `table_0` 존재 여부는 사용하지 않는다.
- 첫 셀에 숫자가 없고, 이후 모든 셀이 공백 제거 후 순수 4자리 ASCII 숫자이며,
  서로 다른 값이 적어도 2개 있을 때만 명확한 연도 헤더로 판별한다.
- 같은 열 개수의 후속 행에만 `행 이름 | 연도: 셀 값 | ...`를 결합한다.
- 후보 행은 검색 대상으로 유지하며 자기 자신에는 결합하지 않는다. 본문도 변경하지 않는다.
- 불명확하거나 열 수가 다른 행, 단일 연도 열, FY2023 등 혼합 형식, 다중 헤더는 결합하지 않는다.

각 순위에 후보 ID, detected, applied, joined_row_count, joined_ids를 기록한다.
H0에서도 후보 판별 결과는 기록하지만 applied는 false다. 단순 휴리스틱이므로 헤더
누락/오판 가능성이 있고, 연도 정보가 여러 행에 반복되면서 BM25 통계도 달라진다.

## 데이터 누출 방지와 검증

CLI는 저장소의 `data_processed/dev_questions.jsonl`, `dev_answers.jsonl`만 읽는다.
평가 split 선택 옵션은 없다. 질문은 QuestionInput으로 검증한 뒤 검색 모듈에 전달한다.
실험 시작 시 정답 파일 바이트를 SHA-256 기록용으로 읽지만 JSONL을 파싱하지 않는다.
모든 순위를 확정한 후 정답 JSONL을 파싱하여 qid로 연결한다. 해시도 검색에는
전달하지 않는다. 검색 모듈은 파일을 읽지 않고 gold, program,
answer, 문항 유형을 받지 않는다. IDF도 문항 사이에 공유하지 않는다.

실제 dev gold_inds는 `list[str]`다. 빈 gold, 잘못된 자료형, 중복 ID, 입력에 없는 ID,
누락된 정답 행 및 유형 오류는 데이터 검증 오류로 기록하고 정확도 집계에서 제외한다.
정상 점수 0 또는 1을 부여하지 않는다. qid 중복/잘못된 JSON은 실행 전체 오류다.
질문에 없는 정답 qid도 별도 오류로 기록한다. 데이터 오류가 있으면 종료 코드는 2다.
기존 데이터셋, 전처리, 공통 스키마는 수정하지 않는다.

## 정확도 집계

문항별 Recall=hit/gold, Precision=hit/실제 반환 수,
All Evidence Hit=모든 gold 포함 여부, Reciprocal Rank=첫 gold 순위의 역수다.
빈 반환의 Precision/RR은 0이다. MRR은 문항별 RR의 산술평균이다.

집계는 all, single, multi, table, text, header_eligible의 6개 그룹이다.
모든 지표는 유효 문항별 산술평균이며 유효 문항 수를 함께 저장한다.
table/text 그룹은 해당 source의 gold가 있는 문항만 포함한다. 그 그룹의 정확도는
**Top-K를 먼저 고른 후 해당 source의 반환과 gold만 남겨서** 계산한다. 따라서
Recall 분모는 그 source의 gold 수, Precision 분모는 그 source의 실제 반환 수이며
RR 순위도 source 내 순위다. 전체 MRR은 원래 혼합 순위로 계산한다.
해당 gold가 없는 source의 점수와 유효 문항이 없는 집계는 null이다(CSV에서는 빈 칸).
header_eligible은 기존 H1 결과에서 한 행 이상 실제 결합된 qid 집합을 사용한다.
동일 알고리즘·K의 H0/H1 유효 qid 집합과 교집합을 취해 양쪽에 동일하게 적용한다.
한쪽이 누락/무효인 문항은 양쪽 비교에서 제외한다. 따라서 문항 수뿐 아니라 실제
qid 집합이 같으며 추가 검색은 없다. 대상이 없으면 유효 수는 0, 지표는 null이다.
all 그룹은 기존대로 전체 유효 문항을 사용하고, 개별 header_info.applied는 유지한다.

## 시간 및 반환 크기

문항당 6개의 기준 순위를 한 번씩 만들고 5개 K에서 공유한다. 실제 문항 수 N에 대해
기준 순위는 `6*N`, 문항별 평가 레코드는 `30*N`이다. 시간 측정은 별도로 각 조합마다
1회 워밍업 후 10회 실행한다(기준 순위 생성과 구분하여 기록).

`time.perf_counter()`로 index(내부 데이터·인덱스 생성), search(질문 토큰화·점수·정렬),
total(인덱스 시작부터 전체 SearchHit 목록 반환까지 경과 시간)을 측정한다.
정답 평가, 파일 저장, 로그, Evidence JSON 직렬화, Qwen 토큰 수 측정은 제외한다.
반복 순위의 일치 검사도 측정 구간 밖에서 수행한다.

시간은 **Top-K 독립 검색 시간이 아닌 전체 순위 생성 비용**이다. 같은 timing_id의
측정값을 K별 레코드에 재사용하므로 K를 가로질러 합산하면 안 된다. Top-K 슬라이싱
비용은 별도로 측정하지 않는다. 문항별 평균/모집단 표준편차와 원시 10회 측정값을 저장한다.
summary의 시간 평균/표준편차는 유효 문항×반복의 측정값을 모아 계산한다. 정확도와
동일한 유효 문항 집합을 사용하며 반복 수와 timing_scope를 기록한다.

반환 크기는 Evidence.model_dump() 목록을 `ensure_ascii=False`, `separators=(',', ':')`
형식의 JSON으로 직렬화한 동일 문자열에서 측정한다. 문자 수는 Unicode 코드 포인트 수다.
Qwen 토큰 수는 **검색 반환 JSON만의 토큰 수**이며 전체 Agent 프롬프트 토큰 수가 아니다.
chat template나 special token을 추가하지 않는다.

토크나이저는 실행당 한 번만 로드한다. `--tokenizer cache`가 기본이며 로컬 캐시만
조회한다. `download`는 Qwen tokenizer.json만 다운로드하며 모델 가중치를 받지 않는다.
`off`는 의도적으로 생략한다. 라이브러리/캐시/네트워크가 없거나 인코딩에 실패하면
토큰 수를 null로 기록하고 원인을 저장한다. 추정값을 넣지 않는다. 가능한 패키지 버전,
해결된 revision 및 tokenizer.json SHA-256을 기록한다. 비교 재실행에서는
`--tokenizer-revision <기록된 commit>`으로 버전을 고정할 수 있다.

## 로컬 실행 (저장소 루트, Python 3.13)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-schemas.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_retrieval.py -v
.\.venv\Scripts\python.exe -m experiments.retrieval.run_experiment --limit 2 --output results/retrieval/smoke --tokenizer cache
```

기존 스키마 테스트는 사용자 합의에 따라 eval 질문 파일을 읽는 1개만 제외한다.
테스트 원본은 수정하지 않는다. 아래 명령은 나머지 18개를 실행하며 데이터 파일 접근
테스트를 건너뛴다. 개발 파일 원본 보존은 검색 최소 실행 및 검색 테스트에서 별도로 확인한다.

```powershell
.\.venv\Scripts\python.exe -c "import sys,unittest; sys.path.insert(0,'tests'); from test_schemas import SchemaTests; names=unittest.defaultTestLoader.getTestCaseNames(SchemaTests); suite=unittest.TestSuite(SchemaTests(n) for n in names if n != 'test_existing_question_files_roundtrip_without_changes'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"
```

선택적 토큰 측정 의존성:

```powershell
.\.venv\Scripts\python.exe -m pip install -r experiments/retrieval/requirements-tokenizer.txt
```

## Colab CPU 실행

런타임 유형에서 하드웨어 가속기를 **None**으로 설정하고 저장소 루트로 이동한다.
기존 저장소를 업로드하거나 clone한 뒤 다음 셀을 실행한다. 아래 상대 경로는 현재
작업 디렉터리가 저장소 루트일 때 유효하다.

```python
!python -m pip install -r requirements-schemas.txt
!python -m pip install -r experiments/retrieval/requirements-tokenizer.txt
!python -m unittest discover -s tests -p test_retrieval.py -v
!python -m experiments.retrieval.run_experiment --tokenizer download --output results/retrieval
```

토크나이저 다운로드에 실패해도 검색·정확도 결과는 생성된다. 완전 오프라인 실행은
`--tokenizer off`를 사용한다. 전체 비교에는 `--limit`을 주지 않는다. 로컬 smoke 결과를
전체 비교 결과로 사용하지 않는다. 출력 디렉터리의 동일 파일명은 재실행 시 덮어쓰므로
실험을 보관하려면 실행마다 다른 `--output`을 사용한다.

## 결과 파일

- `summary.csv`: 30조건×6집계=180행. 유효 수, 정확도, 평균·표준편차 시간,
  반환 문자/토큰/근거 수. 토큰 측정에 성공한 문항 수도 별도 표시한다.
- `per_question.jsonl`: 조건별 전체 순위·점수, Top-K 반환 원문, gold/누락 ID,
  헤더 정보, 정확도, 측정값, 데이터 오류 및 토큰 측정 불가 원인.
- `failures.jsonl`: 유효 문항 중 All Evidence Hit=0인 경우만 질문, 반환 점수/원문,
  누락 근거 원문 및 헤더 정보를 저장한다. 실패 원인은 자동 추론하지 않는다.
- `data_validation_errors.jsonl`: 검색 실패와 구분되는 데이터 검증 오류 목록.
- `experiment_config.json`: UTC 실행 시각, Git commit/dirty 상태, Python/OS/CPU,
  dev 파일 SHA-256, 실제 문항 수·유형, 설정, 헤더 정책, K, 반복 횟수, 토크나이저
  버전 및 상태, 직렬화 정책. smoke의 limit 및 실제 생성 개수도 포함한다.

## 구조 변경 회귀 검증

`results/retrieval/structure_regression/`에 수정 전 소스 4개와 `before.json`,
수정 후 `after.json`, `comparison.json`, 검증 스크립트 `verify.py`를 보존한다.
스크립트는 dev_questions.jsonl만 읽고 기본 설정으로 문항당 6개 전체 순위를 만든다.
정답 읽기, 정확도 평가, 시간 반복 측정은 하지 않는다. qid·알고리즘·헤더별 ID,
순위, 점수, 원본 Evidence, header_info 및 입력 SHA-256을 정확히 비교한다.

수정 전 `python results/retrieval/structure_regression/verify.py before`, 수정 후
같은 명령의 `after` 모드로 생성했다. 스냅샷은 기존 파일 덮어쓰기를 거부하므로
추가 회귀 작업에서는 별도 검증 경로를 사용해야 한다. 실행 시간은 비교하지 않는다.
로컬 최소 실행은 기존 smoke를 보존하도록 `--limit 2 --output
results/retrieval/smoke_structure`를 사용한다. 이 검증으로 성능 개선을 주장하지 않는다.

현재 한계: 단순 표면형 검색과 보수적 단일 헤더 판별, 기호/불용어 공통 토큰 영향,
수치 의미와 금융 동의어 미처리, CPU 타이밍 변동, 토크나이저 미설치 시 토큰 지표 부재.
이번 구현은 운영용 Agent/도구가 아니며 알고리즘 선정은 전체 개발 비교와 실패 검토 후 수행한다.
