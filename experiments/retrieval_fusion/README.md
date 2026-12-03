# R5: 독립 연도 헤더·표 설명 문맥 결합 실험

기존 `retrieval` 및 `retrieval_improvement`를 수정하지 않는 독립 CPU 실험이다.
Agent 통합, 모델 추론, 가중치 학습, 특정 문항 예외 처리를 하지 않는다.

## 점수 및 조건

`S_final = S + alpha * A_year + beta * A_context`

- `S`: 기존 S3-H0의 BM25 + Bigram + Year 점수. `component_scores()`를 그대로 호출하며 기본 k1=1.5, b=0.75, Bigram/Year 계수 각각 0.5를 유지한다.
- `A_year`: 기존 R2 인덱스의 연도 집합과 질문 고유 연도 간 일치 비율. R2의 기존 헤더 탐지 및 동일 열 수 후속 행 연결을 그대로 사용한다. R3의 개선 헤더 규칙을 사용하지 않는다.
- `A_context`: 기존 R4가 선택한 문맥의 유효 토큰과 질문 고유 유효 토큰 간 일치 비율. 고정 제외 목록, 명시적 표 설명 표현, pre 역순 우선 후 post 정순, 합계 최대 2개 정책을 그대로 사용한다. 물리적 거리가 아니라 구조적 순서이다.
- 두 분모가 각각 0이면 해당 보조 점수는 0. 텍스트 근거의 표 보조 점수는 0이다.
- 기존 정규화 원점수는 분석용으로 기록하지만 R5 계산에는 사용하지 않는다. 임계값, 최대 점수 선택, 비례 반영을 추가하지 않는다.
- 양수 점수만 반환하고 안정 정렬로 동점을 처리한다. 원본 table 다음 text 순서, Evidence ID와 셀/문장 내용은 보존한다.

alpha와 beta는 각각 `[0, 0.5, 1, 2, 3, 4]`이다. Cartesian product 36개:
통제 1개, 연도 단독 5개, 문맥 단독 5개, 결합 25개. ID는 `R5-Y2-C4` 형태이다.
R5의 alpha/beta는 기존 S3 내부 Bigram/Year 계수와 별개이다.
Top-K는 5/10/15. 30문항이면 고유 순위 1,080개, 평가 3,240개, 요약 648행이다.
문항 수는 입력에서 계산하며 코드에 30을 고정하지 않는다.

## 구현과 비용

- `retrieval_methods.py`: 조건, R2/R4 인덱스 어댑터, 독립 가중 가산과 점수 상세 기록.
- `run_experiment.py`: 검색 완료 후 평가, 측정, 결과 저장. 기존 v2 `evaluate()` 및 `summarize()`를 재사용한다.
- `regression.py`: 기존 정식 v2 결과와 7개 대응 조건 비교.
- `tests/test_retrieval_fusion.py`: 합성 입력 및 첫 2개 dev 문항으로 단위/회귀 검사.

조건·문항별 저장할 전체 순위는 한 번 생성해 모든 K에서 재사용한다.
시간 측정은 별도로 warmup 1회, 측정 10회이며 매번 인덱스를 새로 만든다.
Index latency에 R2와 R4 두 인덱스의 생성 비용(중복되는 S3 기본 특징 계산 포함)을 모두 넣는다.
Search latency에는 S3 구성 점수, 두 보조 점수, 가중 가산, 정렬 및 진단 정보 생성이 포함된다.
Total latency는 두 구간의 합이며 단위는 초이다. 평가·직렬화·토큰 계수·저장 결과 비교는 제외한다.
조건/반복 간 사전 계산이나 특징 캐시는 없다. 현재 구성의 실제 비용을 측정하며 최소 비용 구현이라는 주장은 하지 않는다.
요약 시간은 기존과 같이 문항×측정 반복의 평균과 모집단 표준편차이며 K별 시간을 별도 검색 비용으로 합산하면 안 된다.

## 평가 및 데이터 경계

질문 입력은 `data_processed/dev_questions.jsonl`만 사용한다. 정답 파일의 SHA256 읽기와 실제 JSONL 파싱은
모두 **전체 검색 순위 생성 및 시간 측정 후** 이루어진다. 정답은 오프라인 평가 전용이다.
eval split, GPU, LLM, 외부 추론 API를 사용하지 않는다.

평가 그룹은 all/single/multi/table/text/header_eligible 6개이다.
Table/Text 지표는 해당 출처의 gold가 있는 유효 문항만 대상으로, 반환 근거와 gold를 출처별로 필터링한다.
MRR도 필터링된 순위 기준이다. 정보가 없는 그룹은 문항 수 0, 지표 null(CSV 빈 칸)이다.
header_eligible은 기존 R0-H1에서 실제 한 행 이상 헤더가 결합되는 qid 집합이다.
R2의 동일 열 수 연결 여부가 정확히 같은 집합을 제공하므로 추가 검색 없이 사용한다.
기존 집계 함수에 전달하는 내부 cohort 표식은 평가/저장 레코드에 포함되지 않는다.
부적절한 gold는 데이터 오류로 기록하고 해당 문항을 지표에서 제외한다.

토큰 수는 반환 Evidence 리스트의 compact UTF-8 JSON(`ensure_ascii=False`, `separators=(',', ':')`)만 계수한다.
Chat template/special token 및 Agent 전체 프롬프트는 포함하지 않는다. 문자 수는 Unicode code point 수이다.
기존 Qwen/Qwen2.5-7B-Instruct tokenizer.json만 사용하며 모델 가중치는 로드하지 않는다.

- revision: `a09a35458c702b33eeacc393d103063234e8bc28`
- SHA256: `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`

기존 v1 기록과 같은 ID/revision/SHA256을 기록·확인한다. 불일치 시 토큰 계수를 비활성화하고 사유를 남긴다.
`cache`는 local_files_only=True이며 다운로드하지 않는다. 캐시/선택적 라이브러리가 없거나 `off`이면
토큰 수는 null이고 token_error를 남긴다. 토큰 의존성 및 필수 라이브러리는 추가하지 않았다.

## 회귀 검증

`--reference-dir`에 **정식 R0~R4 전체 실행** 디렉터리를 지정한다. Smoke 결과는 기준으로 수락하지 않는다.
기존 결과가 없으면 baseline_reproduction.json에 unavailable을 기록한다. 미검증을 통과 처리하지 않는다.

| R5 | 기존 조건 |
|---|---|
| Y0-C0 | R1-H0-B1Y1 |
| Y0.5-C0 / Y1-C0 / Y2-C0 | R2-M1-L0.5 / L1 / L2 |
| Y0-C0.5 / Y0-C1 / Y0-C2 | R4-M1-L0.5 / L1 / L2 |

전체 순위·Evidence ID·원본 내용·반환 순서·gold/누락 gold·Recall/Precision/All Hit/MRR는 정확히 비교한다.
점수는 exact와 abs<=1e-12, rel=0을 구분하고 최대 차이 및 문항/조건/K별 불일치를 기록한다.
시간은 비교하지 않는다. 데이터 해시와 기본 검색 설정도 확인한다.
토큰 수는 양쪽 측정값이 있고 tokenizer ID/resolved revision/SHA256이 같아야 전체 일치로 인정한다.
`retrieval_exact_match`/`retrieval_compatible_match`는 검색/평가 항목의 비교이며,
`exact_match`/`compatible_match`는 토큰 검증까지 완료해야 true이다. 토큰 미검증은 partial이다.
정식 기준 파일이 없을 때 기존 함수 직접 비교는 단위 테스트로 수행하며 이를 저장 결과 회귀 통과로 대체하지 않는다.

## 실행

저장소 루트에서 실행한다. 기존 출력 디렉터리가 있으면 실행 전에 거부하며 덮어쓰지 않는다.
항상 새 출력 경로를 지정한다. 출력은 experiment_config.json, baseline_reproduction.json,
per_question.jsonl, summary.csv, failures.jsonl, data_validation_errors.jsonl 여섯 파일이다.
문항별 레코드에 원점수 구성 요소, 두 보조 점수와 가중값, 최종 점수, 헤더/문맥 선택 사유,
반환/누락 근거, 평가 및 효율성 지표가 들어간다.

로컬 Smoke (CPU, 첫 2문항):

```powershell
.\.venv\Scripts\python.exe -m experiments.retrieval_fusion.run_experiment --limit 2 --tokenizer off --output results/retrieval/v3_fusion/smoke_20261204
```

Colab CPU 정식 실행 (사용자가 실행; 아래 기준 경로를 실제 정식 v2 결과 경로로 바꾼다).
동일 tokenizer가 로컬 캐시에 준비되어 있어야 토큰 비교가 가능하다. 이 실행기는 다운로드하지 않는다.

```bash
python -m experiments.retrieval_fusion.run_experiment --full-run --tokenizer cache --reference-dir results/retrieval/v2_improvement/full_run_01 --output results/retrieval/v3_fusion/full_run_01
```

참조 미지정/누락 및 토큰 미측정은 명시적으로 기록하며 실행 자체는 성공할 수 있다.
종료 코드만으로 회귀 검증 통과를 판단하지 말고 baseline_reproduction.json의 status와 일치 필드를 확인한다.
데이터 오류, 비교 불일치, 부적합한 기준 파일은 종료 코드 2이다.

검색 테스트:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_retrieval*.py' -v
```

스키마 테스트는 `test_existing_question_files_roundtrip_without_changes`만 제외한다(eval 질문 접근 방지).
정식 30문항 성능 비교는 이 구현 작업에서 실행하지 않는다. 성공 문항 합집합은 R5 성능이나 이론적 상한이 아니다.

```powershell
.\.venv\Scripts\python.exe -c "import sys, unittest; sys.path.insert(0, 'tests'); import test_schemas; names=unittest.defaultTestLoader.getTestCaseNames(test_schemas.SchemaTests); suite=unittest.TestSuite(test_schemas.SchemaTests(n) for n in names if n != 'test_existing_question_files_roundtrip_without_changes'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"
```

## 로컬 구현 검증 기록 (2026-12-04)

Python 3.13.9 `.venv`에서 기존 retrieval 28개, improvement 25개, 신규 fusion 20개,
스키마 18개가 통과했다. 위 eval 접근 테스트 1개만 제외했다.
Windows 샌드박스의 임시 디렉터리 권한 문제로 검색 테스트는 허용된 권한 환경에서 재실행했다.

신규 테스트는 조건/가산/범위 검증, 기존 R2·R4 허용 가중치 직접 비교, 원본 보존,
동점·0점 정책, Top-K 재사용, 시간 반복 수, header_eligible 실제 qid 집합과 null 처리,
평가·저장 구조, 덮어쓰기 방지, 정답 해시/파싱 순서, 저장 비교의 허용 오차·출처·토큰 검증을 포함한다.
실제 D001/D002의 7개 대응 조건(14개 순위, K별 42개 평가 비교)은 원본 근거·순위·점수·누락 gold·평가 지표가
완전히 일치했다. 불일치 0건, 최대 점수 차이 0. 토큰은 측정하지 않아 전체 항목 검증 완료로 표기하지 않았다.

Smoke 출력: `results/retrieval/v3_fusion/smoke_20261204/`.
입력 파일의 실제 문항 수는 30이며 실행 대상은 첫 2개(D001/D002)뿐이다.

| 항목 | 예상 | 실제 |
|---|---:|---:|
| 조건 | 36 | 36 |
| 고유 검색 순위 | 72 | 72 |
| 평가 레코드 | 216 | 216 |
| 요약 행 | 648 | 648 |
| warmup+측정 검색 | 792 | 792 |

필수 파일 6개, 모든 K의 동일 순위 재사용, 점수 가산식, 반환 Evidence 형식을 확인했다.
데이터 검증 오류 0건. 실패 레코드 0건은 이 2문항 Smoke에만 해당하며 성능 향상의 근거가 아니다.
로컬 `huggingface_hub`/`tokenizers`가 없어 `--tokenizer off`를 사용했으며 토큰은 null이다.
정식 v2 결과가 로컬에 없어 저장 결과 회귀 상태는 unavailable이다. 정식 실행에서 기준 경로와 캐시를 제공해 검증해야 한다.
기존 코드/결과 수정, 새 의존성 추가, 전체 정식 성능 실험, commit/push/PR은 수행하지 않았다.
