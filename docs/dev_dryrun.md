# dev 드라이런 (Colab T4)

본실험(92문항 × 5조건 × 3회 = 1,380건) 전에 **dev 30문항 × 5조건 × 1회 = 150건**을 실제 T4에서 돌려 보는 파일럿이다. 노트북은 [`notebooks/08_Dev_DryRun.ipynb`](../notebooks/08_Dev_DryRun.ipynb), 보조 코드는 [`experiments/dev_dryrun.py`](../experiments/dev_dryrun.py)다.

첫 실행 결과와 본실험 전 확인할 사항은 [dev_dryrun_findings.md](./dev_dryrun_findings.md)에 있다.

## 규칙
- `main_experiment=False`, dev 질문만 사용한다. 출력 폴더는 본실험과 섞지 않는다(Drive의 `dev_dryrun/` 아래).
- 설정 중 `order='random'`, `warmup_calls=1`, `cache_policy='none'`, `synchronize=True`, `seed=42`는 **드라이런 전용 값**이다. 합의된 본실험 값이 아니며 `policies_confirmed`는 False로 둔다.
- dev에는 정보 부족 문항이 없다(D06 미완). 거부 경로(`insufficient_evidence`)는 이 드라이런으로 검증되지 않는다. 평가 문항을 섞어 보완하지 않는다(본실험 전에 평가 세트 결과를 보는 셈이 된다).

## 실행 순서
1. 노트북 첫 코드 셀의 `COMMIT`(40자 SHA, `experiments/dev_dryrun.py`가 든 커밋)과 `DRIVE_DIR`(Drive 결과 폴더)를 확인한다. 자리표시자(`REPLACE…`)가 남아 있으면 설치 셀이 멈춘다. 코드를 바꿔 새로 커밋하면 `COMMIT`도 그 SHA로 바꾼다.
2. 위에서부터 실행한다: 설치 → Drive 연결 → **모니터 오버헤드 측정(R3)** → 스모크(3문항 × 5조건) → 전체 dev(150건) → 기록 셀.
3. 전체 dev 도중 런타임이 끊기면 `RESUME = True`로 바꾸고 같은 셀을 다시 실행한다. 완료된 실행은 건너뛴다. 이것이 Drive 종료·재개 파일럿이다.

## 결과에서 가져갈 것
| 값 | 어디서 | 쓰임 |
|---|---|---|
| 모델·토크나이저 revision SHA, 패키지 버전 | 마지막 셀(`manifest.json`의 `common.engine`, `common.software`) | 본실험 `revision`, `GPU_PACKAGES` |
| 조건별 평균 시간, 본실험 추정 시간 | 드라이런 요약 표 | 세션 분담·재개 계획 |
| failed 비율, 종료 사유 | 드라이런 요약 표 | P0 출력 계약(R4) |
| 모니터 시작·종료 시간, 미분류 시간 | 오버헤드 측정 셀, 요약 표 | 시간 비교 해석(R3) |
| 재개가 이어졌는지 | 재개 후 `inspect` 결과 | 재개 파일럿 |

## 해석 주의
- 본실험 추정은 조건별 평균 시간 × 92 × 3이며 dev 기준 대략치다. 평가 문항의 문서 길이가 다르면 달라진다.
- 미분류 시간 = `total_latency` − (llm + tool + validation)이다. 모니터 시작·종료, 오케스트레이션, 출력 파싱이 섞여 있어 모니터 오버헤드만의 값이 아니다.
- 150건 결과로 조건 간 우열을 말하지 않는다. 목적은 실행 가능성과 측정 점검이다.

## 로컬 리허설 (GPU 없음)
`tests/test_dev_dryrun.py`는 실제 `dev_questions.jsonl`과 `manifest.json`을 실제 Runner에 넣고(가짜 엔진), 실제 `analyze()`·`export()` 결과를 `report_table`과 요약에 연결한다. pydantic·langgraph·langchain-core가 필요하다.

```bash
pip install -r requirements-schemas.txt -r requirements-agents.txt
python -m unittest discover -s tests -p test_dev_dryrun.py -v
```
