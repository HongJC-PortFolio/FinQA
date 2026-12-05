# 팀원용 실험 실행 가이드

## 시작

`notebooks/06_Experiment_Runner.ipynb`는 Colab T4 추론용,
`notebooks/07_Experiment_Analysis.ipynb`는 GPU 없는 취합/채점용이다.
저장소에 기존 노트북이 없어 notebooks/에 추가했다. 두 파일의 설정 셀만 변경한다.

현재 작업은 commit/push하지 않았다. 먼저 담당자가 Runner 파일을 포함한 커밋을 게시한 후
노트북 COMMIT에 그 SHA를 넣는다. 기존 da9fccb에는 Runner가 없으므로 그대로 쓰지 않는다.
06의 GPU_PACKAGES에는 GPU 파일럿에서 확인한 정확한 라이브러리 버전을 넣는다.
Colab의 기존 torch/CUDA를 임의로 교체하지 말고 팀원 간 버전을 맞춘다.
07의 표 출력은 Colab 기본 pandas를 사용하며 실행 모듈에는 신규 의존성이 없다.

1. GPU 런타임 T4 선택, clone/commit 고정 및 의존성 설치 셀 실행.
2. Drive 연결 후 개인별 서로 다른 OUTPUT 폴더 지정.
3. 공통 조건/데이터/모델 SHA를 맞추고 selected_conditions, question_ids,
   selected_repetitions 또는 pairs로 담당 범위 선택.
4. warmup/order/seed/cache/synchronize를 팀 합의대로 설정하고 policies_confirmed=True로 변경.
   예시 값은 본실험 권장값이나 합의값이 아니다.
5. 실행 셀에서 새 Python 프로세스로 모델 한 번 로드 → 선택 실행 → 즉시 저장.
6. inspect로 전체/선택 범위 누락 확인. 재개는 같은 설정에서 resume=True.
7. 07에서 개별 폴더를 새 폴더로 merge → export → 공식 채점 → 표 출력.

## 실행 계약

```python
run_experiment(RunnerConfig(...))
# CPU 테스트 주입: engine_factory, runtime, provenance_factory
```

```bash
python -m experiments.agent_runner run runner_config.json
python -m experiments.agent_runner inspect /path/to/run
python -m experiments.agent_runner merge /path/to/new_merge /path/to/member1 /path/to/member2
python -m experiments.agent_runner export /path/to/new_merge /path/to/new_export
python -m experiments.runner_analysis /path/to/new_merge data_processed/eval_answers.jsonl /path/to/new_analysis
```

main_experiment=True에서는 92문항, 5조건, 1~3회차, 합의 확인, T4 CUDA 및 확인된 revision을
검사한다. 질문 파일의 SHA-256/qid와 팀 manifest의 92(40/40/12) 구성을 검증한다.
manifest에서는 메타데이터만 읽고 Agent에는 QuestionInput만 전달한다. 정답 JSONL은 열지 않는다.
파일명 질문 검사와 strict QuestionInput 검증도 적용한다. 별도 프로세스의 analyze만 정답을 읽는다.

분담 시 conditions/repetitions는 전체 실험 범위로 유지하고 selected_*를 사용한다.
전체 기대 수 1380과 세션 선택 기대 수/누락을 구분한다. 공통 실험 범위를 다르게 정의한
폴더는 병합할 수 없다. 수정/실패 재실행은 덮어쓰기 대신 별도 실험 폴더에서 수행한다.

## 저장 및 무결성

- manifest.json: 공통 설정, 질문/manifest 해시, 요청·확인 revision, 양자화/생성 설정,
  코드 commit/source 해시, Python/패키지/CUDA, GPU 모델/드라이버, 측정 단위.
- sessions/: 세션 UUID, Git 작업 트리, GPU UUID/PCI 정보, 실제 설정·순서·입력 경로.
- warmup-*.json: 워밍업 원문/비용/실패. 문항 지표에는 합산하지 않음.
- runs/: qid×조건×회차의 해시 파일명. AgentRun 전체(정규화/검증/repair 로그,
  callback, coverage, GPU 보조지표 포함)를 저장한다. 모든 상태가 완료 기록이다.
- export: 원본 results.jsonl, 분석용 metrics.csv. 기존 경로에는 쓰지 않는다.

JSON은 payload SHA-256을 동반하고 임시 파일에 flush/fsync 후 rename한다.
단일 writer lock으로 같은 출력 경로의 동시 쓰기를 거절한다. 손상, .tmp, 중복 키,
설정/데이터/code/revision/소프트웨어 불일치는 자동 덮어쓰기/선택하지 않는다.
GPU UUID는 세션별로 보존하되 병합 동일 조건에는 포함하지 않는다.
저장 완료 전 프로세스가 죽은 실행은 재개 때 다시 실행될 수 있다(추론 exactly-once 보장은 아님).

강제 런타임 종료로 남은 lock은 다른 writer가 없다는 사용자 확인 후 노트북의 복구 셀로
이름을 바꿔 보존한다. .tmp/손상 기록은 보존·조사 후 수동 복구해야 한다.
Google Drive의 원격 동기화 완료까지 로컬 fsync가 보장하지는 않으므로 실제 Drive 종료/재연결
파일럿이 필요하다. 여러 런타임은 반드시 별도 폴더에 저장한 뒤 merge한다.

## 환경과 지연시간

세션당 같은 Engine을 공유한다. 모델 로딩/워밍업/GC/cache/실행 seed 설정/저장은 Agent
함수 밖이다. Agent가 반환한 ExecutionMetrics를 변경하지 않는다.
cache_policy=none/gc/gc_cuda, 워밍업 횟수/문구, 순차/seed 무작위 순서를 선택할 수 있다.
실행별 seed는 공통 seed+고유 키로 결정하여 분담/재개와 독립적이다.
기존 monitor가 문항 시작 시 peak를 초기화하고 동기화한다. synchronize는 Runner 준비
단계의 추가 동기화 설정이며 Engine/monitor의 필수 동기화를 끄는 스위치가 아니다.
모델 revision 미확인은 만들어 채우지 않고 본실험에서 거절한다.
Engine의 generation_config 중복 경고는 생성 설정 변경 금지에 따라 이번에는 수정하지 않았다.

## 공식 채점 및 표

runner_analysis는 조건×회차별 qid/result JSONL을 만든 뒤 공식 load_results/score 함수를
그대로 호출한다. scorer 변경이나 별도 정답 판정은 없다. 정답 hash와 qid를 확인한다.
기본은 전체 누락이 있으면 중단한다. --allow-partial을 명시하면 탐색적 채점만 허용하며
누락은 공식 정책대로 failed에 포함된다. 파일 중복 qid와 데이터 불일치는 계속 오류다.

comparison.csv는 조건별 정확도, 정보 부족 정확도, 오거절률, 사람 답 예외 정답 수,
저장된 실행의 실패율 및 latency/token/call/VRAM 평균을 제공한다.
실패 실행도 비용 평균에 포함하고 미실행 건은 비용 평균에서 제외한다.
미측정 VRAM은 None이며 평균의 측정 건수를 같이 기록한다. 토큰은 기존 관측 누적값이며
미측정 coverage 건수와 callback 불일치를 함께 보고한다. 고급 통계/시각화는 하지 않는다.

## CPU 검증과 남은 확인

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_experiment_runner.py -v
```

Runner 테스트는 실제 Agent 5종에 Fake Engine을 연결하며 합성 데이터만 쓴다.
manifest/1380 범위/선택 실행, 저장/재개/failed 보존, 중복/손상/설정 거부,
통합/누락, scorer adapter, 워밍업 및 노트북 코드 셀 문법을 검증한다.
기존 회귀의 eval roundtrip 1개와 dev 정답 접근 검색 테스트 2개는 기존 합의대로 제외한다.

실제 GPU 추론/모델 다운로드/평가 실행은 하지 않았다. 최신 함수로 T4 통합 재검증,
GPU 패키지 버전 합의, Drive 저장/종료/재개 파일럿이 필요하다.
기존 Agent/프롬프트/수치 검증/검색/데이터/scorer는 수정하지 않았다.
