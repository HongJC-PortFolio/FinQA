# dev 드라이런 결과와 본실험 전 확인할 사항

2026-12-05에 Colab T4에서 dev 30문항 × 5조건 × 1회(150건)를 한 번 돌린 결과다. 실행 방법은 [dev_dryrun.md](./dev_dryrun.md)에 있다. 이 문서는 **본실험을 시작하기 전에 팀이 정해야 하거나 고쳐야 할 네 가지**와 그 근거를 적는다. 조건 간 우열을 말하는 문서가 아니다.

## 실행 조건
- 코드 커밋 `b4ccbd46863f1a814d60ec158477350486ee1257`, 모델 `Qwen/Qwen2.5-7B-Instruct`(4bit nf4), GPU Tesla T4, 세션 1개.
- `main_experiment=False`, `repetitions=[1]`. 아래 값은 **드라이런 전용**이며 합의된 본실험 값이 아니다: `order=random`, `seed=42`, `warmup_calls=1`, `cache_policy=none`, `synchronize=True`.
- 패키지: transformers 5.24.0, torch 2.14.1+cu130, bitsandbytes 0.50.2, accelerate 1.16.0, CUDA 13.0, Python 3.13.16.
- 결과 파일은 Drive `06_기말프로젝트/지능형소프트웨어/dev_dryrun/`의 `run1_full/`, `analysis_full_20261205_105342/`, `export_full_20261205_105342/`에 있다.

## 결과 (dev 30문항, 1회)

| | P0 | P1 | P1+A | P1+B | M |
|---|---|---|---|---|---|
| 정답률 | 0.0% | 20.0% | 16.7% | 0.0% | 16.7% |
| 오거절률 | 76.7% | 33.3% | 13.3% | 26.7% | 13.3% |
| failed (건) | 4 | 0 | 9 | 12 | 9 |
| 문항당 시간 (초) | 1.62 | 28.21 | 7.42 | 30.61 | 9.22 |
| 문항당 LLM 호출 | 1.00 | 4.13 | 1.00 | 4.53 | 1.20 |
| 문항당 입력 토큰 | 1,326 | 12,996 | 3,705 | 16,716 | 5,026 |

- 정답률은 공식 scorer로 계산했다. 문항이 30개이고 1회뿐이라 한 문항이 3.3%p이다. 조건 간 차이로 읽지 않는다.
- 조건별 평균 시간 × 92 × 3을 합치면 약 5.9시간이다(P1+B 2.35, P1 2.16, M 0.71, P1+A 0.57, P0 0.12). dev 문서 기준 대략치이며 세션 분담의 참고용이다.
- 미분류 시간(`total_latency` − llm − tool − validation)은 실행당 0.05~0.07초다. R3(모니터 시작·종료 시간이 모든 조건에 상수로 들어가는 문제)의 상한으로 볼 수 있다. 모니터 단독 값은 노트북 출력에만 있어 이 문서에는 없다.

## 1. 모델 SHA가 기록되지 않는다 (본실험 차단)

**관찰.** 실행 기록(`manifest.json`)의 `model_revision`이 `null`이다. 토크나이저 `tokenizer_revision`은 `a09a35458c702b33eeacc393d103063234e8bc28`로 잡혔다.

**원인.** [`agents/llm_engine.py:82`](../agents/llm_engine.py#L82)가 `model.config._commit_hash`를 읽는데, 이 환경(transformers 5.24.0 + 4bit 양자화 로드)에서는 값이 비어 있다.

**영향.** `main_experiment=True`는 모델과 토크나이저 SHA가 모두 40자 16진수가 아니면 시작하지 않는다([`agent_runner.py:157-161`](../experiments/agent_runner.py#L157-L161)). 지금 코드로는 본실험이 시작되지 않는다.

**제안.** 모델 SHA를 `config._commit_hash` 대신 다운로드한 스냅샷에서 얻는다(`snapshot_download`가 돌려주는 경로의 디렉터리 이름, 또는 Hub의 `model_info(...).sha`). 어느 쪽이든 실제 로드한 스냅샷과 같은 값인지 확인해야 한다. `agents/llm_engine.py`는 에이전트 담당 파일이라 수정 방식은 담당자와 정한다.

## 2. 조건 간 VRAM을 비교할 수 없다

**관찰.** 다섯 조건의 최대 VRAM이 모두 10,936 MB로 같다. 실행 순서로 보면 torch가 확보한 메모리(`torch_reserved_mb`)가 150건 내내 줄지 않고 늘기만 했고(6,493 → 10,689 MB), 최고점은 141번째 실행(P1+B)에서 나왔다. 반면 torch가 실제 쓴 메모리(`torch_allocated_mb`)는 실행마다 다르다(5,803~7,432 MB). 확보 메모리가 올라간 횟수는 150건 중 7번이다. 실행별 nvidia-smi 최고점은 확보 메모리보다 150건 모두 246~247 MB 크다(CUDA 컨텍스트로 보인다). 즉 nvidia-smi 값은 확보 메모리를 그대로 따라간다.

**원인(추정).** nvidia-smi 값은 프로세스가 확보한 메모리 전체를 보여 준다. 이번 드라이런이 `cache_policy=none`이라 실행 사이에 확보한 메모리를 돌려주지 않았고, 한 번 올라간 최고점이 이후 모든 실행과 모든 조건에 남았다. 러너에는 `gc_cuda` 정책이 있고([`agent_runner.py:98-99`](../experiments/agent_runner.py#L98-L99)) 실행 전에 `empty_cache()`를 부른다. **`gc_cuda`로 바꾸면 조건 간 값이 달라지는지는 아직 측정하지 않았다.**

**영향.** 이대로는 "M이 P1보다 VRAM을 덜 쓴다" 같은 문장을 쓸 수 없다. 메모리는 채점표의 10점 항목이다. 보고서의 VRAM 줄은 모든 조건에 같은 값이 나온다.

**제안.** `cache_policy`를 팀이 정한다(`policies_confirmed`가 참이 되는 조건 중 하나). 후보는 (a) `gc_cuda`로 매 실행 전에 비우기, (b) 조건별로 새 프로세스에서 실행하기다. 정하기 전에 dev 몇 문항으로 `gc_cuda`를 한 번 재측정해 값이 조건별로 갈리는지 본다. 어느 쪽이든 모델 가중치가 차지하는 기본 메모리는 모든 조건에 포함된다는 설명을 보고서에 유지한다.

## 3. P0가 문서를 주어도 거부하고, 식을 쓰면 실패한다

**관찰.**
- P0는 23/30건에서 `INSUFFICIENT_INFORMATION`으로 답했다. 답한 것은 3건이고 3건 모두 오답이다.
- D002는 문서에 필요한 값이 있고 P1은 296,048로 맞혔다. 같은 문서를 받은 P0는 `INSUFFICIENT_INFORMATION`을 냈다.
- failed 4건은 `p0_output_failure`(`not a complete supported numeric literal`)다. D005에서 모델이 `(17430.8 - 16831.9) / 16831.9 * 100 = 3.57%`라고 답했고, 파서([`agents/p0.py:44`](../agents/p0.py#L44), [`agents/tools/numbers.py:57`](../agents/tools/numbers.py#L57))가 숫자 하나가 아니라서 거부했다.

**영향.** P0 정답률이 0%라 P1 대비 개선폭이 기준선 문제인지 P0 프롬프트·파서 문제인지 가려지지 않는다. 오거절률 76.7%는 D05의 규칙("찾을 수 없으면 거부")이 P0에서 어떻게 읽히는지와 관련이 있을 수 있다. 이 데이터만으로 원인을 단정하지 않는다.

**확인할 것.** P0 프롬프트의 거부 문구와 "숫자 하나만" 출력 규칙(R4)을 어떻게 둘지 정한다. P0는 고정 기준선이라 P1과 같은 프롬프트 정책(`ANSWER_POLICY`)을 쓰는 것이 전제다. 프롬프트를 바꾸면 dev에서 다시 돌려 확인한다(평가 문항으로 튜닝하지 않는다).

## 4. 계획 실행 조건의 failed가 많다

| 조건 | failed | 종료 사유 |
|---|---|---|
| P1+A | 9/30 | json_parse_failure 3, schema_validation_failure 4, plan_execution_failed 2 |
| M | 9/30 | json_parse_failure 4, schema_validation_failure 4, repair_validation_failed 1 |
| P1+B | 12/30 | repair_validation_failed 8, schema_validation_failure 3, repair_output_failure 1 |
| P1 | 0/30 | |

failed는 오거절로 세지 않고 따로 집계하지만 정답률에는 오답으로 반영된다(M의 정답 5건은 성공한 21건 중 일부다). A·B의 기여를 말하기 전에 failed 원인(JSON 형식, 스키마, 수정 단계 실패)을 줄여야 한다. 이번에는 사유별 건수만 확인했고 개별 출력은 읽지 않았다.

## 한계
- dev에는 정보 부족 문항이 없어(D06 미완) 거부 경로(`insufficient_evidence`)는 이번에도 검증되지 않았다. P0의 높은 거부율이 옳은 거부인지 판단할 수 없다.
- 1회 실행이라 반복 간 변동을 볼 수 없다. 세션이 하나뿐이라 Drive 종료·재개 파일럿도 실행되지 않았다.
- 정답률이 낮은 이유는 이번에 분석하지 않았다. P1 오답 중에는 문서 수치를 잘못 고른 경우와 단위를 바꿔 쓴 경우가 섞여 보이지만, 건별로 원인을 가리지 않았다.

## 팀이 정할 것
1. 모델 SHA를 어떻게 얻을지, 수정은 누가 할지 (1번).
2. `cache_policy`와 VRAM 측정 방식 (2번). 재측정 결과를 본 뒤 결정하는 것을 제안한다.
3. P0의 거부 문구와 출력 규칙 (3번).
4. 계획 실행 조건의 failed를 줄이는 작업 범위 (4번).

번호는 논의 문서에 올릴 때 팀의 Q 번호 체계에 맞춰 붙인다.
