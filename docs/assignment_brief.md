# 기말 프로젝트 안내 요약 (교수님 `기말프로젝트_안내.pdf` 3~6쪽)

원본 PDF는 저장소에 없다. 이 문서는 팀이 같은 기준으로 설계·검토하도록 PDF 내용을 옮겨 적은 것이다. 마감일은 PDF에 나와 있지 않다.

## 목표와 환경
- 고정된 7B 오픈소스 LLM 위에 에이전트 설계를 적용해 **베이스라인 대비 성능 향상**을 측정한다.
- Google Colab(T4 16GB), LangGraph, Hugging Face 오픈소스 모델. **모든 팀 동일 모델**(기본 Qwen2.5-7B-Instruct, 4-bit). 외부 API 모델 금지, 14B 이상 제외.
- 단일·멀티 에이전트 여부는 자유. 전략 ①ReAct 추론 성능 향상 ②도구 사용 적절성 향상 ③메모리 관리·지식 검색 효율화 중 1개 이상.
- 실행 방식은 Ollama(권장) 또는 transformers 4-bit 중 **팀 내 하나로 고정**한다.

## 비교 대상
| 조건 | 내용 |
|---|---|
| P0 | 아무 전략 없이 모델에 질문만 입력 |
| P1 | 같은 도구를 준 기본 ReAct 루프 |
| M | 선택 전략을 적용한 팀 설계 |
| 절제 | M에서 부품을 하나씩 빼고 재측정해 효과를 낸 부품을 식별 |

보고 문장 형식: "P1 대비 정확도 +Δ, 호출 수 ×k, 추론 시간 ×t, 최대 VRAM n GB"

## 평가 기준 (100점)
| 기준 | 배점 | 측정 지표 | 측정 방법 |
|---|---|---|---|
| 답변 품질·정확도 | 30 | 전체·유형별 정확도, '답할 수 없음' 정답률 | 코드 채점기, 3회 평균 |
| 추론 시간 | 15 | 문항당 평균 시간(sec/item) | 같은 T4, 같은 서빙 방식 |
| 비용 | 15 | 문항당 모델 호출 수, 입출력 토큰 수 | LangChain 콜백 카운터 |
| 메모리 사용 | 10 | 최대 VRAM, 최대 컨텍스트 길이 | nvidia-smi, 컨텍스트 로그 |
| 설계 근거·절제 실험 | 20 | 전략 선택 이유, 부품별 기여 | 결과표 + 절제표 |
| 재현성·보고 | 10 | Colab 재실행, 세트 고정 증빙, 보고서, 발표 | 채점자 재실행 |

정확도만으로는 50점 이하다. 시간·비용·메모리를 함께 보고해야 만점이 가능하다.

## 감점
- 평가 세트 사후 변경 −20
- 외부 API 사용 −25
- 파이프라인별 모델 상이 −15

## 결과 보고표 만들기 (분석 단계)

`experiments.runner_analysis`와 `agent_runner export`가 끝난 뒤, GPU 없이 실행한다.

```bash
python -m experiments.report_table ANALYSIS_DIR EXPORT_DIR report.md   # report.md는 새 파일이어야 함
```

- 입력: `ANALYSIS_DIR/analysis.json`(공식 채점기 요약), `EXPORT_DIR/metrics.csv`(실행별 지표). 정답 파일은 열지 않는다.
- 최대 VRAM은 실행별 `peak_vram`(십진 MB)의 최댓값을 GB로 환산한다. 측정하지 못한 실행은 제외하고 건수를 표에 적는다.
- 테스트: `python -m unittest discover -s tests -p test_report_table.py`

## 현재 저장소와의 대응 (2026-12-05, main `a924c4d` 기준 + 이 브랜치의 report_table)
코드를 읽고 검색한 결과이며 실행으로 확인한 것은 아니다(이 점검 환경에는 의존 패키지가 없어 테스트를 돌리지 않았다).

| PDF 요구 | 저장소 | 상태 |
|---|---|---|
| 모델 고정 | `agents/model_loader.py`의 `MODEL_ID`, `experiments/agent_runner.py`가 불일치 시 중단 | 대응됨 |
| LangChain 콜백 카운터 | `agents/harness.py`의 `CallCounter` | 대응됨 |
| 최대 VRAM·컨텍스트 길이 | `agents/gpu_memory.py`(nvidia-smi), `input_context_length` | 대응됨 |
| 3회 평균 | 92문항 × 5조건 × 3회 설계(PR #10) | 설계됨, 본실험 미실행 |
| 평가 세트 고정 | `data_processed/manifest.json` 해시 | 대응됨 |
| 실행 방식 하나로 고정 | transformers + bitsandbytes nf4가 쓰이나 이를 기록한 결정 문서 없음 | 결정 기록 필요 |
| 같은 서빙 방식의 시간 측정 | 모든 에이전트가 `monitor.start()` 앞에서 시계를 시작하고 `monitor.stop()` 뒤에 `total_latency`를 계산해(`agents/harness.py` `finish`), 모니터 시작·종료 시간이 모든 조건에 같은 상수로 포함됨. 조건 간 비교는 공정하나 빠른 조건의 ×t를 1에 가깝게 함. 크기는 미측정(`notebooks/08_Dev_DryRun.ipynb`가 T4에서 측정) | 확인됨(크기 미측정) |
| dev 드라이런 | `notebooks/08_Dev_DryRun.ipynb`, `experiments/dev_dryrun.py`(사용법은 `docs/dev_dryrun.md`). 실제 dev 파일·manifest를 가짜 엔진으로 Runner → analyze → report_table까지 통과시키는 CPU 리허설 테스트 있음. T4 실행은 아직 안 함 | 준비됨, 실행 전 |
| 조건별 평균 비교표 | `experiments/runner_analysis.py`가 `comparison.csv`(조건별 정확도·평균 비용)를 만듦. 최대 VRAM·최대 컨텍스트, 유형별 값, 회차 변동, P1 대비 비율은 없음 | 부분 대응 |
| 보고 문장(Δ, ×k, ×t, VRAM)·절제표 | `experiments/report_table.py`가 `analysis.json`과 `metrics.csv`로 결과표, P1 대비 문장, 절제표(B = M − P1+A, A = M − P1+B)를 만듦. 합성 데이터 테스트만 통과했고 실제 실행 결과로는 돌려 보지 않음 | 구현됨, 실전 미검증 |
| 조건 이름 | 코드는 `P0, P1, P1+A, P1+B, M`(`experiments/runner_config.py`), README는 `M−B, M−A`로 표기. Q06·Q07 미결 | 미완 |
| 외부 API 미사용 | 검색한 범위에서 외부 모델 호출 없음, 전체 정독은 하지 않음 | 부분 확인 |
