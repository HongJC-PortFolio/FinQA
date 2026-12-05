# 공통 Qwen Engine · 파서 · 측정 계약

## 출처와 범위

기준 브랜치 feat/agent-harness, 기준 커밋 76e3c5f에서 시작했다.
현재 브랜치에 없던 모델 로더를 로컬 remote-tracking ref
`origin/baseline/p0`의 `b09150e:agents/model_loader.py`에서 가져와 최소한으로 확장했다.
NF4/FP16/Double Quantization/device_map=auto/eval 설정과 tokenizer/model 반환 순서는 동일하다.
무거운 import를 load_model 내부로 옮기고 revision/local_files_only와 캐시 기반 revision 기록만 추가했다.
같은 커밋의 agents/p0.py에서 chat template 호출 및 입력 길이 이후 토큰 디코딩 방식을 재사용했다.
P0의 128토큰 상한은 이번 명시적 공통 요구에 따라 768로 변경했다. P0 코드를 병합하지 않았다.
별도 팀 제안서 원문은 저장소에서 확인되지 않아 이번 요구와 기존 코드/Schema를 기준으로 한다.

실제 모델 로딩/GPU 실행/다운로드는 이번 구현 검증에서 하지 않는다.
모듈 import만으로 torch/transformers를 import하거나 GPU를 초기화하지 않는다.

## 인터페이스

```python
load_model(*, revision=None, local_files_only=False) -> tuple[tokenizer, model]
QwenEngine(tokenizer, model, *, runtime=None, clock=time.perf_counter, context_limit=None)
QwenEngine.from_pretrained(*, revision=None, local_files_only=False) -> QwenEngine
engine.generate(messages: list[dict]) -> GenerationResult
engine.metadata() -> dict

parse_json(raw_response: str) -> ParseResult
validate_schema(parsed: ParseResult, schema: type[BaseModel]) -> ParseResult

MetricsAccumulator.add(call: CallMetrics)
MetricsAccumulator.coverage() -> dict
MetricsAccumulator.snapshot(*, total_latency, tool_latency, validation_latency,
                            tool_calls, repair_count, peak_vram) -> ExecutionMetrics
CallMetrics.callback_payload() -> dict

GpuMemoryMonitor(*, cuda=None, sampler=None, device=0,
                 nvidia_device='0', interval_seconds=0.1)
monitor.start() -> GpuMemoryMonitor
monitor.stop() -> MemoryResult
```

Engine을 한 번 만들어 여러 문항에서 재사용한다. 생성 호출 중 모델을 다시 로드하지 않는다.
CPU Fake에는 runtime(inference_mode/synchronize/is_oom), tokenizer, model 및 clock을 주입한다.
호스트 메시지는 role(system/user/assistant)와 문자열 content로 이루어진 단일 대화 배치이다.
Tool 프로토콜 통합은 향후 Harness 범위이며 이 모듈은 도구를 실행하지 않는다.

공통 모델: Qwen/Qwen2.5-7B-Instruct, 4-bit NF4, FP16, Double Quantization, auto device map, eval.
공통 생성: do_sample=False / max_new_tokens=768 / num_beams=1 / use_cache=True.
체크포인트에 남아 있는 sampling 설정은 복사한 generation_config에서 None으로 비활성화한다.
원본 모델 generation_config는 수정하지 않는다. 응답 디코딩은 신규 토큰만 대상으로 하고 원문 공백을 보존한다.
MAX_LLM_CALLS=8, MAX_TOOL_CALLS=8은 설정 상수이며 Engine이 호출 횟수를 제어하지 않는다.

metadata는 요청 revision과 실제 확인 가능한 model/tokenizer commit SHA, 라이브러리 버전을 분리한다.
tokenizer SHA는 init_kwargs 또는 로컬 캐시 snapshots 경로에서 얻는다. 확인 불가면 None이며
main 등의 브랜치명을 실제 revision으로 주장하지 않는다. 정식 실험에서는 동일한 commit을 명시적으로 pin한다.

## 파싱과 오류 경계

Engine은 일반 텍스트도 반환한다. JSON 사용 시 parse_json 후 validate_schema를 별도로 호출한다.
일반 JSON 또는 단일 JSON Markdown 블록만 허용하며 앞뒤 설명, 복수 객체, 중복 키,
NaN/Infinity/오버플로한 JSON 수치를 거부한다. 객체 선택·필드 교정·수치 보정은 하지 않는다.
Schema 검증은 기존 Schema의 구조 검증뿐이다. CalculationPlan 연산 허용성/근거 일치는 기존 Tool의 책임이다.

- json_parse_failure: JSON 문법/복수 객체/모호한 블록 실패. category=output_format.
- schema_validation_failure: Pydantic 실패. category=schema. 원본과 파싱된 값 보존.
- token_limit_reached: 생성 토큰 수가 768에 도달했음을 별도 bool로 표시. 완성된 JSON일 수도 있어 실패로 단정하지 않는다.
- incomplete: Engine은 None(일반 텍스트만으로 판단 불가), 파서는 열린 괄호/문자열/코드블록 또는 빈 출력 여부를 별도 표시한다. 의미적 완전성을 보장하는 값은 아니다.
- context_length_exceeded: 실제 입력 길이 + 768 예약량이 확인 가능한 context limit을 넘음. 자르거나 출력 한도를 축소하지 않으며 모델 호출은 0회.
- context_limit_unknown: 용량을 확인할 수 없어 안전한 추론을 시작하지 않음.
- gpu_oom: runtime이 CUDA OOM으로 식별한 예외.
- model_inference_failure: template/tokenize/transfer/generate/decode/synchronization 등 기타 실행 실패.

Engine 오류의 category=system이며 계획의 타당성 오류와 구분한다. 자동 재시도/LLM 수정은 없다.
입력 제한은 모델 max_position_embeddings, tokenizer 유효 model_max_length, 선택적 더 작은 사용자 제한의 최솟값이다.
RoPE 확장 등을 통한 추가 용량은 자동 추정하지 않는다.

## 측정

perf_counter로 초기 CUDA 동기화 직후부터 chat template/토크나이징, 장치 전송, 생성, 디코딩,
최종 CUDA 동기화까지 측정한다. 모델 로딩은 Engine 생성 이전에 끝나므로 호출 latency에 포함되지 않는다.
TorchRuntime은 auto map을 고려해 가용 CUDA 장치를 동기화한다. 실제 GPU 시간은 CPU 테스트로 검증하지 않는다.

입력 토큰은 chat template이 반환한 input_ids 길이, 출력 토큰은 실제 반환된 신규 토큰 수이다.
EOS 등 생성된 special token도 출력 토큰 수에 포함하지만 텍스트 디코딩에서는 제외한다.
generate에 진입한 경우만 model_called=True이며 실패한 generate도 1회로 센다.
토크나이징/context 검사 실패는 0회지만 측정된 처리 시간은 보존한다.
생성 실패로 출력 길이를 모르면 None이다. 추정치로 채우지 않는다.

ExecutionMetrics는 누적 토큰 수를 int로 요구하므로 snapshot은 **관측된 합계**를 제공한다.
실패 시 실제 비용의 하한일 수 있으므로 coverage의 input_tokens_unknown/output_tokens_unknown/attempts를
반드시 함께 저장한다. None인 개별 비용을 실제 0 측정으로 보고하지 않는다.
max_context_length는 호출 시도 중 확인된 최대 입력 길이다.
repair 과정 호출도 같은 add로 누적할 수 있다. Total/Tool/Validation latency와 Tool Calls/Repair Count는
호스트가 독립적으로 전달하며 Validation 시간을 Tool 시간에 중복 포함하지 않아야 한다.
파서 시간은 LLM latency에 포함하지 않는다.

callback_payload는 추후 LangChain 콜백에 전달할 plain dict이다. 별도의 콜백/카운터를 생성하지 않는다.
Harness에서 이 수치와 콜백 수치를 두 번 누적하면 안 된다.

## 메모리 수명주기

모델 로딩 후 문항 시작에 monitor.start(), 종료/예외 시 finally에서 stop() 또는 context manager를 사용한다.
시작 샘플은 상주 모델 메모리를 포함한다. 기본 주기는 0.1초이며 시작/종료에도 샘플링한다.
nvidia-smi의 memory.used(MiB)를 1024²/10⁶ 배율로 decimal MB로 변환한다.
torch max_memory_allocated/reserved(bytes)는 10⁶으로 나눈다. 세 지표는 합산하지 않는다.
ExecutionMetrics.peak_vram에는 MemoryResult.peak_vram만 연결한다. 보조 지표는 별도 저장한다.

기본 nvidia_device='0' 및 PyTorch device=0은 단일 T4를 전제한다. CUDA_VISIBLE_DEVICES/다중 GPU에서는
물리 GPU index 또는 UUID와 논리 CUDA device를 호스트가 명시적으로 맞춰야 한다.
주 지표는 해당 GPU 전체 사용량으로 다른 프로세스도 포함하며 짧은 순간 peak를 놓칠 수 있다.
문항 시작 시 torch peak를 초기화한다. 동시 문항 측정은 장치 전역 peak 초기화와 충돌하므로 지원하지 않는다.
샘플 하나라도 실패하면 주 지표는 None으로 반환하여 일부 샘플 최대치를 완전한 측정으로 주장하지 않는다.
각 PyTorch 보조 지표의 실패도 해당 값 None으로 기록한다. 실제 성공한 0 샘플은 0이다.
stop은 event를 설정하고 스레드를 join한다. 기본 nvidia-smi subprocess timeout은 2초이다.
주입 sampler도 유한 시간 안에 반환해야 한다. 중단 불가능한 사용자 sampler는 지원하지 않는다.

## CPU 검증과 남은 GPU 확인

새 필수 의존성이나 Schema 변경은 없다. 기존 Pydantic 및 표준 라이브러리로 CPU 테스트를 수행한다.
실제 GPU 실행에는 기존 로더의 torch/transformers/accelerate/bitsandbytes 환경이 필요하다.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_llm_engine.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_tools.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_retrieval*.py' -v
.\.venv\Scripts\python.exe -c "import sys, unittest; sys.path.insert(0, 'tests'); import test_schemas; names=unittest.defaultTestLoader.getTestCaseNames(test_schemas.SchemaTests); suite=unittest.TestSuite(test_schemas.SchemaTests(n) for n in names if n != 'test_existing_question_files_roundtrip_without_changes'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"
```

정식 GPU 실험에서는 라이브러리 버전별 NF4/FP16 로드, 실제 tokenizer/model revision,
greedy generation_config 호환성, context 용량, T4 OOM, 동기화 시간, nvidia-smi 권한/장치 대응,
상주 모델 포함 메모리와 샘플링 간격에 따른 peak 누락 정도를 확인해야 한다.
