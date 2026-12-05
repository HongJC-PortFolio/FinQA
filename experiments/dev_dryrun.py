"""Helpers for the dev-set dry run on Colab T4. CPU-only imports; standard library only.

A dry run is a pilot: it never sets main_experiment/policies_confirmed, runs on dev_questions.jsonl
and must use its own output folders (never mixed with study output). The values chosen here for
warmup/order/cache are for the dry run only, not agreed study defaults.

dev has no unanswerable questions yet (D06 is open), so the refusal path is NOT exercised.
Evaluation questions must not be mixed in to fill that gap.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean

MAIN_QUESTIONS = 92
MAIN_REPETITIONS = 3
CONDITIONS = ['P0', 'P1', 'P1+A', 'P1+B', 'M']
PINNED_GPU_PACKAGES = (
    'transformers==5.24.0',
    'accelerate==1.16.0',
    'bitsandbytes==0.50.2',
    'tokenizers==0.23.3',
    'huggingface-hub==1.33.0',
    'pydantic==2.14.4',
)


def first_qids(repo, count):
    """First `count` dev question IDs, read from the question file only (no answers)."""
    path = Path(repo) / 'data_processed' / 'dev_questions.jsonl'
    qids = [json.loads(line)['qid'] for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return qids[:count]


def dev_config(repo, output, *, revision='main', question_ids=None, resume=False, cache_policy='none'):
    """RunnerConfig dict for a dev dry run over all five conditions, repetition 1."""
    repo = Path(repo)
    return dict(
        questions=(repo / 'data_processed' / 'dev_questions.jsonl').as_posix(),
        dataset_manifest=(repo / 'data_processed' / 'manifest.json').as_posix(),
        output=str(output), revision=revision, local_files_only=False,
        conditions=list(CONDITIONS), repetitions=[1], question_ids=question_ids,
        # order/seed/warmup_calls match D09; cache_policy defaults to 'none' and can be set to 'gc_cuda' for #2 VRAM pilot.
        order='random', seed=42, warmup_calls=1, warmup_prompt='Reply with the number 1.',
        cache_policy=cache_policy, synchronize=True, memory_interval_seconds=0.1,
        gpu_device=0, nvidia_device='0', main_experiment=False, policies_confirmed=False,
        resume=resume)


def measure_monitor_overhead(repeats=20, *, monitor_factory=None, clock=time.perf_counter):
    """Seconds for one GpuMemoryMonitor start()+stop() pair, which sits inside total_latency (R3)."""
    if monitor_factory is None:
        from agents.gpu_memory import GpuMemoryMonitor
        monitor_factory = GpuMemoryMonitor
    seconds = []
    for _ in range(repeats):
        monitor = monitor_factory()
        began = clock()
        monitor.start()
        monitor.stop()
        seconds.append(clock() - began)
    return dict(repeats=repeats, mean=mean(seconds), min=min(seconds), max=max(seconds))


def load_rows(export_dir):
    with (Path(export_dir) / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _f(value):
    return None if value in (None, '') else float(value)


def summarize(rows):
    """Per-condition numbers that decide whether the main study is feasible."""
    out = {}
    present = {r['condition'] for r in rows}
    for condition in [c for c in CONDITIONS if c in present] + sorted(present - set(CONDITIONS)):
        runs = [r for r in rows if r['condition'] == condition]
        total = [_f(r['total_latency']) for r in runs]
        unclassified = [_f(r['total_latency']) - _f(r['llm_latency']) - _f(r['tool_latency'])
                        - _f(r['validation_latency']) for r in runs]
        peaks = [v for v in (_f(r['peak_vram']) for r in runs) if v is not None]
        mean_total = mean(total)
        out[condition] = dict(
            runs=len(runs), status=dict(Counter(r['status'] for r in runs)),
            terminations=dict(Counter(r['termination_reason'] for r in runs)),
            mean_total=mean_total, mean_unclassified=mean(unclassified),
            unclassified_share=mean(unclassified) / mean_total if mean_total else None,
            projected_hours=mean_total * MAIN_QUESTIONS * MAIN_REPETITIONS / 3600,
            vram_runs=len(peaks), max_vram_gb=max(peaks) / 1000 if peaks else None)
    return out


def render_summary(rows):
    stats = summarize(rows)
    lines = ['## 드라이런 요약', '',
             '| 조건 | 실행 | 상태(answered/insufficient/failed) | 평균 시간(초) | 미분류 시간(초, 비율) | 본실험 추정(시간) | 최대 VRAM |',
             '|---|---|---|---|---|---|---|']
    for condition, s in stats.items():
        st = s['status']
        share = 'n/a' if s['unclassified_share'] is None else f"{100 * s['unclassified_share']:.0f}%"
        vram = '미측정' if s['max_vram_gb'] is None else f"{s['max_vram_gb']:.2f} GB ({s['vram_runs']}/{s['runs']})"
        lines.append(f"| {condition} | {s['runs']} | {st.get('answered', 0)}/{st.get('insufficient_evidence', 0)}"
                     f"/{st.get('failed', 0)} | {s['mean_total']:.2f} | {s['mean_unclassified']:.2f} ({share}) | "
                     f"{s['projected_hours']:.2f} | {vram} |")
    lines.append(f"| **합계** | {sum(s['runs'] for s in stats.values())} | | | | "
                 f"**{sum(s['projected_hours'] for s in stats.values()):.2f}** | |")
    lines += ['', '종료 사유(termination_reason):']
    for condition, s in stats.items():
        lines.append(f"- {condition}: " + ', '.join(f'{k} {v}' for k, v in sorted(s['terminations'].items())))
    lines += ['', '### 읽는 법',
              f'- 본실험 추정 = 조건별 평균 시간 × {MAIN_QUESTIONS}문항 × {MAIN_REPETITIONS}회. dev 문항 기준의 대략치이며 '
              '평가 문항의 문서 길이가 다르면 달라진다. Colab 세션 한도와 비교해 분담·재개 계획에 쓴다.',
              '- 미분류 시간 = total_latency − (llm + tool + validation). GPU 모니터 시작·종료, 오케스트레이션, 출력 파싱이 '
              '섞여 있어 모니터 오버헤드만의 값이 아니다. 모니터 단독 오버헤드는 노트북의 별도 측정 셀로 잰다.',
              '- dev에는 정보 부족 문항이 없어(D06 미완) 거부 경로(insufficient_evidence)는 검증되지 않는다. '
              '평가 문항을 섞어 보완하지 않는다.']
    return '\n'.join(lines) + '\n'
