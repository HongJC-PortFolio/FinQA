"""Report tables from a finished analysis. CPU only, standard library only.

Inputs are the outputs of the existing pipeline; nothing is re-scored here and the answer
file is never opened:
  analysis.json  (experiments.runner_analysis)  official per-repetition scorer summaries
  metrics.csv    (agent_runner export)          one row per saved execution, failed included

Produces the proposal section 10 result table, the "P1 대비" report sentences required by the
course brief, and the ablation table (B = M - P1+A, A = M - P1+B).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

MB_PER_GB = 1000.0  # agents/gpu_memory.py records decimal MB (bytes / 1e6)
BASE = 'P1'

NOTES = [
    '3회 반복은 실행 안정성과 측정 변동을 보는 절차이며 독립 표본이나 유의성의 근거가 아니다. '
    '평가 세트는 팀이 만든 92문항 혼합 세트이고 공식 FinQA 전체 벤치마크 성능이 아니다.',
    '시간·호출·토큰은 저장된 모든 실행(failed 포함)의 문항당 평균이다. 미실행 건은 제외한다. '
    '시간(total_latency)에는 GPU 모니터 시작·종료 시간이 모든 조건에 같은 상수로 들어 있다(코드에서 확인, 크기는 '
    'T4에서 측정해야 함). 이 상수는 빠른 조건의 시간 비율(×t)을 1에 가깝게 만든다.',
    '최대 VRAM은 nvidia-smi 샘플링 최댓값(십진 MB를 GB로 환산)이며 모델 가중치와 상주 메모리를 포함한다. '
    '토큰 감소를 VRAM 감소로 해석하지 않는다. 미측정 실행은 제외하고 측정 건수를 적는다.',
]


def _num(value):
    return None if value is None or value == '' else float(value)


def _mean(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def load_inputs(analysis_dir, export_dir):
    analysis = json.loads((Path(analysis_dir) / 'analysis.json').read_text(encoding='utf-8'))
    with (Path(export_dir) / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    return analysis, rows


def collect(analysis, rows):
    """Per-condition statistics, in the condition order of the analysis table."""
    stats = {}
    for entry in analysis['table']:
        condition = entry['agent']
        sums = [s['summary'] for s in sorted(
            (s for s in analysis['summaries'] if s['condition'] == condition), key=lambda s: s['repetition'])]
        accuracy = [s['accuracy_overall'] for s in sums]
        runs = [r for r in rows if r['condition'] == condition]
        peaks = [v for v in (_num(r['peak_vram']) for r in runs) if v is not None]
        contexts = [v for v in (_num(r['max_context_length']) for r in runs) if v is not None]
        by_type = lambda t: _mean(s['answerable']['by_type'][t]['accuracy'] for s in sums)
        stats[condition] = dict(
            repetitions=len(sums), expected=entry.get('expected'), missing=entry.get('missing', 0),
            completed=entry.get('completed'),
            callback_mismatches=entry.get('callback_mismatches', 0),
            incomplete_measurements=entry.get('incomplete_measurements', 0),
            accuracy=_mean(accuracy),
            accuracy_min=min((a for a in accuracy if a is not None), default=None),
            accuracy_max=max((a for a in accuracy if a is not None), default=None),
            answerable_accuracy=_mean(s['answerable']['accuracy'] for s in sums),
            single=by_type('single'), multi=by_type('multi'),
            refusal_accuracy=_mean(s['unanswerable']['refusal_accuracy'] for s in sums),
            false_refusal=_mean(s['false_refusal']['rate'] for s in sums),
            failed=_mean(s['failed']['total'] for s in sums),
            runs=len(runs),
            latency=_mean(_num(r['total_latency']) for r in runs),
            llm_calls=_mean(_num(r['llm_calls']) for r in runs),
            tool_calls=_mean(_num(r['tool_calls']) for r in runs),
            input_tokens=_mean(_num(r['input_tokens']) for r in runs),
            output_tokens=_mean(_num(r['output_tokens']) for r in runs),
            max_context=max(contexts, default=None),
            max_vram_gb=max(peaks) / MB_PER_GB if peaks else None,
            vram_runs=len(peaks))
    return stats


def _pct(x):
    return 'n/a' if x is None else f'{100 * x:.1f}%'


def _fix(x, digits=2):
    return 'n/a' if x is None else f'{x:.{digits}f}'


def _int(x):
    return 'n/a' if x is None else f'{x:.0f}'


def _gb(x):
    return '미측정' if x is None else f'{x:.2f} GB'


def _ratio(a, b):
    return None if a is None or b in (None, 0) else a / b


def _times(x):
    return 'n/a' if x is None else f'×{x:.2f}'


def _pp(a, b):
    return 'n/a' if a is None or b is None else f'{100 * (a - b):+.1f}%p'


def _range(s):
    if s['accuracy'] is None:
        return 'n/a'
    return f"{_pct(s['accuracy'])} ({_pct(s['accuracy_min'])}~{_pct(s['accuracy_max'])})"


def result_table(stats):
    conditions = list(stats)
    spec = [
        ('원본 수치 정답률', lambda s: _pct(s['answerable_accuracy'])),
        ('  단일 연산', lambda s: _pct(s['single'])),
        ('  복합 연산', lambda s: _pct(s['multi'])),
        ('정보 부족 정답률', lambda s: _pct(s['refusal_accuracy'])),
        ('오거절률', lambda s: _pct(s['false_refusal'])),
        ('전체 정확도 3회 평균 (최소~최대)', _range),
        ('failed 평균 (건/회차)', lambda s: _fix(s['failed'], 1)),
        ('문항당 추론 시간 (초)', lambda s: _fix(s['latency'])),
        ('문항당 LLM 호출 수', lambda s: _fix(s['llm_calls'])),
        ('문항당 도구 호출 수 (보조)', lambda s: _fix(s['tool_calls'])),
        ('문항당 입력 토큰', lambda s: _int(s['input_tokens'])),
        ('문항당 출력 토큰', lambda s: _int(s['output_tokens'])),
        ('최대 컨텍스트 길이 (토큰)', lambda s: _int(s['max_context'])),
        ('최대 VRAM (nvidia-smi)', lambda s: _gb(s['max_vram_gb'])),
        ('VRAM 측정 실행 수 / 저장 실행 수', lambda s: f"{s['vram_runs']}/{s['runs']}"),
    ]
    lines = ['| 지표 | ' + ' | '.join(conditions) + ' |', '|---|' + '---|' * len(conditions)]
    for label, cell in spec:
        lines.append(f'| {label} | ' + ' | '.join(cell(stats[c]) for c in conditions) + ' |')
    return lines


def sentence(condition, stats):
    s, b = stats[condition], stats[BASE]
    vram = f"최대 VRAM {_gb(s['max_vram_gb'])} ({BASE} {_gb(b['max_vram_gb'])})"
    return (f"- **{condition}**: {BASE} 대비 정답률 {_pp(s['accuracy'], b['accuracy'])}, "
            f"LLM 호출 {_times(_ratio(s['llm_calls'], b['llm_calls']))}, "
            f"추론 시간 {_times(_ratio(s['latency'], b['latency']))}, {vram}")


def ablation_table(stats):
    rows = [('B의 기여 (M − P1+A)', 'M', 'P1+A'), ('A의 기여 (M − P1+B)', 'M', 'P1+B')]
    lines = ['| 비교 | Δ정답률 | LLM 호출 | 추론 시간 | 입력 토큰 | 최대 VRAM 차이 |', '|---|---|---|---|---|---|']
    for label, full, without in rows:
        f, w = stats[full], stats[without]
        vram = 'n/a' if f['max_vram_gb'] is None or w['max_vram_gb'] is None \
            else f"{f['max_vram_gb'] - w['max_vram_gb']:+.2f} GB"
        lines.append(f"| {label} | {_pp(f['accuracy'], w['accuracy'])} | "
                     f"{_times(_ratio(f['llm_calls'], w['llm_calls']))} | "
                     f"{_times(_ratio(f['latency'], w['latency']))} | "
                     f"{_times(_ratio(f['input_tokens'], w['input_tokens']))} | {vram} |")
    return lines


def warnings(analysis, stats):
    out = []
    if analysis.get('allow_partial'):
        out.append('탐색적 채점(allow_partial)이다. 누락 실행은 공식 정책대로 failed로 채점되었다.')
    for condition, s in stats.items():
        if s['missing']:
            out.append(f"{condition}: 기대 {s['expected']}회 중 {s['missing']}회 누락.")
        if s['completed'] is not None and s['completed'] != s['runs']:
            out.append(f"{condition}: metrics.csv {s['runs']}행, 분석의 완료 실행 {s['completed']}건. "
                       'analysis_dir와 export_dir가 같은 실험인지 확인할 것.')
        if s['callback_mismatches']:
            out.append(f"{condition}: 콜백 집계 불일치 {s['callback_mismatches']}건.")
        if s['incomplete_measurements']:
            out.append(f"{condition}: 토큰·호출 측정이 불완전한 실행 {s['incomplete_measurements']}건.")
    return out


def render(analysis, rows):
    stats = collect(analysis, rows)
    out = ['# 결과 보고표', '', '## 1. 조건별 결과', '', *result_table(stats), '']
    out += ['## 2. P1 대비 보고 문장', '']
    if BASE in stats:
        out += [sentence(c, stats) for c in stats if c != BASE]
    else:
        out.append(f'{BASE} 결과가 없어 비교 문장을 만들 수 없다.')
    out += ['', '## 3. 절제 (A·B 제거 시 변화)', '']
    if {'M', 'P1+A', 'P1+B'} <= set(stats):
        out += ablation_table(stats)
    else:
        out.append('M, P1+A, P1+B 결과가 모두 있어야 절제표를 만들 수 있다.')
    found = warnings(analysis, stats)
    out += ['', '## 4. 해석 주의', '', *[f'- {n}' for n in NOTES]]
    if found:
        out += ['', '### 데이터 경고', '', *[f'- {w}' for w in found]]
    return '\n'.join(out) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis_dir', help='runner_analysis output (analysis.json)')
    parser.add_argument('export_dir', help='agent_runner export output (metrics.csv)')
    parser.add_argument('output', nargs='?', help='markdown file to create; refuses to overwrite')
    args = parser.parse_args(argv)
    text = render(*load_inputs(args.analysis_dir, args.export_dir))
    if args.output:
        with Path(args.output).open('x', encoding='utf-8') as stream:
            stream.write(text)
    else:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
