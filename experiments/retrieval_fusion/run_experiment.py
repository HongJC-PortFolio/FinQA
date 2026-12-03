"""Development-only R5 runner. No labels are read before all rankings finish."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from agents.schemas import QuestionInput
from experiments.retrieval.evaluation import DataValidationError
from experiments.retrieval.run_experiment import (
    ROOT, WARMUPS, REPEATS, TokenCounter, dumps, git_info, load_jsonl, stats, unique_by_qid,
)
from experiments.retrieval_improvement import run_experiment as previous
from .retrieval_methods import TOP_K, WEIGHTS, build_index, conditions, search
from .regression import compare_saved


TOKENIZER_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
TOKENIZER_SHA256 = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
evaluate = previous.evaluate


def timed_search(question, condition):
    start = time.perf_counter()
    index = build_index(question, condition)
    built = time.perf_counter()
    hits, details = search(index, question.question)
    end = time.perf_counter()
    return index, hits, details, dict(index_latency=built-start, search_latency=end-built, total_latency=end-start)


def generate_rankings(questions, grid, warmups=WARMUPS, repeats=REPEATS):
    if warmups < 0 or repeats < 1:
        raise ValueError('invalid measurement counts')
    runs = []
    for question in questions:
        for condition in grid:
            index = build_index(question, condition)
            hits, details = search(index, question.question)
            for _ in range(warmups):
                timed_search(question, condition)
            samples = []
            for _ in range(repeats):
                _, measured, measured_details, durations = timed_search(question, condition)
                if measured != hits or measured_details != details:
                    raise RuntimeError('nondeterministic search')
                samples.append(durations)
            runs.append(dict(qid=question.qid, condition=condition, ranking=hits, score_details=details,
                             header_info=index.header_info, context_info=index.context_info,
                             timing_samples=samples,
                             timing={key: stats([s[key] for s in samples]) for key in samples[0]}))
    return runs


def summarize(records, grid):
    # R2 applied means exactly the original R0-H1 equal-width header cohort.
    # These markers are only an adapter for the unchanged v2 aggregator; they
    # are never evaluated, serialized, or included in any condition's metrics.
    eligible = {r['qid'] for r in records if r['header_info']['applied']}
    markers = [dict(qid=qid, experiment_id='R0', condition_id=None,
                    header_info=dict(applied=True)) for qid in sorted(eligible)]
    rows = previous.summarize([*records, *markers], grid)
    weights = {c.id: asdict(c) for c in grid}
    return [dict(row, **weights[row['condition_id']]) for row in rows]


def write_results(output, records, failures, errors, config, grid, comparison):
    for name, rows in (('per_question.jsonl', records), ('failures.jsonl', failures),
                       ('data_validation_errors.jsonl', errors)):
        with (output / name).open('x', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                stream.write(dumps(row) + '\n')
    summary = summarize(records, grid)
    with (output / 'summary.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for name, value in (('experiment_config.json', config), ('baseline_reproduction.json', comparison)):
        with (output / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def token_counter(mode):
    counter = TokenCounter(mode, TOKENIZER_REVISION)
    verified = (counter.info['resolved_revision'] == TOKENIZER_REVISION
                and counter.info['tokenizer_sha256'] == TOKENIZER_SHA256)
    counter.info.update(expected_revision=TOKENIZER_REVISION, expected_sha256=TOKENIZER_SHA256,
                        verification='verified' if verified else 'unavailable')
    if counter.tokenizer is not None and not verified:
        counter.tokenizer = None
        counter.info.update(verification='mismatch', error='tokenizer revision or SHA256 mismatch; token counts disabled')
    return counter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--limit', type=int)
    mode.add_argument('--full-run', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/retrieval/v3_fusion')
    parser.add_argument('--reference-dir', type=Path, help='complete formal R0-R4 output; never substitute smoke')
    parser.add_argument('--tokenizer', choices=('cache', 'off'), default='cache')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.output.exists():
        parser.error('output directory already exists; choose a new path')
    grid = conditions()
    questions_path = ROOT / 'data_processed/dev_questions.jsonl'
    answers_path = ROOT / 'data_processed/dev_answers.jsonl'
    raw = load_jsonl(questions_path)
    unique_by_qid(raw)
    questions = [QuestionInput.model_validate(row) for row in raw]
    config = dict(started_at=datetime.now(timezone.utc).isoformat(), git=git_info(), python=sys.version,
        environment=platform.platform(), cpu=platform.processor(),
        conditions=[dict(condition_id=c.id, **asdict(c)) for c in grid], condition_count=len(grid),
        weights=list(WEIGHTS), top_k=list(TOP_K), warmups=WARMUPS, repeats=REPEATS, limit=args.limit,
        available_question_count=len(questions), expected_full_ranking_count=len(questions)*len(grid),
        expected_full_evaluation_records=len(questions)*len(grid)*len(TOP_K),
        parameters=dict(k1=1.5, b=.75, alpha=.5, beta=.5),
        fusion_formula='S3-H0 + alpha * R2_auxiliary + beta * R4_auxiliary',
        time_unit='seconds', std_definition='population', timing_scope='full_ranking_shared_across_k',
        timing_includes='both R2 and R4 index builds including duplicate S3 features; scoring and diagnostics',
        timing_excludes='evaluation, serialization, tokenizer, saved result regression',
        caching='none across conditions or repetitions; one ranking shared across Top-K only',
        header_eligible='original R0-H1 applied cohort, obtained from identical R2 equal-width linking',
        serialization="Evidence model_dump list; ensure_ascii=False; separators=(',', ':'); no special/chat tokens",
        token_scope='returned Evidence JSON only; not Agent prompt',
        label_access='answer hashing and JSONL parsing both occur after all rankings finish')
    questions = questions[:args.limit] if args.limit else questions
    runs = generate_rankings(questions, grid)
    # Evaluation boundary: only now may labels and saved evaluation results be read.
    config['data_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (questions_path, answers_path)}
    counter = token_counter(args.tokenizer)
    try:
        labels = unique_by_qid(load_jsonl(answers_path))
        records, failures, errors = evaluate(questions, runs, labels, counter)
        errors.extend(dict(qid=qid, error='answer qid absent from development questions')
                      for qid in sorted(labels.keys()-{q['qid'] for q in raw}))
    except DataValidationError as exc:
        records, failures, errors = [], [], [dict(qid=None, error=str(exc))]
    config.update(question_count=len(questions), baseline_ranking_count=len(runs),
                  timing_ranking_count=len(runs)*(WARMUPS+REPEATS),
                  evaluation_record_count=len(records), summary_record_count=len(grid)*len(TOP_K)*6,
                  data_validation_error_count=len(errors), tokenizer=counter.info)
    comparison = compare_saved(records, args.reference_dir, config)
    args.output.mkdir(parents=True, exist_ok=False)
    write_results(args.output, records, failures, errors, config, grid, comparison)
    print(f'questions={len(questions)} conditions={len(grid)} rankings={len(runs)} records={len(records)} '
          f'errors={len(errors)} saved_regression={comparison["status"]}')
    return 2 if errors or comparison['status'] in ('mismatch', 'invalid_reference') else 0


if __name__ == '__main__':
    raise SystemExit(main())
