"""Independent improvement runner; rankings finish before labels are read."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from agents.schemas import QuestionInput
from experiments.retrieval.evaluation import DataValidationError, score_sources, validate_gold
from experiments.retrieval.retrieval_methods import original_evidence, top_k
from experiments.retrieval.run_experiment import (
    ROOT, REPEATS, WARMUPS, TokenCounter, dumps, git_info, hit_payload,
    load_jsonl, serialize_evidence, stats, unique_by_qid,
)
from .additional_information import GENERAL_WORDS, REFERENCE_WORDS, TABLE_PHRASES
from .retrieval_methods import TOP_K, build_index, conditions, search


def timed_search(question, condition):
    start = time.perf_counter()
    index = build_index(question, condition)
    built = time.perf_counter()
    hits, details = search(index, question.question)
    end = time.perf_counter()
    return index, hits, details, dict(index_latency=built-start, search_latency=end-built, total_latency=end-start)


def generate_rankings(questions, grid, warmups=WARMUPS, repeats=REPEATS):
    if warmups < 0 or repeats < 1:
        raise ValueError("invalid measurement counts")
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
                    raise RuntimeError("nondeterministic search")
                samples.append(durations)
            runs.append(dict(qid=question.qid, condition=condition, ranking=hits, score_details=details,
                             header_info=index.header_info, context_info=index.context_info,
                             timing_samples=samples,
                             timing={key: stats([s[key] for s in samples]) for key in samples[0]}))
    return runs


def evaluate(questions, runs, labels, counter):
    qmap = {q.qid: q for q in questions}
    evidence = {q.qid: {e.evidence_id: e for e in original_evidence(q)} for q in questions}
    golds, errors = {}, []
    for question in questions:
        try:
            golds[question.qid] = validate_gold(question, labels.get(question.qid))
        except DataValidationError as exc:
            errors.append(dict(qid=question.qid, error=str(exc)))
    error_map = {e["qid"]: e["error"] for e in errors}
    records, failures = [], []
    for run in runs:
        qid, condition = run["qid"], run["condition"]
        gold = golds.get(qid)
        sources = {eid: e.source_type for eid, e in evidence[qid].items()}
        for k in TOP_K:
            selected = top_k(run["ranking"], k)
            ids = [h.evidence.evidence_id for h in selected]
            serialized = serialize_evidence(selected)
            tokens, error = counter.count(serialized)
            metrics = score_sources(ids, gold, sources) if gold is not None else None
            missing = [eid for eid in gold if eid not in ids] if gold is not None else None
            record = dict(qid=qid, question_type=labels.get(qid, {}).get("type"),
                          experiment_id=condition.experiment, condition_id=condition.id,
                          algorithm="S3" if condition.experiment != "R1" else "BM25_components",
                          header=condition.header, condition=asdict(condition), top_k=k,
                          ranking=hit_payload(run["ranking"]), score_details=run["score_details"],
                          returned_ids=ids, returned_evidence=[h.evidence.model_dump() for h in selected],
                          gold_ids=gold, missing_gold_ids=missing, metrics=metrics,
                          validation_error=error_map.get(qid), header_info=run["header_info"], context_info=run["context_info"],
                          efficiency=dict(returned_characters=len(serialized), returned_tokens=tokens,
                                          token_error=error, returned_evidence_count=len(selected),
                                          timing_id=f"{qid}/{condition.id}", timing_scope="full_ranking_shared_across_k",
                                          timing=run["timing"], timing_samples=run["timing_samples"]))
            records.append(record)
            if metrics is not None and not metrics["all"]["all_evidence_hit"]:
                failures.append(dict(qid=qid, question=qmap[qid].question, experiment_id=condition.experiment,
                                     condition_id=condition.id, condition=asdict(condition), top_k=k,
                                     retrieved=hit_payload(selected), missing_gold_ids=missing,
                                     missing_evidence=[evidence[qid][eid].model_dump() for eid in missing],
                                     header_info=run["header_info"], context_info=run["context_info"]))
    return records, failures, errors


def summarize(records, grid):
    # Fixed baseline-eligible cohort, shared across conditions; no extra search.
    eligible = {r["qid"] for r in records if r["experiment_id"] == "R0" and r["header_info"]["applied"]}
    result = []
    for condition in grid:
        for k in TOP_K:
            selected = [r for r in records if r["condition_id"] == condition.id and r["top_k"] == k]
            for group in ("all", "single", "multi", "table", "text", "header_eligible"):
                valid = [r for r in selected if r["metrics"] is not None]
                metric_key = group if group in ("table", "text") else "all"
                if group in ("table", "text"):
                    valid = [r for r in valid if r["metrics"][group] is not None]
                elif group in ("single", "multi"):
                    valid = [r for r in valid if r["question_type"] == group]
                elif group == "header_eligible":
                    valid = [r for r in valid if r["qid"] in eligible]
                row = dict(experiment_id=condition.experiment, condition_id=condition.id,
                           header=condition.header, method=condition.method, weight=condition.weight,
                           tau=condition.tau, top_k=k, group=group, valid_question_count=len(valid),
                           condition_question_count=len(selected),
                           condition_validation_error_count=sum(r["metrics"] is None for r in selected),
                           timing_scope="full_ranking_shared_across_k")
                for field, name in (("recall", "recall"), ("precision", "precision"),
                                    ("all_evidence_hit", "all_evidence_hit"), ("reciprocal_rank", "mrr")):
                    row[name] = stats([r["metrics"][metric_key][field] for r in valid])["mean"]
                for field in ("index_latency", "search_latency", "total_latency"):
                    measured = stats([s[field] for r in valid for s in r["efficiency"]["timing_samples"]])
                    row.update({f"{field}_{key}": value for key, value in measured.items()})
                row["timing_sample_count"] = sum(len(r["efficiency"]["timing_samples"]) for r in valid)
                for field in ("returned_characters", "returned_evidence_count", "returned_tokens"):
                    values = [r["efficiency"][field] for r in valid if r["efficiency"][field] is not None]
                    row[f"mean_{field}"] = stats(values)["mean"]
                    if field == "returned_tokens":
                        row["token_valid_question_count"] = len(values)
                result.append(row)
    return result


def compare_baseline(records, path):
    """Called after ranking/evaluation. Compare selected R0 questions, never timing."""
    expected = {(r["qid"], r["top_k"]): r for r in load_jsonl(path)
                if r["algorithm"] == "S3" and r["header"] == "H1" and r["top_k"] in TOP_K}
    checked, mismatches, exact_mismatches, score_differences = 0, [], [], []
    tolerance = 1e-12  # Only cross-platform saved float scores; never IDs/ranks/metrics.
    max_difference = 0.0
    for row in records:
        if row["experiment_id"] != "R0":
            continue
        checked += 1
        old = expected.get((row["qid"], row["top_k"]))
        if old is None:
            mismatches.append(dict(qid=row["qid"], top_k=row["top_k"], field="missing_baseline_record"))
            exact_mismatches.append(mismatches[-1])
            continue
        for field in ("returned_ids", "returned_evidence", "gold_ids", "missing_gold_ids", "metrics"):
            if row[field] != old[field]:
                mismatches.append(dict(qid=row["qid"], top_k=row["top_k"], field=field))
                exact_mismatches.append(mismatches[-1])
        if row["ranking"] != old["ranking"]:
            exact_mismatches.append(dict(qid=row["qid"], top_k=row["top_k"], field="ranking"))
        without_scores = lambda hits: [{k: v for k, v in h.items() if k != "score"} for h in hits]
        if without_scores(row["ranking"]) != without_scores(old["ranking"]):
            mismatches.append(dict(qid=row["qid"], top_k=row["top_k"], field="ranking_structure"))
        if any(row["header_info"].get(key) != value for key, value in old["header_info"].items()):
            mismatches.append(dict(qid=row["qid"], top_k=row["top_k"], field="header_info"))
            exact_mismatches.append(mismatches[-1])
        for new_hit, old_hit in zip(row["ranking"], old["ranking"]):
            difference = abs(new_hit["score"] - old_hit["score"])
            max_difference = max(max_difference, difference)
            if difference:
                score_differences.append(dict(qid=row["qid"], top_k=row["top_k"],
                    evidence_id=new_hit["evidence"]["evidence_id"], difference=difference))
            if difference > tolerance:
                mismatches.append(dict(qid=row["qid"], top_k=row["top_k"], field="score_outside_tolerance"))
    return dict(checked_records=checked, exact_match=checked > 0 and not exact_mismatches,
                compatible_match=checked > 0 and not mismatches,
                exact_mismatch_count=len(exact_mismatches), exact_mismatches=exact_mismatches,
                mismatch_count=len(mismatches), mismatches=mismatches,
                score_differences=score_differences, max_score_difference=max_difference,
                score_absolute_tolerance=tolerance, score_relative_tolerance=0, timing_compared=False)


def write_results(output, records, failures, errors, config, grid, comparison):
    for name, rows in (("per_question.jsonl", records), ("failures.jsonl", failures), ("data_validation_errors.jsonl", errors)):
        with (output / name).open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(dumps(row) + "\n")
    summary = summarize(records, grid)
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for name, value in (("experiment_config.json", config), ("baseline_reproduction.json", comparison)):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--limit", type=int, help="small development smoke subset")
    mode.add_argument("--full-run", action="store_true", help="explicitly run all development questions")
    parser.add_argument("--output", type=Path, default=ROOT / "results/retrieval/v2_improvement")
    parser.add_argument("--tokenizer", choices=("cache", "off"), default="cache")
    parser.add_argument("--tokenizer-revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists():
        parser.error("output directory already exists; choose a new path")
    grid = conditions()
    questions_path = ROOT / "data_processed/dev_questions.jsonl"
    answers_path = ROOT / "data_processed/dev_answers.jsonl"
    config = dict(started_at=datetime.now(timezone.utc).isoformat(), git=git_info(), python=sys.version,
                  environment=platform.platform(), cpu=platform.processor(),
                  conditions=[dict(condition_id=c.id, **asdict(c)) for c in grid], condition_count=len(grid),
                  top_k=list(TOP_K), warmups=WARMUPS, repeats=REPEATS, limit=args.limit,
                  parameters=dict(k1=1.5, b=.75, alpha=.5, beta=.5),
                  general_word_exclusions=sorted(GENERAL_WORDS), reference_word_exclusions=sorted(REFERENCE_WORDS),
                  context_phrases=list(TABLE_PHRASES), context_order="pre_reverse_then_post_forward; max 2 total",
                  score_denominators="R2 unique query years; R3 unique valid query tokens; R4 valid query tokens minus reference words",
                  time_unit="seconds", std_definition="population", timing_scope="full_ranking_shared_across_k",
                  timing_includes="index features and search score diagnostics; excludes evaluation, serialization and token counting",
                  serialization="Evidence model_dump list; ensure_ascii=False; separators=(',', ':'); no special/chat tokens",
                  token_scope="returned Evidence JSON only; not Agent prompt", known_data_limitation="D011 possible gold date mismatch; unchanged")
    raw_questions = load_jsonl(questions_path)
    unique_by_qid(raw_questions)
    questions = [QuestionInput.model_validate(row) for row in raw_questions]
    config.update(available_question_count=len(questions), expected_full_evaluation_records=len(questions)*len(grid)*len(TOP_K))
    questions = questions[:args.limit] if args.limit else questions
    runs = generate_rankings(questions, grid)
    # No answer file or baseline result is read until every search ranking is final.
    config["data_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (questions_path, answers_path)}
    config.update(question_count=len(questions), baseline_ranking_count=len(runs),
                  timing_ranking_count=len(runs)*(WARMUPS+REPEATS), expected_evaluation_records=len(runs)*len(TOP_K))
    counter = TokenCounter(args.tokenizer, args.tokenizer_revision)
    try:
        labels = unique_by_qid(load_jsonl(answers_path))
        records, failures, errors = evaluate(questions, runs, labels, counter)
        available = {q["qid"] for q in raw_questions}
        errors.extend(dict(qid=qid, error="answer qid absent from development questions") for qid in sorted(labels.keys()-available))
    except DataValidationError as exc:
        records, failures, errors = [], [], [dict(qid=None, error=str(exc))]
    baseline_dir = ROOT / "results/retrieval/v1_baseline"
    try:
        comparison = compare_baseline(records, baseline_dir / "per_question.jsonl")
        old_config = json.loads((baseline_dir / "experiment_config.json").read_text(encoding="utf-8"))
        comparison["data_hashes_match"] = config["data_sha256"] == old_config["data_sha256"]
        comparison["settings_match"] = config["parameters"] == old_config["settings"]
        comparison["exact_match"] &= comparison["data_hashes_match"] and comparison["settings_match"]
        comparison["compatible_match"] &= comparison["data_hashes_match"] and comparison["settings_match"]
    except (OSError, ValueError, KeyError) as exc:
        comparison = dict(exact_match=False, compatible_match=False, error=str(exc))
    config.update(evaluation_record_count=len(records), data_validation_error_count=len(errors), tokenizer=counter.info)
    args.output.mkdir(parents=True, exist_ok=False)
    write_results(args.output, records, failures, errors, config, grid, comparison)
    print(f"questions={len(questions)} conditions={len(grid)} rankings={len(runs)} records={len(records)} errors={len(errors)} R0_exact={comparison['exact_match']} R0_compatible={comparison['compatible_match']}")
    return 2 if errors or not comparison["compatible_match"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
