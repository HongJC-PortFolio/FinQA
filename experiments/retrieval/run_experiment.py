"""Run the development-only comparison: python -m experiments.retrieval.run_experiment."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from agents.schemas import QuestionInput
from .evaluation import DataValidationError, score_sources, validate_gold
from .retrieval_methods import ALGORITHMS, HEADERS, Settings, build_index, original_evidence, rank, top_k


ROOT = Path(__file__).resolve().parents[2]
TOP_K = (1, 3, 5, 10, 15)
TOKENIZER_ID = "Qwen/Qwen2.5-7B-Instruct"
WARMUPS, REPEATS = 1, 10
GROUPS = ("all", "single", "multi", "table", "text", "header_eligible")
HEADER_POLICY = "first provided row; >=2 distinct four-digit year cells after nonnumeric label; equal widths; no self-join"


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def serialize_evidence(hits) -> str:
    return dumps([hit.evidence.model_dump() for hit in hits])


class TokenCounter:
    """Optional tokenizer.json only. No model/torch/transformers loading."""

    def __init__(self, mode="cache", revision="main"):
        self.tokenizer = None
        self.info = dict(id=TOKENIZER_ID, mode=mode, requested_revision=revision,
                         resolved_revision=None, tokenizer_sha256=None, versions={}, error=None)
        if mode == "off":
            self.info["error"] = "tokenizer disabled by --tokenizer off"
            return
        try:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
            for package in ("huggingface-hub", "tokenizers"):
                self.info["versions"][package] = importlib.metadata.version(package)
            filename = hf_hub_download(TOKENIZER_ID, filename="tokenizer.json", revision=revision,
                                       local_files_only=(mode == "cache"))
            path = Path(filename)
            self.tokenizer = Tokenizer.from_file(str(path))
            self.info["tokenizer_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.parent.parent.name == "snapshots":
                self.info["resolved_revision"] = path.parent.name
        except Exception as exc:
            self.info["error"] = f"{type(exc).__name__}: {exc}"

    def count(self, text):
        if self.tokenizer is None:
            return None, self.info["error"]
        try:
            return len(self.tokenizer.encode(text, add_special_tokens=False).ids), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"


def stats(values):
    return {"mean": statistics.fmean(values), "std": statistics.pstdev(values)} if values else {"mean": None, "std": None}


def timed_ranking(question, algorithm, header, settings):
    start = time.perf_counter()
    index = build_index(question, header, algorithm=algorithm)
    built = time.perf_counter()
    ranking = rank(index, question.question, algorithm, settings)
    end = time.perf_counter()
    return index, ranking, dict(index_latency=built - start, search_latency=end - built, total_latency=end - start)


def generate_rankings(questions, settings, warmups=WARMUPS, repeats=REPEATS):
    """Only QuestionInput values enter this phase, before labels are loaded."""
    if warmups < 0 or repeats < 1:
        raise ValueError("invalid timing repeat counts")
    results = []
    for question in questions:
        for header in HEADERS:
            for algorithm in ALGORITHMS:
                # One baseline ranking for all K; timing repetitions are separate.
                index = build_index(question, header, algorithm=algorithm)
                ranking = rank(index, question.question, algorithm, settings)
                for _ in range(warmups):
                    timed_ranking(question, algorithm, header, settings)
                samples = []
                for _ in range(repeats):
                    _, measured, durations = timed_ranking(question, algorithm, header, settings)
                    if measured != ranking:
                        raise RuntimeError("ranking changed during repeated measurement")
                    samples.append(durations)
                results.append(dict(qid=question.qid, algorithm=algorithm, header=header,
                                    ranking=ranking, header_info=index.header_info, timing_samples=samples,
                                    timing={key: stats([s[key] for s in samples]) for key in samples[0]},
                                    timing_id=f"{question.qid}/{algorithm}/{header}"))
    return results


def load_jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataValidationError(f"{path.name}:{number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise DataValidationError(f"{path.name}:{number}: expected object")
        rows.append(row)
    if not rows:
        raise DataValidationError(f"{path.name} is empty")
    return rows


def unique_by_qid(rows):
    result = {}
    for row in rows:
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid or qid in result:
            raise DataValidationError(f"missing, invalid or duplicate qid: {qid!r}")
        result[qid] = row
    return result


def hit_payload(hits):
    return [dict(rank=i, score=hit.score, evidence=hit.evidence.model_dump()) for i, hit in enumerate(hits, 1)]


def evaluate_rankings(questions, rankings, labels, token_counter):
    question_by_id = {q.qid: q for q in questions}
    evidence_by_qid = {q.qid: {e.evidence_id: e for e in original_evidence(q)} for q in questions}
    gold_by_id, errors = {}, []
    for question in questions:
        try:
            gold_by_id[question.qid] = validate_gold(question, labels.get(question.qid))
        except DataValidationError as exc:
            errors.append(dict(qid=question.qid, error=str(exc)))
    error_by_id = {item["qid"]: item["error"] for item in errors}
    records, failures = [], []
    for run in rankings:
        question = question_by_id[run["qid"]]
        evidence_by_id = evidence_by_qid[question.qid]
        source_by_id = {eid: evidence.source_type for eid, evidence in evidence_by_id.items()}
        gold = gold_by_id.get(question.qid)
        label = labels.get(question.qid, {})
        for k in TOP_K:
            hits = top_k(run["ranking"], k)
            ids = [hit.evidence.evidence_id for hit in hits]
            serialized = serialize_evidence(hits)
            tokens, token_error = token_counter.count(serialized)
            scores = score_sources(ids, gold, source_by_id) if gold is not None else None
            missing = [eid for eid in gold if eid not in ids] if gold is not None else None
            record = dict(qid=question.qid, question_type=label.get("type"), algorithm=run["algorithm"],
                          header=run["header"], top_k=k, ranking=hit_payload(run["ranking"]),
                          returned_evidence=[hit.evidence.model_dump() for hit in hits],
                          returned_ids=ids, gold_ids=gold, missing_gold_ids=missing,
                          header_info=run["header_info"], metrics=scores,
                          validation_error=error_by_id.get(question.qid),
                          efficiency=dict(returned_characters=len(serialized), returned_tokens=tokens,
                                          token_error=token_error, returned_evidence_count=len(hits),
                                          timing_id=run["timing_id"], timing_scope="full_ranking_shared_across_k",
                                          timing=run["timing"], timing_samples=run["timing_samples"]))
            records.append(record)
            if scores is not None and not scores["all"]["all_evidence_hit"]:
                failures.append(dict(qid=question.qid, question=question.question,
                                     algorithm=run["algorithm"], header=run["header"], top_k=k,
                                     retrieved=hit_payload(hits), missing_gold_ids=missing,
                                     missing_evidence=[evidence_by_id[eid].model_dump() for eid in missing],
                                     header_info=run["header_info"]))
    return records, failures, errors


def header_eligible_qids(records):
    """Shared valid comparison cohort, without generating any new ranking."""
    eligible = {r["qid"] for r in records if r["header"] == "H1" and r["header_info"]["applied"]}
    cohorts = {}
    for algorithm in ALGORITHMS:
        for k in TOP_K:
            valid_sets = [{r["qid"] for r in records if r["algorithm"] == algorithm
                           and r["top_k"] == k and r["header"] == header and r["metrics"] is not None}
                          for header in HEADERS]
            cohorts[algorithm, k] = eligible.intersection(*valid_sets)
    return cohorts


def summarize(records):
    eligible = header_eligible_qids(records)
    summaries = []
    for algorithm in ALGORITHMS:
        for header in HEADERS:
            for k in TOP_K:
                condition = [r for r in records if (r["algorithm"], r["header"], r["top_k"]) == (algorithm, header, k)]
                for group in GROUPS:
                    valid = [r for r in condition if r["metrics"] is not None]
                    metric_key = group if group in ("table", "text") else "all"
                    if group in ("single", "multi"):
                        valid = [r for r in valid if r["question_type"] == group]
                    elif group in ("table", "text"):
                        valid = [r for r in valid if r["metrics"][group] is not None]
                    elif group == "header_eligible":
                        valid = [r for r in valid if r["qid"] in eligible[algorithm, k]]
                    row = dict(algorithm=algorithm, header=header, top_k=k, group=group,
                               valid_question_count=len(valid), condition_question_count=len(condition),
                               condition_validation_error_count=sum(r["metrics"] is None for r in condition),
                               timing_scope="full_ranking_shared_across_k")
                    for metric, name in (("recall", "recall"), ("precision", "precision"),
                                         ("all_evidence_hit", "all_evidence_hit"), ("reciprocal_rank", "mrr")):
                        row[name] = stats([r["metrics"][metric_key][metric] for r in valid])["mean"]
                    for key in ("index_latency", "search_latency", "total_latency"):
                        # Pooled measurements (questions x repetitions), never summed across K.
                        values = [s[key] for r in valid for s in r["efficiency"]["timing_samples"]]
                        row.update({f"{key}_{suffix}": value for suffix, value in stats(values).items()})
                    row["timing_sample_count"] = sum(len(r["efficiency"]["timing_samples"]) for r in valid)
                    for key in ("returned_characters", "returned_evidence_count"):
                        row[f"mean_{key}"] = stats([r["efficiency"][key] for r in valid])["mean"]
                    tokens = [r["efficiency"]["returned_tokens"] for r in valid if r["efficiency"]["returned_tokens"] is not None]
                    row["token_valid_question_count"] = len(tokens)
                    row["mean_returned_tokens"] = stats(tokens)["mean"]
                    summaries.append(row)
    return summaries


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        return dict(commit=commit, dirty=bool(status.strip()), status=status.splitlines())
    except (OSError, subprocess.CalledProcessError) as exc:
        return dict(commit=None, dirty=None, error=str(exc))


def write_results(output, records, failures, errors, config):
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("per_question.jsonl", records), ("failures.jsonl", failures),
                       ("data_validation_errors.jsonl", errors)):
        with (output / name).open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(dumps(row) + "\n")
    summary = summarize(records)
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "retrieval")
    parser.add_argument("--limit", type=int, help="first N development questions, for smoke testing only")
    parser.add_argument("--tokenizer", choices=("cache", "download", "off"), default="cache")
    parser.add_argument("--tokenizer-revision", default="main")
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    settings = Settings(args.k1, args.b, args.alpha, args.beta)
    # Fixed dev paths: no eval split or arbitrary dataset selection option.
    paths = [ROOT / "data_processed" / name for name in ("dev_questions.jsonl", "dev_answers.jsonl")]
    config = dict(started_at=datetime.now(timezone.utc).isoformat(), git=git_info(),
                  python=sys.version, environment=platform.platform(), cpu=platform.processor(),
                  cpu_count=os.cpu_count(), settings=asdict(settings), algorithms=list(ALGORITHMS),
                  headers=list(HEADERS), top_k=list(TOP_K), header_policy=HEADER_POLICY,
                  warmups=WARMUPS, repeats=REPEATS, std_definition="population", time_unit="seconds",
                  timing_scope="full_ranking_shared_across_k; pooled question x repetition samples",
                  serialization="Evidence model_dump list; UTF-8 JSON; ensure_ascii=False; separators=(',', ':'); no special/chat tokens",
                  character_definition="Unicode code points in serialized Evidence list",
                  token_scope="returned Evidence JSON only, not full Agent prompt",
                  limit=args.limit, data_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    try:
        raw_questions = load_jsonl(paths[0])
        unique_by_qid(raw_questions)
        questions = [QuestionInput.model_validate(row) for row in raw_questions]
        config["available_question_count"] = len(questions)
        questions = questions[:args.limit] if args.limit else questions
        config["question_count"] = len(questions)
        rankings = generate_rankings(questions, settings)
        # Labels are loaded only after every retrieval ranking is finalized.
        labels = unique_by_qid(load_jsonl(paths[1]))
        counter = TokenCounter(args.tokenizer, args.tokenizer_revision)
        records, failures, errors = evaluate_rankings(questions, rankings, labels, counter)
        available_ids = {row["qid"] for row in raw_questions}
        errors.extend(dict(qid=qid, error="answer qid absent from development questions") for qid in sorted(labels.keys() - available_ids))
        config.update(tokenizer=counter.info, question_types=dict(Counter(labels.get(q.qid, {}).get("type", "missing") for q in questions)),
                      baseline_ranking_count=len(rankings), timing_ranking_count=len(rankings) * (WARMUPS + REPEATS),
                      evaluation_record_count=len(records), data_validation_error_count=len(errors),
                      header_detected_question_count=len({r["qid"] for r in rankings if r["header_info"]["detected"]}),
                      header_applied_question_count=len({r["qid"] for r in rankings if r["header_info"]["applied"]}))
        write_results(args.output, records, failures, errors, config)
    except (DataValidationError, ValueError) as exc:
        config["fatal_data_error"] = str(exc)
        write_results(args.output, [], [], [{"qid": None, "error": str(exc)}], config)
        print(f"Data validation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Questions={len(questions)} rankings={len(rankings)} records={len(records)} validation_errors={len(errors)} output={args.output}")
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
