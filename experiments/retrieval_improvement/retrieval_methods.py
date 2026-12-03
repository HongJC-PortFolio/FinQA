"""Label-free experiment definitions and component scoring."""

from dataclasses import dataclass
import math

from agents.schemas import QuestionInput
from experiments.retrieval import retrieval_methods as baseline
from .additional_information import (
    context_content_tokens, detect_general_header, overlap_ratio, select_context, valid_tokens,
)


TOP_K = (5, 10, 15)


@dataclass(frozen=True)
class Condition:
    experiment: str
    header: str = "H0"
    use_bigram: bool = True
    use_year: bool = True
    method: str | None = None
    weight: float | None = None
    tau: float | None = None

    def __post_init__(self):
        if self.experiment not in ("R0", "R1", "R2", "R3", "R4") or self.header not in ("H0", "H1"):
            raise ValueError("unknown experiment/header")
        if self.experiment in ("R0", "R1"):
            if any(x is not None for x in (self.method, self.weight, self.tau)):
                raise ValueError("R0/R1 do not use auxiliary fusion")
            if self.experiment == "R0" and (self.header != "H1" or not self.use_bigram or not self.use_year):
                raise ValueError("R0 must reproduce S3-H1")
        else:
            if self.header != "H0" or not self.use_bigram or not self.use_year:
                raise ValueError("R2-R4 require S3-H0")
            if self.method not in ("M1", "M2", "M3") or self.weight not in (0.5, 1.0, 2.0):
                raise ValueError("invalid fusion configuration")
            if (self.method == "M2" and self.tau not in (0.1, 0.3)) or (self.method != "M2" and self.tau is not None):
                raise ValueError("tau applies only to M2")

    @property
    def id(self):
        if self.experiment in ("R0", "R1"):
            return f"{self.experiment}-{self.header}-B{int(self.use_bigram)}Y{int(self.use_year)}"
        suffix = f"-T{self.tau:g}" if self.tau is not None else ""
        return f"{self.experiment}-{self.method}-L{self.weight:g}{suffix}"


def conditions() -> tuple[Condition, ...]:
    result = [Condition("R0", header="H1")]
    result.extend(Condition("R1", header, bigram, year) for header in ("H0", "H1")
                  for bigram, year in ((False, False), (True, False), (False, True), (True, True)))
    for experiment in ("R2", "R3", "R4"):
        for method in ("M1", "M2", "M3"):
            for weight in (0.5, 1.0, 2.0):
                for tau in ((0.1, 0.3) if method == "M2" else (None,)):
                    result.append(Condition(experiment, method=method, weight=weight, tau=tau))
    return tuple(result)


def fuse_score(original: float, auxiliary: float, maximum: float, method: str,
               weight: float, tau: float | None = None) -> tuple[float, float]:
    if not all(math.isfinite(v) for v in (original, auxiliary, maximum, weight)):
        raise ValueError("scores must be finite")
    if min(original, maximum, weight) < 0 or original > maximum or not 0 <= auxiliary <= 1:
        raise ValueError("invalid score range")
    normalized = original / maximum if maximum else 0.0
    if method == "M1":
        final = original + weight * auxiliary
    elif method == "M2":
        if tau is None or not math.isfinite(tau) or not 0 <= tau <= 1:
            raise ValueError("M2 requires finite tau in [0, 1]")
        final = original + weight * auxiliary if normalized >= tau else original
    elif method == "M3":
        final = original + weight * auxiliary * normalized
    else:
        raise ValueError("unknown fusion method")
    return final, normalized


def component_scores(index: baseline.SearchIndex, query: str, condition: Condition) -> list[dict]:
    # Reuse the exact baseline BM25 implementation and its sorted float summation.
    bm25 = {h.evidence.evidence_id: h.score for h in baseline.rank(
        index, query, "S3", baseline.Settings(alpha=0.0, beta=0.0))}
    query_tokens = baseline.tokenize(query)
    pairs = baseline.bigrams(query_tokens) if condition.use_bigram else frozenset()
    years = baseline.years(query) if condition.use_year else frozenset()
    rows = []
    for document in index.documents:
        base = bm25.get(document.evidence.evidence_id, 0.0)
        bigram = 0.5 * len(pairs & document.bigrams)
        year = 0.5 * len(years & document.years)
        # Preserve the baseline's sequence of floating-point additions.
        original = base
        original += bigram
        original += year
        rows.append(dict(evidence_id=document.evidence.evidence_id, bm25_score=base,
                         bigram_score=bigram, year_boost_score=year, original_score=original))
    return rows


@dataclass(frozen=True)
class ImprovementIndex:
    base: baseline.SearchIndex
    condition: Condition
    header_info: dict
    context_info: dict
    auxiliary: dict[str, frozenset[str]]


def build_index(question: QuestionInput, condition: Condition) -> ImprovementIndex:
    index = baseline.build_index(question, condition.header, algorithm="S3")
    header_info = dict(index.header_info)
    header_info["reason"] = "baseline_year_header_detected" if header_info["detected"] else "baseline_year_header_not_detected"
    context_info = dict(selected_ids=[], applied=False, reason="not_requested", candidates=[])
    auxiliary = {}
    if condition.experiment == "R2":
        # Reuse the exact H1 eligibility rule without constructing an H1 index or changing BM25.
        cells = question.table[0].cells if question.table else []
        linked = [row.id for row in question.table[1:]
                  if index.header_info["detected"] and len(row.cells) == len(cells)]
        auxiliary = {eid: baseline.years(" | ".join(cells[1:])) for eid in linked}
        header_info.update(applied=bool(linked), linked_ids=linked, auxiliary_only=True)
    elif condition.experiment == "R3":
        header_info = detect_general_header(question)
        cells = question.table[0].cells if question.table else []
        auxiliary = {eid: valid_tokens(" | ".join(cells)) for eid in header_info["linked_ids"]}
        header_info["auxiliary_only"] = True
    elif condition.experiment == "R4":
        context_info = select_context(question)
        selected = set(context_info["selected_ids"])
        tokens = frozenset().union(*(context_content_tokens(s.sent) for s in question.text if s.id in selected))
        auxiliary = {row.id: tokens for row in question.table}
    return ImprovementIndex(index, condition, header_info, context_info, auxiliary)


def search(index: ImprovementIndex, query: str) -> tuple[list[baseline.SearchHit], list[dict]]:
    condition = index.condition
    rows = component_scores(index.base, query, condition)
    maximum = max((row["original_score"] for row in rows), default=0.0)
    query_tokens = (baseline.years(query) if condition.experiment == "R2" else
                    context_content_tokens(query) if condition.experiment == "R4" else valid_tokens(query))
    hits = []
    for document, row in zip(index.base.documents, rows):
        auxiliary = overlap_ratio(query_tokens, index.auxiliary.get(row["evidence_id"], frozenset()))
        normalized = row["original_score"] / maximum if maximum else 0.0
        if condition.method:
            final, normalized = fuse_score(row["original_score"], auxiliary, maximum,
                                           condition.method, condition.weight, condition.tau)
        else:
            final = row["original_score"]
        row.update(header_auxiliary_score=auxiliary if condition.experiment in ("R2", "R3") else 0.0,
                   context_auxiliary_score=auxiliary if condition.experiment == "R4" else 0.0,
                   normalized_original_score=normalized, final_score=final)
        if final > 0:
            hits.append(baseline.SearchHit(document.evidence, final))
    return sorted(hits, key=lambda hit: -hit.score), rows
