"""R5 = S3-H0 + alpha * R2 auxiliary + beta * R4 auxiliary."""

from dataclasses import dataclass
import math

from agents.schemas import QuestionInput
from experiments.retrieval import retrieval_methods as baseline
from experiments.retrieval_improvement import retrieval_methods as improvement
from experiments.retrieval_improvement.additional_information import context_content_tokens, overlap_ratio


WEIGHTS = (0, 0.5, 1.0, 2.0, 3.0, 4.0)
TOP_K = improvement.TOP_K


@dataclass(frozen=True)
class Condition:
    alpha: float
    beta: float

    def __post_init__(self):
        for value in (self.alpha, self.beta):
            if type(value) not in (int, float) or not math.isfinite(value) or value not in WEIGHTS:
                raise ValueError("weights must be finite numeric values from the R5 grid")

    @property
    def id(self):
        return f"R5-Y{self.alpha:g}-C{self.beta:g}"

    # Adapter properties for the unchanged v2 evaluator/summary interface.
    experiment = "R5"
    header = "H0"
    method = "M1"
    weight = None  # Independent weights are alpha and beta, not one lambda.
    tau = None


def conditions() -> tuple[Condition, ...]:
    return tuple(Condition(alpha, beta) for alpha in WEIGHTS for beta in WEIGHTS)


def combined_score(original: float, year: float, context: float, condition: Condition) -> float:
    for value in (original, year, context):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("scores must be finite numbers")
    if original < 0 or not 0 <= year <= 1 or not 0 <= context <= 1:
        raise ValueError("invalid score range")
    score = original + condition.alpha * year + condition.beta * context
    if not math.isfinite(score):
        raise ValueError("nonfinite final score")
    return score


@dataclass(frozen=True)
class FusionIndex:
    condition: Condition
    year_index: improvement.ImprovementIndex
    context_index: improvement.ImprovementIndex

    @property
    def header_info(self):
        return self.year_index.header_info

    @property
    def context_info(self):
        return self.context_index.context_info


def build_index(question: QuestionInput, condition: Condition) -> FusionIndex:
    # Reuse both exact policies. Both builds (including duplicate base features)
    # are timed; no cached work is moved outside the index measurement.
    year = improvement.build_index(question, improvement.Condition("R2", method="M1", weight=1))
    context = improvement.build_index(question, improvement.Condition("R4", method="M1", weight=1))
    return FusionIndex(condition, year, context)


def search(index: FusionIndex, query: str) -> tuple[list[baseline.SearchHit], list[dict]]:
    base = index.year_index.base
    rows = improvement.component_scores(base, query, improvement.Condition("R1", "H0"))
    query_years = baseline.years(query)
    query_content = context_content_tokens(query)
    maximum = max((r["original_score"] for r in rows), default=0.0)
    hits = []
    for document, row in zip(base.documents, rows):
        eid = row["evidence_id"]
        year = overlap_ratio(query_years, index.year_index.auxiliary.get(eid, frozenset()))
        context = overlap_ratio(query_content, index.context_index.auxiliary.get(eid, frozenset()))
        final = combined_score(row["original_score"], year, context, index.condition)
        row.update(header_auxiliary_score=year, context_auxiliary_score=context,
                   weighted_year_score=index.condition.alpha * year,
                   weighted_context_score=index.condition.beta * context,
                   normalized_original_score=row["original_score"] / maximum if maximum else 0.0,
                   final_score=final)
        if final > 0:
            hits.append(baseline.SearchHit(document.evidence, final))
    return sorted(hits, key=lambda h: -h.score), rows


def reference_condition(condition: Condition) -> str | None:
    if condition.alpha == condition.beta == 0:
        return "R1-H0-B1Y1"
    if condition.beta == 0 and condition.alpha in (0.5, 1, 2):
        return f"R2-M1-L{condition.alpha:g}"
    if condition.alpha == 0 and condition.beta in (0.5, 1, 2):
        return f"R4-M1-L{condition.beta:g}"
    return None
