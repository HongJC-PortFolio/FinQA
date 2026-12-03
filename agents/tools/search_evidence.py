"""Fixed R5-Y4-C4, K=10 retrieval; no diagnostics exposed to the model."""

from agents.schemas import Evidence, QuestionInput
from experiments.retrieval_fusion.retrieval_methods import Condition, build_index, search


def search_evidence(question: QuestionInput, query: str | None = None) -> list[Evidence]:
    question = QuestionInput.model_validate(question.model_dump())
    if query is not None and not isinstance(query, str):
        raise TypeError('query must be a string')
    hits, _ = search(build_index(question, Condition(4.0, 4.0)), question.question if query is None else query)
    return [hit.evidence.model_copy(deep=True) for hit in hits[:10]]
