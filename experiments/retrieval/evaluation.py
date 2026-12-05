"""Offline label validation and scoring; never imported by retrieval_methods."""

from agents.schemas import QuestionInput


class DataValidationError(ValueError):
    pass


def validate_gold(question: QuestionInput, label: dict | None) -> list[str]:
    if label is None:
        raise DataValidationError("missing answer row")
    if label.get("qid") != question.qid:
        raise DataValidationError("qid mismatch")
    gold = label.get("gold_inds")
    if not isinstance(gold, list) or not gold or not all(isinstance(x, str) for x in gold):
        raise DataValidationError("gold_inds must be a nonempty list of evidence ID strings")
    if len(gold) != len(set(gold)):
        raise DataValidationError("duplicate gold evidence IDs")
    available = {item.id for item in [*question.table, *question.text]}
    missing = sorted(set(gold) - available)
    if missing:
        raise DataValidationError(f"gold evidence IDs absent from question: {missing}")
    if label.get("type") not in ("single", "multi"):
        raise DataValidationError("development type must be single or multi")
    return list(gold)


def score_ids(returned_ids: list[str], gold_ids: list[str]) -> dict:
    if not gold_ids:
        raise DataValidationError("cannot score empty gold")
    if len(returned_ids) != len(set(returned_ids)):
        raise DataValidationError("duplicate returned evidence IDs")
    gold = set(gold_ids)
    hits = len(set(returned_ids) & gold)
    first = next((position for position, eid in enumerate(returned_ids, 1) if eid in gold), None)
    return dict(recall=hits / len(gold), precision=hits / len(returned_ids) if returned_ids else 0.0,
                all_evidence_hit=int(hits == len(gold)), reciprocal_rank=1 / first if first else 0.0)


def score_sources(returned_ids: list[str], gold_ids: list[str], source_by_id: dict[str, str]) -> dict:
    result = {"all": score_ids(returned_ids, gold_ids)}
    for source in ("table", "text"):
        gold = [eid for eid in gold_ids if source_by_id[eid] == source]
        returned = [eid for eid in returned_ids if source_by_id[eid] == source]
        result[source] = score_ids(returned, gold) if gold else None
    return result
