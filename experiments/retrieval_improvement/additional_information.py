"""Conservative, query/label-independent header and context selection."""

import re

from agents.schemas import QuestionInput
from experiments.retrieval.retrieval_methods import normalize, tokenize, years


# No financial, comparison, unit, or numeric vocabulary is removed.
GENERAL_WORDS = frozenset("a an the and or of to in on at by for from with as is are was were be been being do does did have has had it its this that these those what which who whom whose when where how please s".split())
TABLE_PHRASES = (
    "following table", "table below", "table above", "summarized below",
    "summarised below", "presented below", "shown below", "set forth below",
)
REFERENCE_WORDS = frozenset(word for phrase in TABLE_PHRASES for word in phrase.split())
PHRASE_PATTERNS = tuple((phrase, re.compile(r"\b" + r"\s+".join(phrase.split()) + r"\b")) for phrase in TABLE_PHRASES)
MONTHS = frozenset("january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec".split())
UNIT_WORDS = frozenset("thousand thousands million millions billion billions dollar dollars usd euro euros percent percentage per share shares".split())
R3_YEAR_MIN, R3_YEAR_MAX = 1900, 2100
YEAR_LABEL_WORDS = frozenset("year years fiscal period periods date dates".split())


def valid_tokens(text: str) -> frozenset[str]:
    """Keep word/numeric tokens; discard only pure symbols and fixed general words."""
    return frozenset(t for t in tokenize(text) if any(ch.isalnum() for ch in t) and t not in GENERAL_WORDS)


def context_content_tokens(text: str) -> frozenset[str]:
    # Reference vocabulary cannot establish a table-context link or inflate its A.
    return valid_tokens(text) - REFERENCE_WORDS


def overlap_ratio(query: frozenset[str], information: frozenset[str]) -> float:
    return len(query & information) / len(query) if query else 0.0


def _numeric_cell(text: str) -> bool:
    return bool(re.fullmatch(r"[\s$€£¥()+−\-]*(?:\d[\d,.\s]*|\.\d+)%?[\s)]*", text))


def _header_cell_kind(cell: str) -> str | None:
    text = normalize(cell)
    words = set(re.findall(r"[a-z]+", text))
    four_digit_numbers = re.findall(r"(?<!\d)[0-9]{4}(?!\d)", cell)
    if any(not R3_YEAR_MIN <= int(value) <= R3_YEAR_MAX for value in four_digit_numbers):
        return None
    if re.fullmatch(r"[0-9]{4}", text):
        # Comma-grouped amounts must not become years through normalization.
        return "year" if re.fullmatch(r"[0-9]{4}", cell.strip()) else None
    if re.fullmatch(r"(?:\d{1,2}[/\-]){2}\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2}", text):
        return "date"
    if words & MONTHS and re.search(r"\d", text):
        return "date"
    if words and (years(text) or re.search(r"\b(?:fy|q)[ -]?\d", text)):
        return "year_and_label"
    if words and not re.search(r"\d", text):
        return "unit" if words & UNIT_WORDS else "label"
    if text in ("%", "$", "€", "£", "¥"):
        return "unit"
    return None


def detect_general_header(question: QuestionInput) -> dict:
    rows = question.table
    result = dict(candidate_id=rows[0].id if rows else None, detected=False, applied=False,
                  reason=None, column_kinds=[], linked_ids=[], excluded_rows=[])
    if not rows:
        result["reason"] = "no_table"
        return result
    cells = rows[0].cells
    if len(cells) < 2:
        result["reason"] = "fewer_than_two_columns"
        return result
    first_kind = _header_cell_kind(cells[0]) if cells[0].strip() else "empty_label"
    kinds = [_header_cell_kind(cell) for cell in cells[1:]]
    result["column_kinds"] = [first_kind, *kinds]
    # A leading numeric/date row label is ambiguous with a normal data row.
    if first_kind not in ("empty_label", "label", "unit") or any(kind is None for kind in kinds):
        result["reason"] = "ambiguous_or_numeric_candidate"
        return result
    if "year" in kinds:
        explicit_label = bool(set(re.findall(r"[a-z]+", cells[0].lower())) & YEAR_LABEL_WORDS)
        year_values = [int(cell.strip()) for cell, kind in zip(cells[1:], kinds) if kind == "year"]
        differences = [b - a for a, b in zip(year_values, year_values[1:])]
        year_sequence = (first_kind in ("empty_label", "unit") and all(kind == "year" for kind in kinds)
                         and len(year_values) >= 2 and
                         (all(0 < d <= 10 for d in differences) or all(-10 <= d < 0 for d in differences)))
        if not explicit_label and not year_sequence:
            result["reason"] = "ambiguous_year_header_structure"
            return result
    matching = [row for row in rows[1:] if len(row.cells) == len(cells)]
    result["excluded_rows"] = [dict(evidence_id=row.id, reason="column_count_mismatch")
                               for row in rows[1:] if len(row.cells) != len(cells)]
    if not any(any(_numeric_cell(cell) for cell in row.cells[1:]) for row in matching):
        result["reason"] = "no_equal_width_numeric_data_row"
        return result
    result.update(detected=True, applied=bool(matching), reason="header_shapes_and_numeric_data_confirmed",
                  linked_ids=[row.id for row in matching])
    return result


def select_context(question: QuestionInput) -> dict:
    """Pre (reverse input order) first, then post (forward); maximum two total."""
    table_tokens = frozenset().union(*(context_content_tokens(cell) for row in question.table for cell in row.cells))
    indexed = list(enumerate(question.text))
    ordered = [(i, s) for i, s in reversed(indexed) if s.part == "pre"]
    ordered += [(i, s) for i, s in indexed if s.part == "post"]
    selected, candidates = [], []
    for position, sentence in ordered:
        matches = [phrase for phrase, pattern in PHRASE_PATTERNS if pattern.search(normalize(sentence.sent))]
        shared = sorted(table_tokens & context_content_tokens(sentence.sent))
        reason = ("no_table" if not question.table else
                  "no_table_content_tokens" if not table_tokens else
                  "no_explicit_table_reference" if not matches else
                  "no_shared_content_tokens" if not shared else
                  "selection_limit_reached" if len(selected) == 2 else
                  "explicit_reference_and_shared_content")
        chosen = reason == "explicit_reference_and_shared_content"
        record = dict(evidence_id=sentence.id, part=sentence.part, input_position=position,
                      matched_phrases=matches, shared_tokens=shared, selected=chosen, reason=reason)
        candidates.append(record)
        if chosen:
            selected.append(sentence.id)
    reason = None if selected else ("no_table" if not question.table else "no_text" if not question.text else "no_eligible_context")
    return dict(selected_ids=selected, applied=bool(selected), reason=reason,
                order_policy="pre_reverse_then_post_forward", maximum_sentences=2,
                proximity_claim="structural_order_only", candidates=candidates)
