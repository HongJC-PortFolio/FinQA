"""Question-local retrieval. This module has no access to labels or files."""

from collections import Counter
from dataclasses import dataclass
import math
import re

from agents.schemas import Evidence, QuestionInput


ALGORITHMS = ("S1", "S2", "S3")
HEADERS = ("H0", "H1")
# Remove commas only in complete, correctly grouped numeric runs.
THOUSANDS = re.compile(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w.,]\d)")
TOKEN = re.compile(r"[+\-−]?(?:\d+(?:\.\d+)?|\.\d+)%?|[^\W\d_]+|[^\w\s]", re.UNICODE)
YEAR = re.compile(r"[0-9]{4}\Z")


def normalize(text: str) -> str:
    text = THOUSANDS.sub(lambda match: match.group().replace(",", ""), text.lower())
    return " ".join(text.split())


def tokenize(text: str) -> tuple[str, ...]:
    return _tokenize_normalized(normalize(text))


def _tokenize_normalized(text: str) -> tuple[str, ...]:
    return tuple(TOKEN.findall(text))


def original_evidence(question: QuestionInput) -> list[Evidence]:
    """Fresh Evidence objects in table-then-text order; no search features."""
    return [Evidence(evidence_id=row.id, source_type="table", raw_content=list(row.cells))
            for row in question.table] + [
        Evidence(evidence_id=sentence.id, source_type="text", raw_content=sentence.sent)
        for sentence in question.text
    ]


def years(text: str) -> frozenset[str]:
    # Token boundaries also exclude decimals, signed numbers and percentages.
    # Exclude digit runs embedded in identifiers, not just numeric token edges.
    # Inspect original comma placement so 2,023 does not become a year bonus.
    return frozenset(re.findall(r"(?<![\w.,+\-−$€£¥])([0-9]{4})(?![\w%]|[.,]\d)", text.lower()))


def bigrams(tokens: tuple[str, ...]) -> frozenset[tuple[str, str]]:
    return frozenset(zip(tokens, tokens[1:]))


@dataclass(frozen=True)
class Settings:
    k1: float = 1.5
    b: float = 0.75
    alpha: float = 0.5
    beta: float = 0.5

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.k1, self.b, self.alpha, self.beta)):
            raise ValueError("settings must be finite")
        if self.k1 <= 0 or not 0 <= self.b <= 1 or min(self.alpha, self.beta) < 0:
            raise ValueError("invalid BM25/bonus settings")


@dataclass(frozen=True)
class SearchDocument:
    evidence: Evidence
    search_text: str
    tokens: tuple[str, ...]
    unique_tokens: frozenset[str] | None
    frequencies: Counter | None
    bigrams: frozenset | None
    years: frozenset[str] | None


@dataclass(frozen=True)
class SearchIndex:
    documents: tuple[SearchDocument, ...]
    document_frequency: Counter | None
    average_length: float | None
    header_info: dict
    algorithm: str


@dataclass(frozen=True)
class SearchHit:
    evidence: Evidence
    score: float


def build_index(question: QuestionInput, header_condition: str = "H0", *, algorithm: str = "S1") -> SearchIndex:
    if header_condition not in HEADERS:
        raise ValueError("unknown header condition")
    if algorithm not in ALGORITHMS:
        raise ValueError("unknown algorithm")
    if algorithm == "S1":
        features = lambda tokens, raw: (frozenset(tokens), None, None, None)
    elif algorithm == "S2":
        features = lambda tokens, raw: (None, Counter(tokens), None, None)
    else:
        features = lambda tokens, raw: (None, Counter(tokens), bigrams(tokens), years(raw))
    candidate = question.table[0] if question.table else None
    cells = candidate.cells if candidate else []
    # Conservative single header: a nonnumeric label and >=2 distinct pure years.
    detected = (len(cells) >= 3 and not re.search(r"\d", cells[0])
                and all(YEAR.fullmatch(cell.strip()) for cell in cells[1:])
                and len(set(cell.strip() for cell in cells[1:])) >= 2)
    documents = []
    joined_ids = []

    def add(evidence, search_text):
        normalized = normalize(search_text)
        tokens = _tokenize_normalized(normalized)
        documents.append(SearchDocument(evidence, normalized, tokens, *features(tokens, search_text)))

    # Deterministic cross-source order: all table rows, then all text sentences.
    evidence = original_evidence(question)
    for position, (row, item) in enumerate(zip(question.table, evidence)):
        search_text = " | ".join(row.cells)
        if header_condition == "H1" and detected and position > 0 and len(row.cells) == len(cells):
            search_text = " | ".join([row.cells[0], *(
                f"{header.strip()}: {value}" for header, value in zip(cells[1:], row.cells[1:])
            )])
            joined_ids.append(row.id)
        add(item, search_text)
    for item in evidence[len(question.table):]:
        add(item, item.raw_content)
    df = average = None
    if algorithm != "S1":
        df = Counter(token for document in documents for token in document.frequencies)
        average = sum(len(document.tokens) for document in documents) / len(documents) if documents else 0.0
    info = dict(candidate_id=candidate.id if candidate else None, detected=bool(detected),
                applied=bool(joined_ids), joined_row_count=len(joined_ids), joined_ids=joined_ids)
    return SearchIndex(tuple(documents), df, average, info, algorithm)


def rank(index: SearchIndex, query: str, algorithm: str, settings: Settings = Settings()) -> list[SearchHit]:
    if algorithm not in ALGORITHMS:
        raise ValueError("unknown algorithm")
    if index.algorithm != algorithm:
        raise ValueError(f"index algorithm {index.algorithm} does not match {algorithm}")
    query_tokens = tokenize(query)
    query_unique = set(query_tokens)
    if algorithm == "S3":
        query_bigrams, query_years = bigrams(query_tokens), years(query)
    hits = []
    count = len(index.documents)
    for document in index.documents:
        if algorithm == "S1":
            overlap = query_unique & document.unique_tokens
            score = float(len(overlap))
        else:
            overlap = query_unique & document.frequencies.keys()
            score = 0.0
            if index.average_length:
                length_factor = settings.k1 * (1 - settings.b + settings.b * len(document.tokens) / index.average_length)
                # Sorted iteration avoids hash-seed-dependent float summation.
                for token in sorted(overlap):
                    df = index.document_frequency[token]
                    idf = math.log1p((count - df + 0.5) / (df + 0.5))
                    tf = document.frequencies[token]
                    score += idf * tf * (settings.k1 + 1) / (tf + length_factor)
            if algorithm == "S3":
                score += settings.alpha * len(query_bigrams & document.bigrams)
                score += settings.beta * len(query_years & document.years)
        if score > 0:
            hits.append(SearchHit(document.evidence, score))
    return sorted(hits, key=lambda hit: -hit.score)  # Python stable sort


def top_k(ranking: list[SearchHit], k: int) -> list[SearchHit]:
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    return ranking[:k]
