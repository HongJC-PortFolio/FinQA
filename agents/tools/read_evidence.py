"""Original evidence and conservative, explicitly identified context only."""

import re
from agents.schemas import QuestionInput
from experiments.retrieval.retrieval_methods import original_evidence
from experiments.retrieval_improvement.additional_information import detect_general_header, select_context
from .models import Issue, ReadResult, UnitObservation
from .numbers import canonical_unit


_UNIT = re.compile(r'(?<!\w)(?:USD|EUR|GBP|JPY|dollars?|euros?|pounds?|yen|thousands?|millions?|billions?|percent|shares?)(?!\w)|[$€£¥%]', re.I)


def read_evidence(question: QuestionInput, evidence_id: str) -> ReadResult:
    question = QuestionInput.model_validate(question.model_dump())
    originals = {e.evidence_id: e for e in original_evidence(question)}
    evidence = originals.get(evidence_id)
    if evidence is None:
        return ReadResult(issues=[Issue(code='unknown_evidence', evidence_id=evidence_id,
                                       message='Evidence ID does not exist; choose a provided original ID.')])
    result = ReadResult(evidence=evidence)
    if evidence.source_type == 'text':
        source = next(s for s in question.text if s.id == evidence_id)
        siblings = [s for s in question.text if s.part == source.part]
        position = next(i for i, s in enumerate(siblings) if s.id == evidence_id)
        result.context = [originals[siblings[i].id] for i in (position-1, position+1) if 0 <= i < len(siblings)]
    else:
        header = detect_general_header(question)
        if header['detected'] and evidence_id in header['linked_ids']:
            result.header = originals[header['candidate_id']]
        elif evidence_id != header['candidate_id'] or not header['detected']:
            result.issues.append(Issue(code='header_unavailable', status='unverifiable', evidence_id=evidence_id,
                message='No unambiguous linked header is identifiable.', details={'reason': header['reason']}))
        # Only explicitly linked table descriptions containing a written unit.
        # Their scope remains an observation, not a unit assignment to a cell.
        result.context = [originals[eid] for eid in select_context(question)['selected_ids']
                          if _UNIT.search(originals[eid].raw_content)]
    # Observations preserve source IDs; they are not assumed to apply to all cells.
    for item in [evidence, *([result.header] if result.header else []), *result.context]:
        texts = item.raw_content if isinstance(item.raw_content, list) else [item.raw_content]
        for text in texts:
            for match in _UNIT.finditer(text):
                result.units.append(UnitObservation(evidence_id=item.evidence_id, raw=match.group(), unit=canonical_unit(match.group())))
    return result
