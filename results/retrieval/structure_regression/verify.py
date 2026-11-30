"""Question-only snapshot/regression utility; run from repository root."""
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from agents.schemas import QuestionInput
from experiments.retrieval.retrieval_methods import ALGORITHMS, HEADERS, Settings, build_index, rank

directory = Path(__file__).resolve().parent
mode = sys.argv[1]
raw = (ROOT / 'data_processed/dev_questions.jsonl').read_bytes()
questions = [QuestionInput.model_validate_json(line) for line in raw.decode('utf-8').splitlines()]
rows = []
for question in questions:
    for algorithm in ALGORITHMS:
        for header in HEADERS:
            kwargs = {'algorithm': algorithm} if 'algorithm' in inspect.signature(build_index).parameters else {}
            index = build_index(question, header, **kwargs)
            hits = rank(index, question.question, algorithm, Settings())
            rows.append(dict(qid=question.qid, algorithm=algorithm, header=header,
                             header_info=index.header_info,
                             ranking=[dict(rank=i, score=h.score, evidence=h.evidence.model_dump())
                                      for i, h in enumerate(hits, 1)]))
snapshot = dict(question_sha256=hashlib.sha256(raw).hexdigest(), qids=[q.qid for q in questions],
                question_count=len(questions), ranking_count=len(rows), rows=rows)
with (directory / f'{mode}.json').open('x', encoding='utf-8') as stream:
    json.dump(snapshot, stream, ensure_ascii=False, indent=2)
if mode == 'after':
    before = json.loads((directory / 'before.json').read_text(encoding='utf-8'))
    key = lambda r: (r['qid'], r['algorithm'], r['header'])
    old, new = ({key(r): r for r in data['rows']} for data in (before, snapshot))
    mismatches = [dict(key=k, before=old.get(k), after=new.get(k))
                  for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)]
    metadata_equal = all(before[k] == snapshot[k] for k in ('question_sha256', 'qids', 'question_count', 'ranking_count'))
    differences = [abs(a['score'] - b['score']) for k in old.keys() & new.keys()
                   for a, b in zip(old[k]['ranking'], new[k]['ranking'])]
    report = dict(question_count=len(questions), ranking_count=len(rows), metadata_equal=metadata_equal,
                  exact_match=before == snapshot, mismatch_count=len(mismatches), mismatches=mismatches,
                  score_tolerance=0, max_score_difference=max(differences, default=0),
                  condition_counts={f'{a}/{h}': sum(r['algorithm'] == a and r['header'] == h for r in rows)
                                    for a in ALGORITHMS for h in HEADERS})
    (directory / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    sys.exit(0 if report['exact_match'] else 1)
print(f'{mode}: {len(questions)} questions, {len(rows)} rankings')
