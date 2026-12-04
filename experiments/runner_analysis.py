"""Post-inference adapter for the unchanged official scorer. CPU only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from scoring import score as official
from .runner_storage import read_store, encoded, inventory


def analyze(store, answers, output, *, allow_partial=False):
    manifest, sessions, records = read_store(store)
    common = manifest['common']
    report = inventory(store)
    if report['missing'] and not allow_partial:
        raise ValueError('Missing executions; explicitly set allow_partial for exploratory scoring')
    answer_bytes = Path(answers).read_bytes()
    answer_hash = hashlib.sha256(answer_bytes).hexdigest()
    expected_hash = common['dataset'].get('answer_sha256')
    if expected_hash is not None and expected_hash != answer_hash:
        raise ValueError('answers differ from the recorded team manifest')
    golds = {}
    for line in answer_bytes.decode('utf-8').splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        if row['qid'] in golds: raise ValueError('duplicate answer qid')
        golds[row['qid']] = row
    if set(golds) != set(common['dataset']['qids']):
        raise ValueError('answer/question ID sets differ')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summaries, table = [], []
    for condition in common['settings']['conditions']:
        condition_scores = []
        for repetition in common['settings']['repetitions']:
            selected = [r for r in records.values() if r['condition']==condition and r['repetition']==repetition]
            filename = f'{condition.replace("+", "plus")}_repeat{repetition}.jsonl'
            with (output/filename).open('x', encoding='utf-8') as stream:
                for row in sorted(selected, key=lambda r:r['qid']):
                    stream.write(encoded({'qid':row['qid'],'result':row['run']['result']}).decode('utf-8')+'\n')
            # Exactly the official loader and scoring implementation; no local judging rules.
            class Fields:
                qid_field, result_field, status_field, answer_field = 'qid','result','status','answer'
            loaded = official.load_results(str(output/filename), Fields)
            summary, detail = official.score(golds, loaded, strict=not allow_partial)
            summaries.append(dict(condition=condition, repetition=repetition, summary=summary, detail=detail))
            condition_scores.append(summary)
        runs = [r['run'] for r in records.values() if r['condition']==condition]
        n = sum(s['n_total'] for s in condition_scores)
        correct = sum(s['answerable']['correct']+s['unanswerable']['correct'] for s in condition_scores)
        false_n = sum(s['false_refusal']['count'] for s in condition_scores)
        answerable_n = sum(s['n_answerable'] for s in condition_scores)
        unans_n = sum(s['n_unanswerable'] for s in condition_scores)
        row = dict(agent=condition, expected=n, completed=len(runs), missing=n-len(runs),
            accuracy=correct/n if n else None,
            false_refusal_rate=false_n/answerable_n if answerable_n else None,
            unanswerable_accuracy=sum(s['unanswerable']['correct'] for s in condition_scores)/unans_n if unans_n else None,
            failed_rate=sum(r['result']['status']=='failed' for r in runs)/len(runs) if runs else None,
            correct_exact_only=sum(s['answerable']['correct_by_exact_match_only'] for s in condition_scores),
            callback_mismatches=sum(r['callback_counts'].get('matches_engine_and_tools') is False for r in runs),
            incomplete_measurements=sum(not r['coverage'].get('calls_complete',False) or
                r['coverage'].get('input_tokens_unknown',0)>0 or r['coverage'].get('output_tokens_unknown',0)>0 for r in runs))
        for metric in ('total_latency','llm_latency','tool_latency','validation_latency','input_tokens','output_tokens',
                       'llm_calls','tool_calls','repair_count','max_context_length','peak_vram'):
            values = [r['metrics'][metric] for r in runs if r['metrics'][metric] is not None]
            row['mean_'+metric] = mean(values) if values else None
            if metric=='peak_vram': row['vram_measured_runs']=len(values)
        table.append(row)
    payload = dict(inventory=report, answer_sha256=answer_hash,
        scorer_sha256=hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),
        allow_partial=allow_partial, summaries=summaries, table=table,
        metric_policy='Means over saved runs including failed; missing excluded from cost means; unknown token coverage retained.')
    (output/'analysis.json').write_bytes(encoded(payload))
    with (output/'comparison.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('store'); parser.add_argument('answers'); parser.add_argument('output')
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    result=analyze(args.store,args.answers,args.output,allow_partial=args.allow_partial)
    print(json.dumps(result['table'],ensure_ascii=False,indent=2))


if __name__=='__main__': main()
