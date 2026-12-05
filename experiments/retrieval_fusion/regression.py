"""Compare seven control pairs with saved formal v2 results after retrieval."""

import json
import math

from experiments.retrieval.run_experiment import load_jsonl
from .retrieval_methods import Condition, reference_condition


def compare_records(records, expected):
    lookup = {}
    for row in expected:
        key = (row['qid'], row['condition_id'], row['top_k'])
        if key in lookup:
            raise ValueError(f'duplicate reference record: {key}')
        lookup[key] = row
    mismatches, exact_differences = [], []
    checked = token_checked = 0
    maximum = 0.0
    for row in records:
        reference = reference_condition(Condition(**row['condition']))
        if reference is None:
            continue
        checked += 1
        identity = dict(qid=row['qid'], condition_id=row['condition_id'], reference=reference, top_k=row['top_k'])
        old = lookup.get((row['qid'], reference, row['top_k']))
        if old is None:
            mismatches.append(dict(**identity, field='missing_reference_record'))
            continue
        for field in ('returned_ids', 'returned_evidence', 'gold_ids', 'missing_gold_ids', 'metrics'):
            if row[field] != old[field]:
                mismatches.append(dict(**identity, field=field))
        # Evidence, rank and order must be exact; only scores have a tolerance.
        structure = lambda ranking: [{k: v for k, v in h.items() if k != 'score'} for h in ranking]
        if structure(row['ranking']) != structure(old['ranking']):
            mismatches.append(dict(**identity, field='ranking_structure'))
        for new_hit, old_hit in zip(row['ranking'], old['ranking']):
            a, b = new_hit['score'], old_hit['score']
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (a, b)):
                mismatches.append(dict(**identity, field='nonfinite_score'))
                continue
            difference = abs(a - b)
            maximum = max(maximum, difference)
            if difference:
                exact_differences.append(dict(**identity, evidence_id=new_hit['evidence']['evidence_id'], difference=difference))
            if difference > 1e-12:
                mismatches.append(dict(**identity, field='score_outside_tolerance'))
        a, b = row['efficiency']['returned_tokens'], old['efficiency']['returned_tokens']
        if a is not None and b is not None:
            token_checked += 1
            if a != b:
                mismatches.append(dict(**identity, field='returned_tokens'))
    return dict(checked_records=checked, token_checked_records=token_checked,
                token_unchecked_records=checked-token_checked,
                retrieval_exact_match=checked > 0 and not mismatches and not exact_differences,
                retrieval_compatible_match=checked > 0 and not mismatches,
                exact_match=checked > 0 and token_checked == checked and not mismatches and not exact_differences,
                compatible_match=checked > 0 and token_checked == checked and not mismatches,
                mismatch_count=len(mismatches), mismatches=mismatches,
                exact_score_difference_count=len(exact_differences), exact_score_differences=exact_differences,
                max_score_difference=maximum, score_absolute_tolerance=1e-12,
                score_relative_tolerance=0, timing_compared=False)


def compare_saved(records, directory, config):
    if directory is None:
        return dict(status='unavailable', reason='formal R0-R4 result directory not supplied',
                    exact_match=False, compatible_match=False, timing_compared=False)
    try:
        old_config = json.loads((directory / 'experiment_config.json').read_text(encoding='utf-8'))
        if (old_config.get('limit') is not None or old_config.get('condition_count') != 45
                or old_config.get('question_count') != config['available_question_count']
                or old_config.get('evaluation_record_count') != config['available_question_count'] * 45 * 3):
            raise ValueError('reference must be a complete formal R0-R4 run, not smoke results')
        old = load_jsonl(directory / 'per_question.jsonl')
        if len(old) != old_config['evaluation_record_count']:
            raise ValueError('reference record count differs from configuration')
        result = compare_records(records, old)
        result['data_hashes_match'] = old_config.get('data_sha256') == config['data_sha256']
        result['settings_match'] = old_config.get('parameters') == config['parameters']
        tokenizer_fields = ('id', 'resolved_revision', 'tokenizer_sha256')
        result['tokenizer_matches'] = all(config['tokenizer'].get(k) is not None and
            config['tokenizer'].get(k) == old_config.get('tokenizer', {}).get(k) for k in tokenizer_fields)
        provenance = result['data_hashes_match'] and result['settings_match']
        result['retrieval_exact_match'] &= provenance
        result['retrieval_compatible_match'] &= provenance
        result['exact_match'] &= provenance and result['tokenizer_matches']
        result['compatible_match'] &= provenance and result['tokenizer_matches']
        result['status'] = ('matched' if result['compatible_match'] else
                            'partial' if result['retrieval_compatible_match'] else 'mismatch')
        result['reference_directory'] = str(directory)
        return result
    except FileNotFoundError as exc:
        return dict(status='unavailable', reason=str(exc), exact_match=False, compatible_match=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(status='invalid_reference', reason=str(exc), exact_match=False, compatible_match=False)
