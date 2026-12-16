"""B8 follow-up, experiment B: full M with A1 x B8 on dev 30 + dev_unans 10 (inference side and analysis).

B8 = B5 + one opt-in check (agents/tools/scale_check.py: scale_conversion_missing). Same storage scheme,
resume rules and Runner as experiments/verification_experiment.py, under a separate root:

    <root>/A1_B8/<split>/<shard>/

P1 (prompt experiment) and A1_B5 (repair-structure experiment) are stored earlier results, read only.
Inference opens no answer file; analyze() scores after inference with the existing pipeline.
"""

from functools import partial
from pathlib import Path

from . import verification_analysis as va
from . import verification_experiment as ve
from .repair_structure_analysis import repair_facts

LABELS = {'A1_B8': ('M', 'A1', 'B8')}
SPLITS = ve.SPLITS
SharedEngine = ve.SharedEngine
shards = ve.shards
runtime_shard = ve.runtime_shard

store_config = partial(ve.store_config, catalog=LABELS)
check_store = partial(ve.check_store, catalog=LABELS)
completed = partial(ve.completed, catalog=LABELS)
run_store = partial(ve.run_store, catalog=LABELS)
run_all = partial(ve.run_all, catalog=LABELS)
status = partial(ve.status, catalog=LABELS)
definitions = partial(ve.definitions, catalog=LABELS)

# ---------------------------------------------------------------- analysis (CPU, after inference)

# label: (earlier prompt-experiment label or None, agent, prompt_variant, verification_variant)
CATALOG = {'P1': ('P1', 'P1', None, None), 'A1_B5': (None, 'M', 'A1', 'B5'), 'A1_B8': (None, 'M', 'A1', 'B8')}
PAIRWISE = (('B5->B8', 'A1_B5', 'A1_B8'),)
IDENTITY_PAIRS = (('B5 vs B8', 'A1_B5', 'A1_B8'),)
INTERPRETATION = {'B5->B8': 'scale_conversion_missing check (B8) on top of B5'}
NOTES = ['Exploratory dev 40-question study; one question = 2.5%p. Not comparable to MAIN/Eval results.',
         'P1 and A1_B5 are stored earlier results (read only). B8 differs from B5 only by the opt-in '
         'scale_conversion_missing check; the repair prompt, contract, grammar and policies are B5\'s.',
         'Initial responses should be identical to A1_B5 (same prompt, greedy decoding): see initial_identity.']


def _scale_facts(run):
    checks = [e for e in run['history'] if e['event'] == 'automatic_validation']
    initial = checks[0] if checks else None
    codes = {i['code'] for i in (initial or {}).get('report', {}).get('issues', []) if i.get('status') == 'error'}
    return dict(initial_status=initial['status'] if initial else None,
                scale_issue='scale_conversion_missing' in codes, only_scale_issue=codes == {'scale_conversion_missing'},
                repaired=repair_facts(run) is not None)


def extra_tables(scored, per_question, golds):
    """B8-specific: where the new check fired and what the repair then did (per label)."""
    rows = []
    for label in ('A1_B5', 'A1_B8'):
        if label not in scored:
            continue
        runs = scored[label]['runs']
        mine = [r for r in per_question if r['label'] == label]
        facts = [(r, _scale_facts(runs[r['qid']])) for r in mine if r['qid'] in runs]
        fired = [(r, f) for r, f in facts if f['scale_issue']]
        rows.append(dict(label=label, n=len(mine), scale_issue=len(fired),
                         repair_triggered_only_by_scale=sum(f['only_scale_issue'] for _, f in fired),
                         repaired=sum(f['repaired'] for _, f in fired),
                         initial_correct_among_fired=sum(bool(r.get('initial_correct')) for r, _ in fired),
                         final_correct_among_fired=sum(bool(r.get('final_correct')) for r, _ in fired)))
    return dict(scale_check=rows)


def analyze(repo, prompt_root, b5_root, root, answer_paths, output, *, labels=tuple(CATALOG), allow_partial=False):
    """prompt_root: P1; b5_root: A1_B5 (both read only); root: A1_B8."""
    return va.analyze(repo, prompt_root, root, answer_paths, Path(output), labels=tuple(labels),
                      allow_partial=allow_partial, catalog=CATALOG, roots={'A1_B5': b5_root},
                      pairwise=PAIRWISE, identity_pairs=IDENTITY_PAIRS, interpretation=INTERPRETATION,
                      notes=NOTES, extra_tables=extra_tables)
