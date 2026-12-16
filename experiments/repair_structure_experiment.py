"""M repair-structure follow-up: A1 x B4/B5/B6 on dev 30 + dev_unans 10 (inference side).

2x2 on top of A1_B3 (agents/verification_variants.py):
    B3  existing repair input, existing B3 grammar        (stored result, not run here)
    B4  H04 repair input without verified duplicates
    B5  H03 repair grammar (calculator operator enum + exact arity)
    B6  B4 + B5

Exactly the storage scheme, resume rules and Runner of experiments/verification_experiment.py,
under a separate root:

    <root>/<label>/<split>/<shard>/   (label: A1_B4, A1_B5, A1_B6; split: dev, dev_unans)

P1 and A1_B3 are the stored earlier results, read only by experiments/repair_structure_analysis.py.
No answer file is opened here.
"""

from functools import partial

from . import verification_experiment as ve

# label: (condition, prompt_variant, verification_variant)
LABELS = {f'A1_{b}': ('M', 'A1', b) for b in ('B4', 'B5', 'B6')}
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
