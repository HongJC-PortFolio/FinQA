"""M verifier/repair follow-up: A0/A1 x B1/B2 on dev 30 + dev_unans 10 (inference side).

Exploratory follow-up only. Same storage scheme and resume rules as the initial-prompt experiment
(experiments/prompt_experiment.py, whose helpers are reused) and the same Runner
(experiments.agent_runner.run_experiment):

    <root>/<label>/<split>/<shard>/   (label: A0_B1, A1_B1, A0_B2, A1_B2, A0_B3, A1_B3; split: dev, dev_unans)

B0 (A0_B0, A1_B0) and P1 are NOT run here: they are the stored results of the earlier prompt
experiment, read only by experiments/verification_analysis.py. Use a root separate from the
earlier experiment. No answer file is opened here.
"""

from pathlib import Path

from agents.prompt_variants import prompt_definition
from agents.verification_variants import verification_definition
from . import prompt_experiment as pe
from .agent_runner import provenance, read_questions, run_experiment
from .runner_storage import read_store

# label: (condition, prompt_variant, verification_variant)
LABELS = {f'{a}_{b}': ('M', a, b) for b in ('B1', 'B2', 'B3') for a in ('A0', 'A1')}
SPLITS = pe.SPLITS
FIXED_SETTINGS = pe.FIXED_SETTINGS  # Identical common settings to the earlier experiment.
SharedEngine = pe.SharedEngine
split_files = pe.split_files
shards = pe.shards


def runtime_shard():
    # Same per-process shard name as the earlier experiment module (one per Colab runtime).
    return pe.RUNTIME_SHARD


def store_config(repo, output, label, split, *, revision, question_ids=None, resume=False, catalog=None):
    condition, prompt_variant, verification_variant = (catalog or LABELS)[label]
    questions, manifest = split_files(repo, split)
    return dict(FIXED_SETTINGS, questions=str(questions), dataset_manifest=str(manifest), output=str(output),
                revision=revision, conditions=[condition], question_ids=question_ids, resume=resume,
                prompt_variant=prompt_variant, verification_variant=verification_variant)


def check_store(manifest, label, split, *, dataset_sha256=None, code=None, catalog=None):
    """Reject a store whose recorded condition/prompt/verifier/data/code differs from this label."""
    common = manifest['common']
    settings = common['settings']
    condition, prompt_variant, verification_variant = (catalog or LABELS)[label]
    recorded = (settings['conditions'], settings.get('prompt_variant'), settings.get('verification_variant'))
    if recorded != ([condition], prompt_variant, verification_variant):
        raise ValueError(f'{label}/{split}: store condition {recorded} does not match')
    for name, value in FIXED_SETTINGS.items():
        if name != 'local_files_only' and settings.get(name) != value:
            raise ValueError(f'{label}/{split}: store setting {name}={settings.get(name)!r} differs')
    if common.get('prompt', {}).get('system_prompt_sha256') != prompt_definition(prompt_variant)['system_prompt_sha256']:
        raise ValueError(f'{label}/{split}: stored prompt hash differs from the current {prompt_variant} prompt')
    if common.get('verification') != verification_definition(verification_variant):
        raise ValueError(f'{label}/{split}: stored verification definition differs from the current {verification_variant}')
    if dataset_sha256 is not None and common['dataset']['sha256'] != dataset_sha256:
        raise ValueError(f'{label}/{split}: question file hash differs')
    if code is not None and common['code'] != code:
        raise ValueError(f'{label}/{split}: store was produced by different code {common["code"]}')


def completed(root, label, split, *, exclude=None, dataset_sha256=None, code=None, catalog=None):
    """Execution keys stored by all shards except `exclude`; duplicates across shards are errors."""
    done, owners = {}, {}
    for shard in shards(root, label, split):
        if exclude is not None and shard.name == exclude:
            continue
        manifest, _, records = read_store(shard)  # Checksums, locks, temp files, identity.
        check_store(manifest, label, split, dataset_sha256=dataset_sha256, code=code, catalog=catalog)
        for identity, record in records.items():
            if identity in done:
                raise ValueError(f'{label}/{split}: duplicate execution {identity} in {owners[identity]} and {shard.name}')
            done[identity], owners[identity] = record, shard.name
    return done


def run_store(repo, root, label, split, *, revision, engine_factory, question_ids=None, resume=False,
              runtime=None, provenance_factory=provenance, shard=None, catalog=None):
    """Run one label/split, skipping questions any shard already holds (failed results included)."""
    shard = shard or runtime_shard()
    questions_path, _ = split_files(repo, split)
    _, dataset = read_questions(questions_path)
    code = provenance_factory()
    code = {k: code[k] for k in ('commit', 'source_sha256')}
    if question_ids is not None and not set(question_ids) <= set(dataset['qids']):
        raise ValueError(f'{split}: selected qids not in the question file')
    wanted = list(dataset['qids'] if question_ids is None else question_ids)
    condition = (catalog or LABELS)[label][0]
    prior = completed(root, label, split, exclude=shard, dataset_sha256=dataset['sha256'], code=code, catalog=catalog)
    if prior and not resume:
        raise FileExistsError(f'{label}/{split}: earlier results exist; set resume=True to continue')
    remaining = [q for q in wanted if (q, condition, 1) not in prior]
    output = Path(root) / label / split / shard
    if not remaining:
        return dict(label=label, split=split, shard=None, selected=0, executed=0, skipped=len(wanted))
    if (output / 'manifest.json').exists():
        check_store(read_store(output)[0], label, split, dataset_sha256=dataset['sha256'], code=code, catalog=catalog)
    config = store_config(repo, output, label, split, revision=revision, question_ids=remaining,
                          resume=(output / 'manifest.json').exists(), catalog=catalog)
    result = run_experiment(config, engine_factory=engine_factory, runtime=runtime,
                            provenance_factory=provenance_factory)
    return dict(label=label, split=split, shard=shard, **{k: result[k] for k in ('selected', 'executed', 'skipped')})


def run_all(repo, root, *, labels, splits, revision, engine_factory, question_ids=None, resume=False,
            runtime=None, provenance_factory=provenance, catalog=None):
    """Run labels x splits in a fixed order with one shared engine. question_ids: {split: [qid]} or None."""
    for label in labels:
        if label not in (catalog or LABELS):
            raise ValueError(f'unknown label {label}')
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f'unknown split {split}')
    reports = []
    for label in labels:
        for split in splits:
            selected = None if question_ids is None else question_ids.get(split)
            if question_ids is not None and not selected:
                continue
            reports.append(run_store(repo, root, label, split, revision=revision, engine_factory=engine_factory,
                                     question_ids=selected, resume=resume, runtime=runtime,
                                     provenance_factory=provenance_factory, catalog=catalog))
    return reports


def status(repo, root, *, labels=None, splits=tuple(SPLITS), catalog=None):
    """Completion per label/split across shards (question files only; no answers)."""
    rows = []
    catalog = catalog or LABELS
    for label in (tuple(catalog) if labels is None else labels):
        for split in splits:
            questions_path, _ = split_files(repo, split)
            _, dataset = read_questions(questions_path)
            condition = catalog[label][0]
            row = dict(label=label, split=split, expected=dataset['count'], shards=len(shards(root, label, split)))
            try:
                done = completed(root, label, split, dataset_sha256=dataset['sha256'], catalog=catalog)
            except ValueError as exc:
                rows.append(dict(row, error=str(exc)))
                continue
            keys = {(q, condition, 1) for q in dataset['qids']}
            statuses = [r['run']['result']['status'] for k, r in done.items() if k in keys]
            rows.append(dict(row, completed=len(keys & done.keys()),
                missing=sorted(k[0] for k in keys - done.keys()), unexpected=len(done.keys() - keys),
                answered=statuses.count('answered'), insufficient_evidence=statuses.count('insufficient_evidence'),
                failed=statuses.count('failed'), error=None))
    return rows


def definitions(catalog=None):
    """Prompt and verification hashes of every label (printed by the notebooks)."""
    return {label: dict(prompt_sha256=prompt_definition(a)['system_prompt_sha256'],
                        verification=verification_definition(b))
            for label, (_, a, b) in (catalog or LABELS).items()}
