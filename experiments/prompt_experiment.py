"""Initial-plan prompt experiment: P1 vs M-A0..A3 on dev 30 + dev_unans 10 (inference side).

Exploratory follow-up only. Reuses experiments.agent_runner.run_experiment for storage, locking,
checksums, warmup, seeds and resume; this module only chooses settings and output paths:

    <root>/<label>/<split>/<shard>/   (label: P1, A0-A3; split: dev, dev_unans)

A shard is the existing Runner store written by one Python process. Rerunning in the same
process resumes that shard. A new Colab runtime writes a new shard holding only the questions
no earlier shard completed, because a reloaded engine has a different XGrammar compile time
and the existing Runner refuses to resume across it. Shards are merged with the existing
runner_storage.merge at analysis time. No answer file is opened here.
"""

from datetime import datetime, timezone
from pathlib import Path
import uuid

from agents.prompt_variants import PROMPT_VARIANTS, prompt_definition
from .agent_runner import provenance, read_questions, run_experiment
from .runner_storage import key, read_store

LABELS = {'P1': ('P1', None), **{v: ('M', v) for v in PROMPT_VARIANTS}}
SPLITS = {'dev': ('dev_questions.jsonl', 'manifest.json'),
          'dev_unans': ('dev_unans_questions.jsonl', 'dev_unans_manifest.json')}
EXPECTED_COUNTS = {'dev': 30, 'dev_unans': 10}
SHARD_PREFIX = 'shard-'
# Latest team settings (D09/D11/D12, v2 Track A / V3 ON): only the prompt condition varies.
FIXED_SETTINGS = dict(repetitions=[1], order='random', seed=42, warmup_calls=1,
    warmup_prompt='Reply with the number 1.', cache_policy='gc_cuda', synchronize=True,
    constrained_decoding=True, constrained_repair=True, memory_interval_seconds=0.1,
    gpu_device=0, nvidia_device='0', main_experiment=False, policies_confirmed=False, local_files_only=False)
# One shard per Python process (Colab runtime); stable across cell reruns in that process.
RUNTIME_SHARD = (SHARD_PREFIX + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-'
                 + uuid.uuid4().hex[:6])


def split_files(repo, split):
    questions, manifest = SPLITS[split]
    data = Path(repo) / 'data_processed'
    return data / questions, data / manifest


def store_config(repo, output, label, split, *, revision, question_ids=None, resume=False):
    condition, variant = LABELS[label]
    questions, manifest = split_files(repo, split)
    config = dict(FIXED_SETTINGS, questions=str(questions), dataset_manifest=str(manifest), output=str(output),
                  revision=revision, conditions=[condition], question_ids=question_ids, resume=resume)
    if variant is not None:
        config['prompt_variant'] = variant
    return config


def shards(root, label, split):
    base = Path(root) / label / split
    return sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith(SHARD_PREFIX)) if base.exists() else []


def check_store(manifest, label, split, *, dataset_sha256=None, code=None):
    """Reject a store whose recorded condition/prompt/data/code differs from this label/split."""
    common = manifest['common']
    settings = common['settings']
    condition, variant = LABELS[label]
    if settings['conditions'] != [condition] or settings.get('prompt_variant') != variant:
        raise ValueError(f'{label}/{split}: store condition {settings["conditions"]}/'
                         f'{settings.get("prompt_variant")} does not match')
    for name, value in FIXED_SETTINGS.items():
        if name != 'local_files_only' and settings.get(name) != value:
            raise ValueError(f'{label}/{split}: store setting {name}={settings.get(name)!r} differs')
    if variant is not None:
        current = prompt_definition(variant)['system_prompt_sha256']
        if common.get('prompt', {}).get('system_prompt_sha256') != current:
            raise ValueError(f'{label}/{split}: stored prompt hash differs from the current {variant} prompt')
    elif 'prompt' in common:
        raise ValueError(f'{label}/{split}: P1 store must not carry a prompt variant')
    if dataset_sha256 is not None and common['dataset']['sha256'] != dataset_sha256:
        raise ValueError(f'{label}/{split}: question file hash differs')
    if code is not None and common['code'] != code:
        raise ValueError(f'{label}/{split}: store was produced by different code {common["code"]}')


def completed(root, label, split, *, exclude=None, dataset_sha256=None, code=None):
    """Execution keys stored by all shards except `exclude`; duplicates across shards are errors."""
    done, owners = {}, {}
    for shard in shards(root, label, split):
        if exclude is not None and shard.name == exclude:
            continue
        manifest, _, records = read_store(shard)  # Checksums, locks, temp files, identity.
        check_store(manifest, label, split, dataset_sha256=dataset_sha256, code=code)
        for identity, record in records.items():
            if identity in done:
                raise ValueError(f'{label}/{split}: duplicate execution {identity} in {owners[identity]} and {shard.name}')
            done[identity], owners[identity] = record, shard.name
    return done


class SharedEngine:
    """Engine factory for run_experiment: load once per runtime, reuse for every store."""
    def __init__(self, factory=None):
        self.factory, self.engine, self.kwargs, self.loads = factory, None, None, 0

    def __call__(self, **kwargs):
        if self.engine is None:
            if self.factory is None:
                from agents.llm_engine import QwenEngine
                self.factory = QwenEngine.from_pretrained
            self.engine, self.kwargs = self.factory(**kwargs), dict(kwargs)
            self.loads += 1
        elif kwargs != self.kwargs:
            raise ValueError(f'engine already loaded with {self.kwargs}; requested {kwargs}')
        return self.engine


def run_store(repo, root, label, split, *, revision, engine_factory, question_ids=None, resume=False,
              runtime=None, provenance_factory=provenance, shard=None):
    """Run one label/split, skipping questions any shard already holds (failed results included)."""
    shard = shard or RUNTIME_SHARD
    questions_path, _ = split_files(repo, split)
    _, dataset = read_questions(questions_path)
    code = provenance_factory()
    code = {k: code[k] for k in ('commit', 'source_sha256')}
    if question_ids is not None and not set(question_ids) <= set(dataset['qids']):
        raise ValueError(f'{split}: selected qids not in the question file')
    wanted = list(dataset['qids'] if question_ids is None else question_ids)
    condition, _ = LABELS[label]
    prior = completed(root, label, split, exclude=shard, dataset_sha256=dataset['sha256'], code=code)
    if prior and not resume:
        raise FileExistsError(f'{label}/{split}: earlier results exist; set resume=True to continue')
    remaining = [q for q in wanted if (q, condition, 1) not in prior]
    output = Path(root) / label / split / shard
    if not remaining:
        return dict(label=label, split=split, shard=None, selected=0, executed=0, skipped=len(wanted))
    if (output / 'manifest.json').exists():
        check_store(read_store(output)[0], label, split, dataset_sha256=dataset['sha256'], code=code)
    config = store_config(repo, output, label, split, revision=revision, question_ids=remaining,
                          resume=(output / 'manifest.json').exists())
    result = run_experiment(config, engine_factory=engine_factory, runtime=runtime,
                            provenance_factory=provenance_factory)
    return dict(label=label, split=split, shard=shard, **{k: result[k] for k in ('selected', 'executed', 'skipped')})


def run_all(repo, root, *, labels, splits, revision, engine_factory, question_ids=None, resume=False,
            runtime=None, provenance_factory=provenance):
    """Run labels x splits in a fixed order with one shared engine. question_ids: {split: [qid]} or None."""
    for label in labels:
        if label not in LABELS:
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
                                     provenance_factory=provenance_factory))
    return reports


def status(repo, root, *, labels=tuple(LABELS), splits=tuple(SPLITS)):
    """Completion per label/split across shards (question files only; no answers)."""
    rows = []
    for label in labels:
        for split in splits:
            questions_path, _ = split_files(repo, split)
            _, dataset = read_questions(questions_path)
            condition, _ = LABELS[label]
            row = dict(label=label, split=split, expected=dataset['count'], shards=len(shards(root, label, split)))
            try:
                done = completed(root, label, split, dataset_sha256=dataset['sha256'])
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


def prompt_hashes():
    return {v: prompt_definition(v)['system_prompt_sha256'] for v in PROMPT_VARIANTS}
