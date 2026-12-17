"""Generalization follow-up on generalization_v1 (200 new questions): P1, A0_B0, A1_B9, one run each.

Inference side only. Separate from the official 92 x 5 x 3 study. The final model A1_B9 and the
other two conditions run unchanged (agents.p1.run_p1, agents.strategies.run_m with prompt /
verification variants); this module only fixes the schedule, storage and progress reporting.

The existing Runner (experiments.agent_runner.run_experiment) runs one store at a time, but the
600 runs here are interleaved across conditions inside each cumulative block. So this module
writes the existing store format itself (runner_storage.save / read_store / merge, one store per
label), with the same common/session/warmup/run records run_experiment writes:

    <root>/<label>/<shard>/      label: P1, A0_B0, A1_B9; shard: one per Python process

One process loads the engine once, warms it up once and writes that warmup into each label store
of the session. Every run is saved immediately. A later process resumes in a new shard and runs
only the keys no shard holds; recorded failed / insufficient_evidence results are never rerun.
The answer file is never opened here: only its hash is copied from the dataset manifest.
"""

from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
import uuid

from agents.llm_engine import GENERATION_SETTINGS, MAX_LLM_CALLS, MAX_TOOL_CALLS
from agents.model_loader import MODEL_ID
from agents.prompt_variants import prompt_definition
from agents.verification_variants import verification_definition
from . import prompt_experiment as pe
from .agent_runner import AGENTS, Runtime, now, provenance, read_questions
from .runner_config import RunnerConfig
from .runner_storage import digest, key, read_store, save, writer

DATASET = 'generalization_v1'
DATA_DIR = Path('data_processed') / DATASET
QUESTIONS, BLOCKS, MANIFEST, ANSWERS = 'questions.jsonl', 'cumulative_blocks.json', 'manifest.json', 'answers.jsonl'
# label: (condition, prompt_variant, verification_variant). A1_B9 is the frozen final model.
LABELS = {'P1': ('P1', None, None), 'A0_B0': ('M', 'A0', None), 'A1_B9': ('M', 'A1', 'B9')}
MODEL_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
FIXED_SETTINGS = pe.FIXED_SETTINGS          # Same settings as the prompt / verification experiments.
BLOCK_SIZE, BLOCK_COMPOSITION = 50, {'single': 25, 'multi': 25}
SCHEDULE_TAG = DATASET + '-run-block'
# Prior per-run wall seconds (earlier dev T4 logs, incl. ~0.4 s Runner overhead). ETA fallback only.
PRIOR_SECONDS = {'P1': 26.9, 'A0_B0': 13.6, 'A1_B9': 14.1}
BUDGET_MINUTES = 240
MIN_OBSERVED = 5                            # Per label, before observed means replace the prior.
SHARD_PREFIX = pe.SHARD_PREFIX
SharedEngine = pe.SharedEngine              # Load the engine once per runtime.


def runtime_shard():
    return pe.RUNTIME_SHARD                 # One shard name per Python process (Colab runtime).


# ---------------------------------------------------------------- data (questions only)


def load_dataset(repo):
    """Questions + blocks checked against the frozen manifest. The answer file is never opened."""
    data = Path(repo) / DATA_DIR
    raw_manifest = (data / MANIFEST).read_bytes()
    manifest = json.loads(raw_manifest)
    hashes = manifest['output_sha256']
    questions, dataset = read_questions(data / QUESTIONS)
    if hashes.get(QUESTIONS) != dataset['sha256']:
        raise ValueError('question file differs from the generalization_v1 manifest')
    raw_blocks = (data / BLOCKS).read_bytes()
    if hashes.get(BLOCKS) != hashlib.sha256(raw_blocks).hexdigest():
        raise ValueError('block file differs from the generalization_v1 manifest')
    if manifest.get('dataset') != DATASET or set(manifest['id_map']) != set(dataset['qids']):
        raise ValueError('question IDs differ from the generalization_v1 manifest')
    if not isinstance(hashes.get(ANSWERS), str) or len(hashes[ANSWERS]) != 64:
        raise ValueError('manifest has no answer hash')
    stored = json.loads(raw_blocks)
    blocks = {}
    for entry in stored['blocks']:
        qids = list(entry['qids'])
        if (len(qids) != BLOCK_SIZE or len(set(qids)) != BLOCK_SIZE or entry['composition'] != BLOCK_COMPOSITION
                or manifest['blocks'][str(entry['block'])] != qids):
            raise ValueError(f'block {entry["block"]} is not a frozen 25 single + 25 multi block')
        blocks[entry['block']] = qids
    if sorted(blocks) != [1, 2, 3, 4]:
        raise ValueError('blocks must be 1-4')
    union = [q for k in sorted(blocks) for q in blocks[k]]
    if len(union) != len(set(union)) or set(union) != set(dataset['qids']):
        raise ValueError('blocks do not partition the 200 questions')
    for size, qids in stored['cumulative'].items():
        k = int(size) // BLOCK_SIZE
        if int(size) != BLOCK_SIZE * k or set(qids) != {q for b in range(1, k + 1) for q in blocks[b]}:
            raise ValueError(f'cumulative {size} is not blocks 1-{k}')
    dataset.update(name=DATASET, version=manifest.get('version'),
                   manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
                   blocks_sha256=hashes[BLOCKS], answer_sha256=hashes[ANSWERS],
                   blocks={str(k): blocks[k] for k in sorted(blocks)})
    return questions, dataset


def schedule(dataset, *, seed=FIXED_SETTINGS['seed'], labels=tuple(LABELS)):
    """Blocks 1-4 in order; inside a block the 150 (question, label) runs are shuffled with a fixed seed."""
    order = []
    for block in sorted(dataset['blocks'], key=int):
        runs = sorted((q, label) for q in dataset['blocks'][block] for label in labels)
        random.Random(int(digest([seed, SCHEDULE_TAG + block])[:16], 16)).shuffle(runs)
        order += [dict(block=int(block), qid=q, label=label) for q, label in runs]
    return order


def run_key(item):
    return item['qid'], LABELS[item['label']][0], 1


# ---------------------------------------------------------------- stores


def config_for(repo, output, label, *, revision, resume):
    condition, prompt_variant, verification_variant = LABELS[label]
    data = Path(repo) / DATA_DIR
    return RunnerConfig.model_validate(dict(
        FIXED_SETTINGS, questions=str(data / QUESTIONS), dataset_manifest=str(data / MANIFEST), output=str(output),
        revision=revision, conditions=[condition], resume=resume, prompt_variant=prompt_variant,
        verification_variant=verification_variant))


def experiment_definition(dataset):
    return dict(name=DATASET, labels={k: list(v) for k, v in LABELS.items()}, interleaved=True,
                schedule_tag=SCHEDULE_TAG, schedule_sha256=digest(schedule(dataset)),
                blocks_sha256=dataset['blocks_sha256'], budget_minutes=BUDGET_MINUTES)


def common_for(config, dataset, code, metadata, environment):
    """The same common record run_experiment writes, plus the interleaved-experiment definition."""
    common = dict(settings=config.common(), dataset=dataset, code=code, engine=metadata,
        software={k: environment[k] for k in ('python', 'packages', 'cuda')},
        hardware=dict(cuda_available=environment['cuda_available'],
            gpu_models_drivers=[row.split(',')[2:4] for row in (environment.get('gpu_inventory') or '').splitlines()]),
        loading=dict(load_in_4bit=True, quant_type='nf4', compute_dtype='float16', double_quant=True,
                     device_map='auto', eval_mode=True),
        limits=dict(llm_calls=MAX_LLM_CALLS, tool_calls=MAX_TOOL_CALLS, repair_count=1),
        measurement=dict(latency_unit='seconds', memory_unit='MB (10^6 bytes)',
            peak='nvidia-smi sampled device memory', torch_peak_reset='per question', experiment=True),
        experiment=experiment_definition(dataset))
    if config.prompt_variant is not None:
        common['prompt'] = prompt_definition(config.prompt_variant)
    if config.verification_variant is not None:
        common['verification'] = verification_definition(config.verification_variant)
    return common


def check_engine(metadata, revision):
    if metadata.get('model_id') != MODEL_ID or metadata.get('generation') != GENERATION_SETTINGS:
        raise ValueError('engine violates common model/generation settings')
    if revision != MODEL_REVISION or metadata.get('requested_revision') != revision:
        raise ValueError(f'generalization run requires the pinned revision {MODEL_REVISION}')
    if metadata.get('model_revision') != MODEL_REVISION or metadata.get('tokenizer_revision') != MODEL_REVISION:
        raise ValueError('resolved model/tokenizer revision differs from the pinned revision')
    if not metadata.get('constrained_decoding') or metadata.get('constrained_repair') is not True:
        raise ValueError('constrained decoding and constrained repair must both be enabled')


def check_store(manifest, label, *, dataset=None, code=None):
    """Reject a store whose condition, prompt, verifier, settings, data, code or model differ."""
    common = manifest['common']
    settings = common['settings']
    condition, prompt_variant, verification_variant = LABELS[label]
    recorded = (settings['conditions'], settings.get('prompt_variant'), settings.get('verification_variant'))
    if recorded != ([condition], prompt_variant, verification_variant):
        raise ValueError(f'{label}: store condition {recorded} does not match')
    for name, value in FIXED_SETTINGS.items():
        if name != 'local_files_only' and settings.get(name) != value:
            raise ValueError(f'{label}: store setting {name}={settings.get(name)!r} differs')
    if settings.get('revision') != MODEL_REVISION:
        raise ValueError(f'{label}: store model revision differs')
    check_engine(common['engine'], settings['revision'])
    expected_prompt = prompt_definition(prompt_variant) if prompt_variant else None
    if common.get('prompt') != expected_prompt:
        raise ValueError(f'{label}: stored prompt differs from the current {prompt_variant} prompt')
    expected_verification = verification_definition(verification_variant) if verification_variant else None
    if common.get('verification') != expected_verification:
        raise ValueError(f'{label}: stored verification differs from the current {verification_variant}')
    if (common.get('experiment') or {}).get('name') != DATASET:
        raise ValueError(f'{label}: store is not a {DATASET} store')
    if dataset is not None:
        if common['dataset'] != dataset or common['experiment'] != experiment_definition(dataset):
            raise ValueError(f'{label}: stored dataset/schedule differs from the frozen {DATASET} files')
    if code is not None and common['code'] != code:
        raise ValueError(f'{label}: store was produced by different code {common["code"]}')


def shards(root, label):
    base = Path(root) / label
    return sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith(SHARD_PREFIX)) if base.exists() else []


def completed(root, label, *, exclude=None, dataset=None, code=None):
    """{key: record} over all shards except `exclude`; a key held by two shards is an error."""
    done, owners = {}, {}
    for shard in shards(root, label):
        if exclude is not None and shard.name == exclude:
            continue
        manifest, _, records = read_store(shard)  # Locks, temp files, checksums, identity.
        check_store(manifest, label, dataset=dataset, code=code)
        for identity, record in records.items():
            if identity in done:
                raise ValueError(f'{label}: duplicate execution {identity} in {owners[identity]} and {shard.name}')
            done[identity], owners[identity] = record, shard.name
    return done


def lock_report(root):
    """Leftover writer locks / incomplete writes under root (after a lost runtime)."""
    rows = []
    for label in LABELS:
        for shard in shards(root, label):
            rows += [dict(label=label, shard=shard.name, kind='lock', path=str(p))
                     for p in [shard / '.writer.lock'] if p.exists()]
            rows += [dict(label=label, shard=shard.name, kind='incomplete_write', path=str(p))
                     for p in shard.rglob('*.tmp')]
    return rows


def archive_leftovers(root, *, confirm_old_process_stopped):
    """Rename leftover locks and incomplete temp writes (never-recorded runs) so resume can proceed.

    Only after the user confirmed no other process writes under root. Saved runs are untouched; a run
    whose write was incomplete was never recorded and is executed again by the next session.
    """
    rows = lock_report(root)
    if rows and not confirm_old_process_stopped:
        raise RuntimeError('leftover locks/incomplete writes found; confirm the old runtime stopped first')
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    for row in rows:
        path = Path(row['path'])
        target = path.with_name(f'{path.name}.archived-{stamp}')
        path.rename(target)
        row['archived_as'] = str(target)
    return rows


# ---------------------------------------------------------------- progress (no correctness shown)


class Progress:
    """Counts, elapsed, per-label wall means and ETA. Never sees results or answers."""

    def __init__(self, full, done_before, *, clock=time.monotonic, report=print, first=600, every=600,
                 budget_minutes=BUDGET_MINUTES):
        self.labels = list(LABELS)
        self.total = {l: sum(1 for i in full if i['label'] == l) for l in self.labels}
        self.done = {l: sum(1 for i in full if i['label'] == l and run_key(i) in done_before[l]) for l in self.labels}
        self.before = sum(self.done.values())
        self.walls = {l: [] for l in self.labels}
        self.clock, self.report, self.first, self.every = clock, report, first, every
        self.budget = budget_minutes
        self.start = self.next_report = None
        self.block = None
        self.saved = 0
        self.error = None

    def begin(self):
        self.start = self.clock()
        self.next_report = self.start + self.first
        self.report(self.render('start (prior-based ETA)'))

    def record(self, item, wall):
        self.walls[item['label']].append(wall)
        self.done[item['label']] += 1
        self.saved += 1
        if self.clock() >= self.next_report:
            self.report(self.render('periodic'))
            while self.next_report <= self.clock():
                self.next_report += self.every

    def enter_block(self, block):
        if self.block is not None and block != self.block:
            self.report(self.render(f'block {self.block} finished'))
        self.block = block

    def estimate(self):
        """(eta_seconds, low, high, basis). Remaining runs x per-label mean wall, with a 95% range."""
        eta = var = 0.0
        basis = []
        for label in self.labels:
            remaining = self.total[label] - self.done[label]
            walls = self.walls[label]
            if len(walls) >= MIN_OBSERVED:
                mean = sum(walls) / len(walls)
                sd = math.sqrt(sum((w - mean) ** 2 for w in walls) / (len(walls) - 1))
                n = len(walls)
                basis.append(f'{label}:observed(n={n})')
            else:
                mean, sd, n = PRIOR_SECONDS[label], PRIOR_SECONDS[label] * 0.5, 1
                basis.append(f'{label}:prior')
            eta += remaining * mean
            # Uncertainty of the mean (shared by all remaining runs) + run-to-run spread.
            var += remaining ** 2 * sd ** 2 / n + remaining * sd ** 2
        half = 1.96 * math.sqrt(var)
        return eta, max(0.0, eta - half), eta + half, ', '.join(basis)

    def snapshot(self):
        elapsed = (self.clock() - self.start) if self.start is not None else 0.0
        eta, low, high, basis = self.estimate()
        total, done = sum(self.total.values()), sum(self.done.values())
        observed = sum(len(w) for w in self.walls.values())
        return dict(total=total, done=done, remaining=total - done, done_before_session=self.before,
                    done_by_label=dict(self.done), total_by_label=dict(self.total),
                    mean_wall_seconds={l: (sum(w) / len(w) if w else None) for l, w in self.walls.items()},
                    observed_runs=observed, elapsed_minutes=elapsed / 60, eta_minutes=eta / 60,
                    eta_low_minutes=low / 60, eta_high_minutes=high / 60, eta_basis=basis,
                    low_sample=observed < 30, projected_session_minutes=(elapsed + eta) / 60,
                    budget_minutes=self.budget, current_block=self.block, saved_this_session=self.saved,
                    error=self.error)

    def render(self, reason):
        s = self.snapshot()
        labels = ' | '.join(
            f"{l} {s['done_by_label'][l]}/{s['total_by_label'][l]} "
            f"mean {s['mean_wall_seconds'][l]:.1f}s" if s['mean_wall_seconds'][l] is not None
            else f"{l} {s['done_by_label'][l]}/{s['total_by_label'][l]} mean -" for l in self.labels)
        warn = ' [few samples: wide range]' if s['low_sample'] else ''
        over = ' [projected over budget; run continues unchanged]' if s['projected_session_minutes'] > self.budget else ''
        return (f"[{reason}] block {s['current_block']}/4 | done {s['done']}/{s['total']} "
                f"(earlier sessions {s['done_before_session']}) | remaining {s['remaining']}\n"
                f"  {labels}\n"
                f"  elapsed {s['elapsed_minutes']:.1f} min | ETA {s['eta_minutes']:.1f} min "
                f"(95% {s['eta_low_minutes']:.1f}-{s['eta_high_minutes']:.1f}){warn} | projected session "
                f"{s['projected_session_minutes']:.1f} / budget {self.budget} min{over}\n"
                f"  basis {s['eta_basis']}\n"
                f"  saved this session {s['saved_this_session']} | error {s['error'] or 'none'}")


# ---------------------------------------------------------------- run


def run(repo, root, *, engine_factory, revision=MODEL_REVISION, resume=False, runtime=None,
        provenance_factory=provenance, shard=None, limit=None, require_t4=True, report=print,
        clock=time.monotonic, first_report_seconds=600, report_every_seconds=600):
    """Run every scheduled key no shard holds yet, interleaved, saving each run immediately.

    limit: run only the first `limit` remaining keys of the fixed order (smoke test).
    """
    questions, dataset = load_dataset(repo)
    lookup = {q.qid: q for q in questions}
    code = provenance_factory()
    code_id = {k: code[k] for k in ('commit', 'source_sha256')}
    shard = shard or runtime_shard()
    full = schedule(dataset)
    prior = {label: completed(root, label, exclude=shard, dataset=dataset, code=code_id) for label in LABELS}
    if any(prior.values()) and not resume:
        raise FileExistsError('earlier results exist under this root; set resume=True to continue')
    outputs = {label: Path(root) / label / shard for label in LABELS}
    existing = {}
    for label, output in outputs.items():
        if (output / 'manifest.json').exists():
            if not resume:
                raise FileExistsError(f'{label}: this shard already exists; set resume=True to continue')
            existing[label] = read_store(output)
            check_store(existing[label][0], label, dataset=dataset, code=code_id)
        elif output.exists() and any(output.iterdir()):
            raise ValueError(f'{label}: nonempty shard without a valid manifest')
    done = {label: set(prior[label]) | set(existing[label][2] if label in existing else ()) for label in LABELS}
    remaining = [i for i in full if run_key(i) not in done[i['label']]]
    if limit is not None:
        remaining = remaining[:limit]
    if not remaining:
        return dict(shard=None, session_id=None, selected=0, executed=0, skipped=len(full))
    active = [label for label in LABELS if any(i['label'] == label for i in remaining)]
    runtime = runtime or Runtime()
    configs = {label: config_for(repo, outputs[label], label, revision=revision, resume=label in existing)
               for label in LABELS}
    runtime.seed(FIXED_SETTINGS['seed'])
    engine = engine_factory(revision=revision, local_files_only=FIXED_SETTINGS['local_files_only'],
                            constrained_decoding=True, constrained_repair=True)
    metadata = engine.metadata()
    check_engine(metadata, revision)
    environment = runtime.environment()
    if require_t4 and (not environment['cuda_available'] or 'T4' not in (environment.get('gpu_inventory') or '')):
        raise ValueError('the generalization run requires a reported T4 CUDA GPU')
    session_id = str(uuid.uuid4())
    with ExitStack() as stack:
        stores, fingerprints = {}, {}
        for label in active:
            store = stack.enter_context(writer(outputs[label]))
            common = common_for(configs[label], dataset, code_id, metadata, environment)
            fingerprints[label] = digest(common)
            if label in existing:
                if existing[label][0]['common'] != common:
                    raise ValueError(f'{label}: resume model/software/settings mismatch in this shard')
            else:
                (store / 'runs').mkdir()
                (store / 'sessions').mkdir()
                save(store / 'manifest.json', dict(format_version=1, common=common, fingerprint=fingerprints[label]))
            stores[label] = store
        started = now()
        for label in active:
            mine = [dict(qid=i['qid'], condition=LABELS[label][0], repetition=1) for i in remaining if i['label'] == label]
            save(stores[label] / 'sessions' / f'{session_id}.json', dict(
                session_id=session_id, fingerprint=fingerprints[label], started_at=started,
                config=configs[label].model_dump(), code=code, environment=environment, engine=metadata,
                schedule=mine, label=label, shard=shard, session_labels=active,
                interleaved_order=[[i['block'], i['qid'], i['label']] for i in remaining],
                question_path=str((Path(repo) / DATA_DIR / QUESTIONS).resolve()),
                actual_question_count=dataset['count'], limit=limit))
        warmup = []
        for _ in range(FIXED_SETTINGS['warmup_calls']):      # One warmup per session, outside every result.
            generated = engine.generate([{'role': 'user', 'content': FIXED_SETTINGS['warmup_prompt']}])
            warmup.append(asdict(generated))
            if generated.error:
                for label in active:
                    save(stores[label] / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=True))
                raise RuntimeError('warmup failed; no run executed')
        for label in active:
            save(stores[label] / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=False,
                                                                   shared_by_labels=active))
        progress = Progress(full, done, clock=clock, report=report, first=first_report_seconds,
                            every=report_every_seconds)
        progress.begin()
        executed = 0
        try:
            for item in remaining:
                progress.enter_block(item['block'])
                label = item['label']
                condition, prompt_variant, verification_variant = LABELS[label]
                identity = run_key(item)
                started_at = clock()
                runtime.prepare(configs[label])
                execution_seed = int(digest([FIXED_SETTINGS['seed'], *identity])[:8], 16)
                runtime.seed(execution_seed)
                variant = {}
                if prompt_variant is not None:
                    variant['prompt_variant'] = prompt_variant
                if verification_variant is not None:
                    variant['verification_variant'] = verification_variant
                outcome = AGENTS[condition](lookup[item['qid']], engine, experiment=True,
                                            memory_monitor=runtime.monitor(configs[label]), **variant)
                if outcome.qid != item['qid']:
                    raise ValueError('Agent returned a different qid')
                record = dict(qid=item['qid'], condition=condition, repetition=1, session_id=session_id,
                              fingerprint=fingerprints[label], completed_at=now(), execution_seed=execution_seed,
                              label=label, block=item['block'], run=outcome.to_dict())
                save(stores[label] / 'runs' / f'{digest(list(identity))}.json', record)
                del outcome, record
                executed += 1
                progress.record(item, clock() - started_at)
        except BaseException as exc:
            progress.error = f'{type(exc).__name__}: {exc}'
            report(progress.render('stopped; saved runs are kept, rerun with resume=True'))
            raise
        report(progress.render('session finished'))
        return dict(shard=shard, session_id=session_id, selected=len(remaining), executed=executed,
                    skipped=len(full) - len(remaining), progress=progress.snapshot())


# ---------------------------------------------------------------- status (no correctness)


def status(repo, root):
    """Completion, duplicates and integrity counts per label and block across shards."""
    _, dataset = load_dataset(repo)
    rows = []
    for label in LABELS:
        condition = LABELS[label][0]
        row = dict(label=label, expected=dataset['count'], shards=len(shards(root, label)))
        try:
            done = completed(root, label, dataset=dataset)
        except ValueError as exc:
            rows.append(dict(row, error=str(exc)))
            continue
        keys = {(q, condition, 1) for q in dataset['qids']}
        runs = [r['run'] for r in done.values()]
        row.update(completed=len(keys & done.keys()), missing=len(keys - done.keys()),
                   unexpected=len(done.keys() - keys),
                   **{f'block{b}': sum((q, condition, 1) in done for q in qids) for b, qids in dataset['blocks'].items()},
                   callback_mismatches=sum(r['callback_counts'].get('matches_engine_and_tools') is False for r in runs),
                   vram_measured=sum(r['metrics']['peak_vram'] is not None for r in runs),
                   sessions=len({r['session_id'] for r in done.values()}), error=None)
        rows.append(row)
    return rows


def definitions():
    """Prompt and verification definition hashes per label (printed by the notebooks)."""
    return {label: dict(condition=c, prompt_variant=a, verification_variant=b,
                        prompt_sha256=prompt_definition(a)['system_prompt_sha256'] if a else None,
                        verification_sha256=digest(verification_definition(b)) if b else None)
            for label, (c, a, b) in LABELS.items()}
