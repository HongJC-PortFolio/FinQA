"""Offline-capable common Runner. Inference and answer scoring remain separate."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import subprocess
import uuid

from agents.schemas import QuestionInput
from agents.llm_engine import QwenEngine, GENERATION_SETTINGS, MAX_LLM_CALLS, MAX_TOOL_CALLS
from agents.model_loader import MODEL_ID
from agents.gpu_memory import GpuMemoryMonitor
from agents.p0 import run_p0
from agents.p1 import run_p1
from agents.plan_once import run_p1_a
from agents.strategies import run_p1_b, run_m
from .runner_config import RunnerConfig, targets
from .runner_storage import digest, key, save, writer, read_store, inventory, merge, export

AGENTS = {'P0': run_p0, 'P1': run_p1, 'P1+A': run_p1_a, 'P1+B': run_p1_b, 'M': run_m}
ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_questions(path):
    path = Path(path).resolve()
    # Reject the conventional answer files before opening them; no answer option exists.
    if any(word in path.stem.lower() for word in ('answer', 'gold', 'label')):
        raise ValueError('Only question input files are accepted')
    data = path.read_bytes()
    questions = []
    for line in data.decode('utf-8').splitlines():
        if not line.strip():
            raise ValueError('blank question line')
        questions.append(QuestionInput.model_validate_json(line))
    qids = [q.qid for q in questions]
    if not qids or len(qids) != len(set(qids)):
        raise ValueError('question file must be nonempty with unique qids')
    return questions, dict(sha256=hashlib.sha256(data).hexdigest(), count=len(qids), qids=qids)


def provenance():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True, encoding='utf-8').strip()
    # Include actual source bytes, including uncommitted Runner code. Results/data are excluded.
    sources = sorted({*ROOT.glob('requirements*.txt'), *ROOT.glob('agents/**/*.py'),
                      *ROOT.glob('experiments/**/*.py'), *ROOT.glob('experiments/**/requirements*.txt')})
    tree = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return dict(commit=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                worktree_status=git('status', '--porcelain'), source_sha256=digest(tree))


class Runtime:
    """Explicit runtime preparation outside Agent response latency; lazy torch import."""
    def environment(self):
        import torch
        versions = {}
        for name in ('torch', 'transformers', 'accelerate', 'bitsandbytes', 'tokenizers',
                     'huggingface-hub', 'langgraph', 'langchain-core', 'pydantic', 'xgrammar'):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        gpu, error = None, None
        try:
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,pci.bus_id',
                '--format=csv,noheader'], text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            error = str(exc)
        return dict(python=platform.python_version(), packages=versions, cuda=torch.version.cuda,
            cuda_available=torch.cuda.is_available(), gpu_inventory=gpu, gpu_inventory_error=error,
            platform=platform.platform())

    def seed(self, seed):
        import torch
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def prepare(self, config):
        import torch
        if config.synchronize and torch.cuda.is_available():
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)
        if config.cache_policy in ('gc', 'gc_cuda'):
            gc.collect()
        if config.cache_policy == 'gc_cuda' and torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Existing per-question monitor resets peaks at start, after preparation.

    def monitor(self, config):
        return GpuMemoryMonitor(device=config.gpu_device, nvidia_device=config.nvidia_device,
                                interval_seconds=config.memory_interval_seconds)


def run_experiment(config, *, engine_factory=None, runtime=None, provenance_factory=provenance):
    config = RunnerConfig.model_validate(config)
    questions, dataset = read_questions(config.questions)
    if config.main_experiment and dataset['count'] != 92:
        raise ValueError(f"Main study requires 92 questions; actual={dataset['count']}")
    if config.main_experiment and config.dataset_manifest is None:
        raise ValueError('main study requires the team dataset manifest')
    if config.dataset_manifest is not None:
        raw_manifest = Path(config.dataset_manifest).read_bytes()
        team = json.loads(raw_manifest)
        name = Path(config.questions).name
        if team['output_sha256'].get(name) != dataset['sha256']:
            raise ValueError('question hash differs from team manifest')
        split = 'eval' if config.main_experiment else name.split('_')[0]
        if set(team['id_map'][split]) != set(dataset['qids']):
            raise ValueError('question IDs differ from manifest')
        if config.main_experiment and team.get('exclusions', {}).get('counts_after') != dict(eval=92,single=40,multi=40,unanswerable=12):
            raise ValueError('manifest does not describe the agreed 92-question dataset')
        dataset['manifest_sha256'] = hashlib.sha256(raw_manifest).hexdigest()
        # Only a hash, never answer rows/gold evidence, enters the run metadata.
        dataset['answer_sha256'] = (team['output_sha256'].get(name.replace('_questions', '_answers'))
                                    if name.endswith('_questions.jsonl') else None)
    schedule = targets(config, dataset['qids'])
    lookup = {q.qid: q for q in questions}
    runtime = runtime or Runtime()
    code = provenance_factory()
    # Validate existing storage before loading a model or warming it up.
    with writer(config.output) as root:
        existing = None
        if (root / 'manifest.json').exists():
            if not config.resume:
                raise FileExistsError('Existing experiment requires resume=True')
            existing = read_store(root, locked=True)
            common = existing[0]['common']
            if (common['settings'] != config.common() or common['dataset'] != dataset or
                    common['code'] != {k: code[k] for k in ('commit', 'source_sha256')}):
                raise ValueError('resume configuration/data/source mismatch')
            if all(key(t) in existing[2] for t in schedule):
                return dict(selected=len(schedule), executed=0, skipped=len(schedule),
                            expected=len(dataset['qids'])*len(config.conditions)*len(config.repetitions))
        elif any(p.name != '.writer.lock' for p in root.iterdir()):
            raise ValueError('Nonempty destination without valid manifest')
        runtime.seed(config.seed)
        factory = engine_factory or QwenEngine.from_pretrained
        factory_kwargs = dict(revision=config.revision, local_files_only=config.local_files_only)
        if config.constrained_decoding:
            factory_kwargs['constrained_decoding'] = True
            factory_kwargs['constrained_repair'] = config.constrained_repair
        engine = factory(**factory_kwargs)
        metadata = engine.metadata()
        if metadata.get('model_id') != MODEL_ID or metadata.get('generation') != GENERATION_SETTINGS:
            raise ValueError('engine violates common model/generation settings')
        if metadata.get('requested_revision') != config.revision:
            raise ValueError('engine requested revision mismatch')
        if config.constrained_decoding and not metadata.get('constrained_decoding'):
            raise ValueError('engine does not have constrained_decoding enabled')
        if not config.constrained_decoding and metadata.get('constrained_decoding'):
            raise ValueError('engine has unexpected constrained_decoding enabled')
        if config.constrained_decoding and metadata.get('constrained_repair') is not config.constrained_repair:
            raise ValueError('engine constrained_repair setting mismatch')
        if config.main_experiment:
            import re
            revisions = [metadata.get(name) for name in ('model_revision', 'tokenizer_revision')]
            if not all(isinstance(r, str) and re.fullmatch(r'[0-9a-f]{40}', r) for r in revisions):
                raise ValueError('main study requires resolved model and tokenizer commit SHAs')
        environment = runtime.environment()
        if config.main_experiment and (not environment['cuda_available'] or
                                      'T4' not in (environment.get('gpu_inventory') or '')):
            raise ValueError('main study requires a reported T4 CUDA environment')
        common = dict(settings=config.common(), dataset=dataset,
            code={k: code[k] for k in ('commit', 'source_sha256')}, engine=metadata,
            software={k: environment[k] for k in ('python', 'packages', 'cuda')},
            hardware=dict(cuda_available=environment['cuda_available'],
                gpu_models_drivers=[row.split(',')[2:4] for row in (environment.get('gpu_inventory') or '').splitlines()]),
            loading=dict(load_in_4bit=True, quant_type='nf4', compute_dtype='float16', double_quant=True,
                         device_map='auto', eval_mode=True),
            limits=dict(llm_calls=MAX_LLM_CALLS, tool_calls=MAX_TOOL_CALLS, repair_count=1),
            measurement=dict(latency_unit='seconds', memory_unit='MB (10^6 bytes)',
                peak='nvidia-smi sampled device memory', torch_peak_reset='per question', experiment=True))
        if config.prompt_variant is not None:
            from agents.prompt_variants import prompt_definition
            # Static initial prompt text and SHA-256 enter the fingerprint (resume/merge guard).
            common['prompt'] = prompt_definition(config.prompt_variant)
        if config.verification_variant is not None:
            from agents.verification_variants import verification_definition
            # Check option, repair prompt hashes and parser-fix probe enter the fingerprint.
            common['verification'] = verification_definition(config.verification_variant)
        fingerprint = digest(common)
        if existing and existing[0]['common'] != common:
            raise ValueError('resume model revision or software environment mismatch')
        if not existing:
            (root / 'runs').mkdir()
            (root / 'sessions').mkdir()
            save(root / 'manifest.json', dict(format_version=1, common=common, fingerprint=fingerprint))
        records = existing[2] if existing else {}
        session_id = str(uuid.uuid4())
        session = dict(session_id=session_id, fingerprint=fingerprint, started_at=now(),
            config=config.model_dump(), code=code, environment=environment, engine=metadata,
            schedule=schedule, question_path=str(Path(config.questions).resolve()),
            final_dataset_target=92, actual_question_count=dataset['count'],
            final_dataset_count_matches=dataset['count'] == 92)
        save(root / 'sessions' / f'{session_id}.json', session)
        warmup = []
        for _ in range(config.warmup_calls):
            generated = engine.generate([{'role': 'user', 'content': config.warmup_prompt}])
            warmup.append(asdict(generated))
            if generated.error:
                save(root / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=True))
                raise RuntimeError('warmup failed; no question executed')
        save(root / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=False))
        executed = skipped = 0
        variant = {} if config.prompt_variant is None else {'prompt_variant': config.prompt_variant}
        if config.verification_variant is not None:
            variant['verification_variant'] = config.verification_variant
        for target in schedule:
            identity = key(target)
            if identity in records:
                skipped += 1
                continue
            runtime.prepare(config)
            # Stable per-execution seed, independent of sharding/resume. No decoding change.
            execution_seed = int(digest([config.seed, *identity])[:8], 16)
            runtime.seed(execution_seed)
            run = AGENTS[target['condition']](lookup[target['qid']], engine, experiment=True,
                                             memory_monitor=runtime.monitor(config), **variant)
            if run.qid != target['qid']:
                raise ValueError('Agent returned a different qid')
            record = dict(**target, session_id=session_id, fingerprint=fingerprint, completed_at=now(),
                          execution_seed=execution_seed, run=run.to_dict())
            save(root / 'runs' / f'{digest(list(identity))}.json', record)
            # Do not retain prior question contexts or computation graphs in the Runner.
            del run, record
            executed += 1
        return dict(session_id=session_id, selected=len(schedule), executed=executed, skipped=skipped,
                    expected=dataset['count']*len(config.conditions)*len(config.repetitions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('config')
    inspect = sub.add_parser('inspect')
    inspect.add_argument('path')
    joined = sub.add_parser('merge')
    joined.add_argument('output')
    joined.add_argument('sources', nargs='+')
    extracted = sub.add_parser('export')
    extracted.add_argument('path')
    extracted.add_argument('output')
    args = parser.parse_args()
    if args.command == 'run':
        result = run_experiment(RunnerConfig.model_validate_json(Path(args.config).read_text(encoding='utf-8')))
    elif args.command == 'inspect':
        result = inventory(args.path)
    elif args.command == 'merge':
        result = merge(args.sources, args.output)
    else:
        export(args.path, args.output)
        result = dict(exported=args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
