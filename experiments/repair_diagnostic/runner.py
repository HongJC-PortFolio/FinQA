"""GPU Runner of the repair diagnostic: C0 (70) + R0/R1/R2 (60 each) + CTRL (10) = 260 runs, one LLM call each.

Separate from experiments/agent_runner.py (whose conditions and Agent table are fixed and not modified);
it reuses that Runner's storage format and helpers unchanged:
  runner_storage.save / load / writer / read_store / digest   checksummed per-run JSON, writer lock
  agent_runner.provenance / Runtime / now                      code hash, seeds, gc_cuda, GPU monitor
  prompt_experiment.SharedEngine / RUNTIME_SHARD / FIXED_SETTINGS   one model load per runtime, shards

Store layout: <root>/<shard>/ is one runner_storage store written by one Python process (Colab runtime).
A new runtime writes a new shard holding only keys no earlier shard completed (the engine metadata of a
reloaded model differs in XGrammar compile time). All shards must agree on everything else.
The store universe is 70 qids x 5 conditions; only the 260 design keys are ever scheduled or accepted.

Per run (identity (qid, condition, 1)); the LLM budget is 1 call:
  C0    A1 messages -> read_evidence(all original IDs) -> 1 call ('plan_response') -> parse -> execute_plan
        -> check_inputs (recorded only; no repair). Final result = executed candidate.
  R*/CTRL  same messages + read_evidence -> pre-generated initial response appended as the assistant turn
        (no call) -> parse -> execute_plan -> check_inputs -> forced single repair via request_repair with
        B5's contract/grammar and the neutral diagnostic prompt (feedback.py) -> parse -> kind rule ->
        execute_plan -> check_inputs. Final result per B5 policy: re-check 'failed' -> failed
        (repair_validation_failed); the executed candidate is kept separately in the record.
Measurement scope: run.metrics cover the whole run inside this process (setup tools included). The setup
(read/execute/check of the pre-generated plan) and the repair call are also recorded separately
(diagnostic.setup, the history 'repair_cost' event). Generating the synthetic plans and the R1/R2 notes
happened offline (data_v1) and is not part of any measured cost.
"""

from dataclasses import asdict
import random
import time
from pathlib import Path
from types import SimpleNamespace
import uuid

from agents.harness import finish
from agents.llm_engine import GENERATION_SETTINGS, MAX_LLM_CALLS, MAX_TOOL_CALLS
from agents.model_loader import MODEL_ID
from agents.plan_once import complete, execute_node, parse_response, PlanWork
from agents.verification import request_repair, validate_work
from langsmith import tracing_context

from experiments.agent_runner import Runtime, now, provenance
from experiments.prompt_experiment import FIXED_SETTINGS, RUNTIME_SHARD, SHARD_PREFIX, SharedEngine
from experiments.runner_storage import digest, key, read_store, save, writer, _strip_ephemeral_compile_seconds
from . import data as D
from . import feedback as F

CONDITIONS = ('C0', 'R0', 'R1', 'R2', 'CTRL')
MODEL_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
FORMATS = dict(C0=F.INITIAL_FORMAT, R0='planned_or_insufficient_response_arity',
               R1='planned_or_insufficient_response_arity', R2='planned_or_insufficient_response_arity',
               CTRL='planned_or_insufficient_response_arity')
SETTINGS = dict(FIXED_SETTINGS, conditions=list(CONDITIONS), llm_limit=1, experiment='repair_diagnostic',
                prompt_variant=F.PROMPT_VARIANT, verification_variant=F.VERIFICATION_VARIANT)
__all__ = ['run', 'status', 'design_keys', 'completed', 'SharedEngine', 'RUNTIME_SHARD']


def design_keys(manifest):
    return [(q, c, 1) for c in CONDITIONS for q in manifest['design'][c]]


def common_for(data_manifest, data_dir, *, revision, code, metadata, environment):
    return dict(
        settings=dict(SETTINGS, revision=revision, repetitions=[1]),
        dataset=dict(qids=data_manifest['design']['C0'], sha256=data_manifest['dataset_sha256'],
                     manifest_sha256=D.manifest_sha256(data_dir), inputs_sha256=data_manifest['files'][D.INPUTS]['sha256'],
                     design=data_manifest['design'], count=len(data_manifest['design']['C0'])),
        code=code, engine=metadata,
        software={k: environment[k] for k in ('python', 'packages', 'cuda')},
        hardware=dict(cuda_available=environment['cuda_available'],
                      gpu_models_drivers=[row.split(',')[2:4] for row in (environment.get('gpu_inventory') or '').splitlines()]),
        loading=dict(load_in_4bit=True, quant_type='nf4', compute_dtype='float16', double_quant=True,
                     device_map='auto', eval_mode=True),
        limits=dict(llm_calls=1, tool_calls=MAX_TOOL_CALLS, repair_count=1, agent_default_llm_calls=MAX_LLM_CALLS),
        prompts=F.definition(), formats=FORMATS,
        measurement=dict(latency_unit='seconds', memory_unit='MB (10^6 bytes)', peak='nvidia-smi sampled device memory',
                         torch_peak_reset='per run', scope='run.metrics: whole run in this process; '
                         'diagnostic.setup: before the repair call; repair_cost event: repair call to end; '
                         'synthetic plan / oracle note construction: offline, not measured'))


def check_engine(metadata, revision):
    if metadata.get('model_id') != MODEL_ID or metadata.get('generation') != GENERATION_SETTINGS:
        raise ValueError('engine violates common model/generation settings')
    if revision != MODEL_REVISION or metadata.get('requested_revision') != revision:
        raise ValueError(f'diagnostic requires the pinned revision {MODEL_REVISION}')
    if metadata.get('model_revision') != MODEL_REVISION or metadata.get('tokenizer_revision') != MODEL_REVISION:
        raise ValueError('resolved model/tokenizer revision differs from the pinned revision')
    if not metadata.get('constrained_decoding') or metadata.get('constrained_repair') is not True:
        raise ValueError('constrained decoding and constrained repair must both be enabled (no fallback)')
    schemas = (metadata.get('constrained_decoding_info') or {}).get('schemas')
    if not schemas or not set(FORMATS.values()) <= set(schemas):
        raise ValueError(f'engine grammar set lacks {sorted(set(FORMATS.values()) - set(schemas or []))}')


# ---------------------------------------------------------------- one run

def run_initial(item, engine, monitor, clock=time.perf_counter):
    """C0: one initial-plan call on the shared context; check_inputs recorded, no repair."""
    started = clock()
    session = None
    monitor.start()
    diagnostic = dict(condition='C0', expected_format=FORMATS['C0'])
    try:
        with tracing_context(enabled=False):
            session = F.new_session(item, engine, clock)
            session.llm_limit = 1
            work = PlanWork(record_initial=True, verification_variant=F.VERIFICATION_VARIANT)
            state = {'session': session, 'work': work}
            setup_end = clock()
            raw = session.call_llm(response_format=FORMATS['C0'])
            diagnostic.update(setup=dict(elapsed=setup_end - started, tool_calls=session.tool_calls), parsed=False,
                              initial_response=None, execution_status=None, initial_status=None,
                              initial_issue_codes=None, initial_answer=None)
            if raw is not None:
                work.response = parse_response(session, raw)
            if work.response is not None:
                diagnostic.update(parsed=True, initial_response=work.response.model_dump())
                execute_node(state)
                if session.result is None:
                    checked = validate_work(state)
                    diagnostic.update(execution_status=work.execution.status if work.execution is not None else None,
                                      initial_answer=work.candidate.model_dump())
                    if checked is not None:
                        diagnostic.update(initial_status=checked[0],
                                          initial_issue_codes=[i['code'] for i in checked[1]['issues']])
                        complete(state)
    except Exception as exc:        # recorded, like run_plan_once; never retried
        if session is None:
            raise
        session.record(dict(event='system_error', code='harness_exception', message=str(exc)))
        session.fail('harness_exception')
    diagnostic['failure'] = session.reason if session.result is None or session.result.status == 'failed' else None
    return finish(session, monitor, started), diagnostic


def run_repair(item, condition, engine, monitor, clock=time.perf_counter):
    """R0/R1/R2/CTRL: pre-generated initial response, one forced repair call (B5 contract, neutral prompt)."""
    started = clock()
    session = None
    monitor.start()
    diagnostic = dict(condition=condition, expected_format=FORMATS[condition],
                      diagnostic_block=F.diagnostic_block(item, condition))
    try:
        with tracing_context(enabled=False):
            state, (status, report) = F.build_context(item, engine=engine, clock=clock)
            session, work = state['session'], state['work']
            session.llm_limit = 1
            diagnostic.update(initial_status=status, initial_issue_codes=[i['code'] for i in report['issues']],
                              would_repair_in_m=status == 'failed',
                              initial_execution_status=work.execution.status if work.execution is not None else None,
                              initial_answer=work.candidate.model_dump(),
                              setup=dict(elapsed=clock() - started, tool_calls=session.tool_calls,
                                         tool_latency=session.tool_latency, validation_latency=session.validation_latency))
            request = F.repair_request(state, item, condition)
            raw = request_repair(session, report, **request)
            if raw is None:
                diagnostic['outcome'] = dict(parsed=False, kind=None, response=None, execution_status=None,
                                             revalidation=None, revalidation_issue_codes=None, candidate=None,
                                             failure=session.reason)
            else:
                outcome = F.post_repair(state, raw)
                diagnostic['outcome'] = outcome
                F.accept(state, outcome)
    except Exception as exc:
        if session is None:
            raise
        session.record(dict(event='system_error', code='harness_exception', message=str(exc)))
        session.fail('harness_exception')
        diagnostic.setdefault('outcome', dict(parsed=None, kind=None, response=None, execution_status=None,
                                              revalidation=None, revalidation_issue_codes=None, candidate=None,
                                              failure='harness_exception'))
    return finish(session, monitor, started), diagnostic


def integrity(run, diagnostic):
    """Per-run checks: exactly one model call, constrained with the expected grammar, callbacks consistent."""
    calls = [e for e in run['history'] if e.get('event') == 'llm']
    formats = [e.get('constrained_format') for e in calls]
    return dict(llm_events=len(calls), llm_calls=run['metrics']['llm_calls'],
                one_call=len(calls) == 1 and run['metrics']['llm_calls'] == 1,
                constrained_format_ok=formats == [diagnostic['expected_format']],
                callbacks_match=run['callback_counts'].get('matches_engine_and_tools') is True,
                calls_complete=run['coverage'].get('calls_complete') is True)


# ---------------------------------------------------------------- stores

def shards(root):
    root = Path(root)
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(SHARD_PREFIX)) if root.exists() else []


def check_store(manifest, data_manifest, code=None):
    common = manifest['common']
    if common['settings'].get('experiment') != 'repair_diagnostic':
        raise ValueError('not a repair-diagnostic store')
    for name, value in SETTINGS.items():
        if common['settings'].get(name) != value:
            raise ValueError(f'store setting {name}={common["settings"].get(name)!r} differs')
    if common['dataset']['sha256'] != data_manifest['dataset_sha256'] or common['dataset']['design'] != data_manifest['design']:
        raise ValueError('store dataset/design differs from the frozen data')
    if common['prompts'] != F.definition() or common['formats'] != FORMATS:
        raise ValueError('store prompt definition or grammar formats differ from the current code')
    if code is not None and common['code'] != code:
        raise ValueError(f'store was produced by different code {common["code"]}')


def completed(root, data_manifest, *, exclude=None, code=None):
    """Design keys stored by all shards except `exclude`. Duplicates, foreign keys, corruption are errors."""
    done, owners, reference = {}, {}, None
    allowed = set(design_keys(data_manifest))
    for shard in shards(root):
        if exclude is not None and shard.name == exclude:
            continue
        manifest, _, records = read_store(shard)       # checksums, locks, temp files, identity
        check_store(manifest, data_manifest, code)
        normalized, _ = _strip_ephemeral_compile_seconds(manifest['common'])
        if reference is not None and normalized != reference:
            raise ValueError(f'{shard.name}: settings/model/software differ from earlier shards')
        reference = normalized
        for identity, record in records.items():
            if identity not in allowed:
                raise ValueError(f'{shard.name}: key outside the 260-run design {identity}')
            if identity in done:
                raise ValueError(f'duplicate execution {identity} in {owners[identity]} and {shard.name}')
            done[identity], owners[identity] = record, shard.name
    return done


def run(root, *, engine_factory, revision=MODEL_REVISION, data_dir=D.DATA_DIR, select=None, resume=False,
        runtime=None, provenance_factory=provenance, shard=None, require_t4=True, clock=time.perf_counter):
    """Run the design keys not yet stored under root (all of them, or `select`: an iterable of keys)."""
    items, data_manifest = D.load_inputs(data_dir)
    lookup = {i.qid: i for i in items}
    allowed = design_keys(data_manifest)
    wanted = allowed if select is None else [tuple(k) for k in select]
    if not set(wanted) <= set(allowed):
        raise ValueError(f'selected keys outside the design: {sorted(set(wanted) - set(allowed))[:5]}')
    code = provenance_factory()
    code_id = {k: code[k] for k in ('commit', 'source_sha256')}
    shard = shard or RUNTIME_SHARD
    prior = completed(root, data_manifest, exclude=shard, code=code_id)
    if prior and not resume:
        raise FileExistsError('earlier results exist under this root; set resume=True to continue')
    output = Path(root) / shard
    with writer(output) as store:
        existing = None
        if (store / 'manifest.json').exists():
            existing = read_store(store, locked=True)
            check_store(existing[0], data_manifest, code_id)
        elif any(p.name != '.writer.lock' for p in store.iterdir()):
            raise ValueError('nonempty shard without a valid manifest')
        done = set(prior) | (set(existing[2]) if existing else set())
        remaining = [k for k in wanted if k not in done]
        if not remaining:
            return dict(shard=shard, selected=len(wanted), executed=0, skipped=len(wanted))
        rng = random.Random(SETTINGS['seed'])
        order = list(allowed)
        rng.shuffle(order)                              # one fixed random order of all 260 keys
        position = {k: n for n, k in enumerate(order)}
        schedule = sorted(remaining, key=position.__getitem__)
        runtime = runtime or Runtime()
        config = SimpleNamespace(**SETTINGS)
        runtime.seed(SETTINGS['seed'])
        engine = engine_factory(revision=revision, local_files_only=False, constrained_decoding=True,
                                constrained_repair=True)
        metadata = engine.metadata()
        check_engine(metadata, revision)
        environment = runtime.environment()
        if require_t4 and (not environment['cuda_available'] or 'T4' not in (environment.get('gpu_inventory') or '')):
            raise ValueError('the diagnostic runs on a reported T4 CUDA GPU')
        common = common_for(data_manifest, data_dir, revision=revision, code=code_id, metadata=metadata,
                            environment=environment)
        fingerprint = digest(common)
        if existing and existing[0]['common'] != common:
            raise ValueError('resume model/software/settings mismatch in this shard')
        if not existing:
            (store / 'runs').mkdir()
            (store / 'sessions').mkdir()
            save(store / 'manifest.json', dict(format_version=1, common=common, fingerprint=fingerprint))
        session_id = str(uuid.uuid4())
        save(store / 'sessions' / f'{session_id}.json', dict(
            session_id=session_id, fingerprint=fingerprint, started_at=now(), code=code, environment=environment,
            engine=metadata, schedule=[dict(qid=q, condition=c, repetition=r) for q, c, r in schedule],
            data_dir=str(Path(data_dir).resolve())))
        warmup = []
        for _ in range(SETTINGS['warmup_calls']):           # excluded from every result
            generated = engine.generate([{'role': 'user', 'content': SETTINGS['warmup_prompt']}])
            warmup.append(asdict(generated))
            if generated.error:
                save(store / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=True))
                raise RuntimeError('warmup failed; no run executed')
        save(store / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=False))
        executed = 0
        for identity in schedule:
            qid, condition, repetition = identity
            runtime.prepare(config)
            execution_seed = int(digest([SETTINGS['seed'], *identity])[:8], 16)
            runtime.seed(execution_seed)
            monitor = runtime.monitor(config)
            if condition == 'C0':
                outcome, diagnostic = run_initial(lookup[qid], engine, monitor, clock)
            else:
                outcome, diagnostic = run_repair(lookup[qid], condition, engine, monitor, clock)
            if outcome.qid != qid:
                raise ValueError('run returned a different qid')
            result = outcome.to_dict()
            diagnostic['integrity'] = integrity(result, diagnostic)
            record = dict(qid=qid, condition=condition, repetition=repetition, session_id=session_id,
                          fingerprint=fingerprint, completed_at=now(), execution_seed=execution_seed,
                          git_commit=code_id['commit'], data_sha256=data_manifest['dataset_sha256'],
                          run=result, diagnostic=diagnostic)
            save(store / 'runs' / f'{digest(list(identity))}.json', record)
            del outcome, result, record
            executed += 1
        return dict(shard=shard, session_id=session_id, selected=len(wanted), executed=executed,
                    skipped=len(wanted) - executed)


def status(root, data_dir=D.DATA_DIR):
    """Completion and integrity across shards (no evaluation data)."""
    _, data_manifest = D.load_inputs(data_dir)
    allowed = design_keys(data_manifest)
    done = completed(root, data_manifest)
    by_condition = {c: dict(expected=len(data_manifest['design'][c]),
                            completed=sum(1 for k in done if k[1] == c)) for c in CONDITIONS}
    bad = [list(k) for k, r in sorted(done.items())
           if not all(r['diagnostic']['integrity'][n] for n in ('one_call', 'constrained_format_ok', 'callbacks_match'))]
    return dict(expected=len(allowed), completed=len(done), missing=[list(k) for k in allowed if k not in done],
                by_condition=by_condition, shards=[s.name for s in shards(root)], integrity_failures=bad)
