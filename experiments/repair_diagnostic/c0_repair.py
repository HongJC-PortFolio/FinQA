"""B8 follow-up, experiment A: one B8 (or B9) repair of the model's own stored C0 plans that B8 newly flags.

B9 uses the same targets, inputs and re-checks; only its repair instruction adds REPRESENTATION_GUIDANCE
(agents/verification_variants.py). compare() pairs a B8 store and a B9 store per qid.

Independent diagnostic, not an M result. Inputs are the stored C0 runs of the repair diagnostic
(runner.py store, read only, checksums verified) and the frozen model-facing data.

Per C0 run (CPU, no model): the exact stored C0 output text is put back as the assistant turn after the
same A1 messages + read_evidence(all original IDs) that C0 saw, then parse -> execute_plan (Python, fresh
execution; nothing stored is trusted as an execution record) -> check_inputs twice: B5 options and
B8 options. Targets ("new"): B5 did not fail, B8 fails with scale_conversion_missing, i.e. runs that
become repair targets only because of B8. Runs B5 already failed and B8 only adds the scale issue to
("added") are listed but run only when include_added=True.

GPU run per target: exactly one repair call through the existing request_repair with B8's repair setup
(= B5: b3_repair_prompt, PlannedOrInsufficientResponse, 'planned_or_insufficient_response_arity'), then
parse -> kind rule -> execute_plan -> check_inputs (B8) -> B5 acceptance policy. No initial-plan call.
Store: <root>/<shard>/ (runner_storage format), condition 'C0R', repetition 1.
"""

import csv
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from langsmith import tracing_context

from agents.harness import finish
from agents.verification import request_repair
from agents.tools.scale_check import _power_of_thousand
from agents.verification_variants import (REPRESENTATION_GUIDANCE, check_options, repair_setup,
                                          verification_definition)
from experiments.agent_runner import Runtime, now, provenance
from experiments.runner_storage import digest, read_store, save, writer, _strip_ephemeral_compile_seconds
from . import data as D
from . import feedback as F
from . import runner as R
from . import scoring as SC
from agents.tools.scale_check import CODE as SCALE_CODE

VARIANT = 'B8'                  # selection criterion (B5 vs B8) and the default repair variant
VARIANTS = ('B8', 'B9')         # B9 = B8 + representation supplement in the repair instruction only
CONDITION = 'C0R'


def settings(variant=VARIANT):
    if variant not in VARIANTS:
        raise ValueError(f'unknown C0-repair variant {variant!r}')
    return dict(R.SETTINGS, conditions=[CONDITION], experiment='repair_diagnostic_c0_repair',
                verification_variant=variant)


SETTINGS = settings()


def c0_output(record):
    """The exact text the model returned in the stored C0 run (None when it returned nothing)."""
    calls = [e for e in record['run']['history'] if e.get('event') == 'llm']
    if len(calls) != 1:
        raise ValueError(f"{record['qid']}: C0 run has {len(calls)} model calls")
    return calls[0].get('raw_response')


def _codes(report):
    return sorted({i['code'] for i in report['issues'] if i['status'] == 'error'})


def recheck(item, record):
    """B5 and B8 checks of one stored C0 output (CPU). None when the output did not parse."""
    raw = c0_output(record)
    if raw is None or not record['diagnostic'].get('parsed'):
        return None
    results = {}
    for variant in ('B5', VARIANT):
        state, (status, report) = F.build_context(item, raw=raw, options=check_options(variant))
        if state['work'].response.model_dump() != record['diagnostic']['initial_response']:
            raise ValueError(f'{item.qid}: stored C0 output re-parses differently')
        results[variant] = dict(status=status, codes=_codes(report),
                                scale=[i for i in report['issues'] if i['code'] == SCALE_CODE])
    if results['B5']['status'] != record['diagnostic']['initial_status']:
        raise ValueError(f"{item.qid}: B5 re-check {results['B5']['status']} differs from the stored "
                         f"{record['diagnostic']['initial_status']}")
    b5, b8 = results['B5'], results[VARIANT]
    group = ('new' if b5['status'] != 'failed' and b8['status'] == 'failed' and b8['scale'] else
             'added' if b5['status'] == 'failed' and b8['scale'] else None)
    return dict(qid=item.qid, b5_status=b5['status'], b8_status=b8['status'], b5_codes=b5['codes'],
                b8_codes=b8['codes'], scale_issue=b8['scale'][0] if b8['scale'] else None, group=group)


def c0_records(c0_root, data_manifest):
    records = R.completed(c0_root, data_manifest)
    return {qid: r for (qid, condition, _), r in records.items() if condition == 'C0'}


def targets(c0_root, data_dir=D.DATA_DIR, *, include_added=False):
    """(rechecks of all C0 runs, selected qids). Model-facing data only."""
    items, manifest = D.load_inputs(data_dir)
    lookup = {i.qid: i for i in items}
    c0 = c0_records(c0_root, manifest)
    if set(c0) != set(manifest['design']['C0']):
        raise ValueError(f'C0 store holds {len(c0)} of {len(manifest["design"]["C0"])} runs')
    checks = {q: recheck(lookup[q], c0[q]) for q in sorted(c0)}
    wanted = ('new', 'added') if include_added else ('new',)
    return checks, [q for q, c in checks.items() if c is not None and c['group'] in wanted]


def repair_messages(item, raw, variant=VARIANT):
    """CPU preview: the exact model input of the one repair call for this stored C0 output."""
    state, (_, report) = F.build_context(item, raw=raw, options=check_options(variant))
    session, work = state['session'], state['work']
    setup = repair_setup(variant, type(work.response))
    prompt = setup['prompt_builder'](session, report, work.response.model_dump(),
                                     setup['contract'].model_json_schema(), None)
    return session.messages + [{'role': 'user', 'content': prompt}]


def prompt_diff(c0_root, data_dir=D.DATA_DIR, b8_root=None):
    """Per B8 target: B9's repair input equals B8's except REPRESENTATION_GUIDANCE inserted once.
    With b8_root: the recomputed B8 input also equals the input the stored B8 run actually sent."""
    items, manifest = D.load_inputs(data_dir)
    lookup = {i.qid: i for i in items}
    _, selected = targets(c0_root, data_dir)
    c0 = c0_records(c0_root, manifest)
    stored = stored_b8(b8_root) if b8_root is not None else {}
    out = []
    for qid in selected:
        raw = c0_output(c0[qid])
        b8, b9 = repair_messages(lookup[qid], raw, 'B8'), repair_messages(lookup[qid], raw, 'B9')
        last8, last9 = b8[-1]['content'], b9[-1]['content']
        row = dict(qid=qid, same_prefix=b8[:-1] == b9[:-1],
                   only_supplement_added=last9.count(REPRESENTATION_GUIDANCE) == 1
                   and last9.replace(REPRESENTATION_GUIDANCE, '', 1) == last8)
        if b8_root is not None:
            row['stored_b8_input_reproduced'] = qid in stored and stored[qid]['run']['messages'][:len(b8)] == b8
        out.append(row)
    return out


def run_one(item, raw, engine, monitor, clock=time.perf_counter, variant=VARIANT):
    started = clock()
    session = None
    monitor.start()
    diagnostic = dict(condition=CONDITION, variant=variant, expected_format=R.FORMATS['R0'])
    try:
        with tracing_context(enabled=False):
            state, (status, report) = F.build_context(item, engine=engine, clock=clock, raw=raw,
                                                      options=check_options(variant))
            session, work = state['session'], state['work']
            session.llm_limit = 1
            diagnostic.update(initial_status=status, initial_issue_codes=[i['code'] for i in report['issues']],
                              initial_response=work.response.model_dump(), initial_answer=work.candidate.model_dump(),
                              setup=dict(elapsed=clock() - started, tool_calls=session.tool_calls))
            setup = repair_setup(variant, type(work.response))
            raw_repair = request_repair(session, report, target=work.response.model_dump(),
                                        response_schema=setup['contract'].model_json_schema(), llm_needed=1,
                                        tools_needed=2, response_format=setup['response_format'],
                                        prompt_builder=setup['prompt_builder'])
            if raw_repair is None:
                diagnostic['outcome'] = dict(parsed=False, kind=None, response=None, execution_status=None,
                                             revalidation=None, revalidation_issue_codes=None, candidate=None,
                                             failure=session.reason)
            else:
                outcome = F.post_repair(state, raw_repair)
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


def _check_store(manifest, common_static):
    common = manifest['common']
    for name in common_static:
        if common.get(name) != common_static[name]:
            raise ValueError(f'store {name} differs from the current setup')


def completed(root, common_static=None, exclude=None):
    done, reference = {}, None
    for shard in R.shards(root):
        if exclude is not None and shard.name == exclude:
            continue
        manifest, _, records = read_store(shard)
        if common_static is not None:
            _check_store(manifest, common_static)
        normalized, _ = _strip_ephemeral_compile_seconds(manifest['common'])
        if reference is not None and normalized != reference:
            raise ValueError(f'{shard.name}: settings/model/software differ from earlier shards')
        reference = normalized
        for identity, record in records.items():
            if identity in done:
                raise ValueError(f'duplicate execution {identity}')
            done[identity] = record
    return done


def execute(root, static, wanted, job, *, run_settings, measurement, engine_factory, revision, resume, runtime,
            provenance_factory, shard, require_t4, data_sha256):
    """Shared store/run loop (runner_storage format) for the follow-up diagnostics.

    static: the setup a resumed store must match exactly. wanted: identities (qid, condition, 1).
    job(identity, engine, monitor) -> (AgentRun, diagnostic dict) makes exactly the one model call.
    """
    code = provenance_factory()
    code_id = {k: code[k] for k in ('commit', 'source_sha256')}
    shard = shard or R.RUNTIME_SHARD
    prior = completed(root, static, exclude=shard)
    if prior and not resume:
        raise FileExistsError('earlier results exist under this root; set resume=True to continue')
    if all(k in prior for k in wanted) and not (Path(root) / shard).exists():   # nothing to do: no empty shard
        return dict(shard=shard, selected=len(wanted), executed=0, skipped=len(wanted))
    with writer(Path(root) / shard) as store:
        existing = None
        if (store / 'manifest.json').exists():
            existing = read_store(store, locked=True)
            _check_store(existing[0], static)
        elif any(p.name != '.writer.lock' for p in store.iterdir()):
            raise ValueError('nonempty shard without a valid manifest')
        done = set(prior) | (set(existing[2]) if existing else set())
        remaining = [k for k in wanted if k not in done]
        if not remaining:
            return dict(shard=shard, selected=len(wanted), executed=0, skipped=len(wanted))
        runtime = runtime or Runtime()
        config = SimpleNamespace(**run_settings)
        runtime.seed(run_settings['seed'])
        engine = engine_factory(revision=revision, local_files_only=False, constrained_decoding=True,
                                constrained_repair=True)
        metadata = engine.metadata()
        R.check_engine(metadata, revision)
        environment = runtime.environment()
        if require_t4 and (not environment['cuda_available'] or 'T4' not in (environment.get('gpu_inventory') or '')):
            raise ValueError('the diagnostic runs on a reported T4 CUDA GPU')
        common = dict(static, code=code_id, engine=metadata,
                      software={k: environment[k] for k in ('python', 'packages', 'cuda')},
                      hardware=dict(cuda_available=environment['cuda_available']), measurement=measurement)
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
            engine=metadata, schedule=[dict(qid=q, condition=c, repetition=r) for q, c, r in remaining]))
        warmup = []
        for _ in range(run_settings['warmup_calls']):
            generated = engine.generate([{'role': 'user', 'content': run_settings['warmup_prompt']}])
            warmup.append(asdict(generated))
            if generated.error:
                save(store / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=True))
                raise RuntimeError('warmup failed; no run executed')
        save(store / f'warmup-{session_id}.json', dict(session_id=session_id, calls=warmup, failed=False))
        executed = 0
        for identity in remaining:
            qid, condition, repetition = identity
            runtime.prepare(config)
            execution_seed = int(digest([run_settings['seed'], *identity])[:8], 16)
            runtime.seed(execution_seed)
            outcome, diagnostic = job(identity, engine, runtime.monitor(config))
            if outcome.qid != qid:
                raise ValueError('run returned a different qid')
            result = outcome.to_dict()
            diagnostic['integrity'] = R.integrity(result, diagnostic)
            save(store / 'runs' / f'{digest(list(identity))}.json', dict(
                qid=qid, condition=condition, repetition=repetition, session_id=session_id, fingerprint=fingerprint,
                completed_at=now(), execution_seed=execution_seed, git_commit=code_id['commit'],
                data_sha256=data_sha256, run=result, diagnostic=diagnostic))
            executed += 1
        return dict(shard=shard, session_id=session_id, selected=len(wanted), executed=executed,
                    skipped=len(wanted) - executed)


def stored_b8(b8_root):
    """qid -> stored B8 C0-repair record (read only), for B9's correspondence check."""
    return {qid: r for (qid, _, _), r in completed(b8_root).items()
            if r['diagnostic'].get('variant', VARIANT) == VARIANT}


def run(root, c0_root, *, engine_factory, revision=R.MODEL_REVISION, data_dir=D.DATA_DIR, include_added=False,
        resume=False, runtime=None, provenance_factory=provenance, shard=None, require_t4=True,
        clock=time.perf_counter, limit=None, variant=VARIANT, b8_root=None):
    """Repair every selected C0 target not yet stored under root. limit: first N targets (smoke).

    Targets are always B8's selection (B5 not failed, B8 failed with the scale issue). variant='B9' runs the
    same targets with B9's repair instruction; with b8_root, the stored B8 targets and initial re-checks must
    match exactly before anything runs.
    """
    items, data_manifest = D.load_inputs(data_dir)
    lookup = {i.qid: i for i in items}
    checks, selected = targets(c0_root, data_dir, include_added=include_added)
    if b8_root is not None:
        b8 = stored_b8(b8_root)
        if sorted(b8) != sorted(selected):
            raise ValueError(f'stored B8 targets {sorted(b8)} differ from the current selection {selected}')
        for qid, record in b8.items():
            if record['diagnostic']['c0_recheck'] != checks[qid]:
                raise ValueError(f'{qid}: stored B8 initial re-check differs from the current one')
    c0 = c0_records(c0_root, data_manifest)
    run_settings = settings(variant)
    static = dict(settings=dict(run_settings, revision=revision, repetitions=[1], include_added=include_added),
                  dataset=dict(qids=data_manifest['design']['C0'], sha256=data_manifest['dataset_sha256'],
                               inputs_sha256=data_manifest['files'][D.INPUTS]['sha256'], count=len(items)),
                  c0=dict(fingerprints=sorted({r['fingerprint'] for r in c0.values()}), targets=selected,
                          rechecks_sha256=digest(checks)),
                  verification=verification_definition(variant), formats=dict(C0R=R.FORMATS['R0']))
    wanted = [(q, CONDITION, 1) for q in (selected if limit is None else selected[:limit])]

    def job(identity, engine, monitor):
        qid = identity[0]
        outcome, diagnostic = run_one(lookup[qid], c0_output(c0[qid]), engine, monitor, clock, variant)
        diagnostic.update(c0_recheck=checks[qid], c0_fingerprint=c0[qid]['fingerprint'])
        return outcome, diagnostic

    report = execute(root, static, wanted, job, run_settings=run_settings, engine_factory=engine_factory,
                     measurement=dict(scope='whole run in this process; setup = before the repair call; '
                                            'repair_cost event = repair call to end; C0 generation not included'),
                     revision=revision, resume=resume, runtime=runtime, provenance_factory=provenance_factory,
                     shard=shard, require_t4=require_t4, data_sha256=data_manifest['dataset_sha256'])
    return dict(report, targets=len(selected))


# ---------------------------------------------------------------- analysis (CPU; evaluation file)

def _error_codes(run):
    """(initial, after-repair) error codes (status 'error') from the recorded automatic validations."""
    checks = [e for e in run['history'] if e.get('event') == 'automatic_validation']
    codes = [sorted({i['code'] for i in c['report']['issues'] if i['status'] == 'error'}) for c in checks]
    return (codes[0] if codes else []), (codes[1] if len(codes) > 1 else None)


def representation(outcome, run):
    """What the repair actually wrote (not just whether the scale code disappeared)."""
    initial_errors, repair_errors = _error_codes(run)
    response = outcome.get('response') or {}
    steps = ((response.get('plan') or {}).get('steps') or []) if response.get('kind') == 'plan' else []
    conversion = any(s.get('operator') in ('multiply', 'divide') and any(
        o.get('kind') == 'constant' and type(o.get('value')) in (int, float) and _power_of_thousand(o['value'])
        for o in s.get('operands') or []) for s in steps)
    codes = outcome.get('revalidation_issue_codes')
    checked = codes is not None
    return dict(conversion_step=conversion if steps else None,
                value_mismatch=('value_mismatch' in codes) if checked else None,
                document_values_preserved=('value_mismatch' not in codes) if checked else None,
                new_error_codes=sorted(set(repair_errors) - set(initial_errors)) if repair_errors is not None else None)


def rows(root, c0_root, data_dir=D.DATA_DIR):
    items, manifest = D.load_items(data_dir)
    by_qid = {i.qid: i for i in items}
    c0 = c0_records(c0_root, manifest)
    out = []
    for (qid, _, _), record in sorted(completed(root).items()):
        item, d = by_qid[qid], record['diagnostic']
        outcome = d['outcome']
        cand = outcome.get('candidate')
        recheck_codes = outcome.get('revalidation_issue_codes') or []
        prompt = next((m['content'] for m in reversed(record['run']['messages']) if m['role'] == 'user'), '')
        out.append(dict(
            qid=qid, variant=d.get('variant', VARIANT), supplement_in_prompt=REPRESENTATION_GUIDANCE in prompt,
            **representation(outcome, record['run']),
            group=d['c0_recheck']['group'], error_type=item.group, template=item.template,
            multi_step=item.multi_step, layout=item.layout,
            c0_correct=SC.answer_correct(c0[qid]['run']['result'], item.expected),
            b5_status=d['c0_recheck']['b5_status'], b8_status=d['c0_recheck']['b8_status'],
            source_scale=(d['c0_recheck']['scale_issue'] or {}).get('details', {}).get('source_scale'),
            required_scale=(d['c0_recheck']['scale_issue'] or {}).get('details', {}).get('required_scale'),
            parsed=outcome.get('parsed'), repair_kind=outcome.get('kind'),
            repeated_initial=outcome.get('response') == d.get('initial_response'),
            revalidation=outcome.get('revalidation'),
            scale_issue_after_repair=SCALE_CODE in recheck_codes if outcome.get('revalidation') else None,
            candidate_answer_correct=SC.answer_correct(cand, item.expected),
            accepted_answer_correct=SC.answer_correct(record['run']['result'], item.expected),
            unit_status=SC.unit_status(cand, item.expected),
            final_status=record['run']['result']['status'], termination_reason=record['run']['termination_reason'],
            **{'integrity_' + k: v for k, v in d['integrity'].items()},
            input_tokens=record['run']['metrics']['input_tokens'],
            output_tokens=record['run']['metrics']['output_tokens'],
            total_latency=record['run']['metrics']['total_latency'],
            llm_calls=record['run']['metrics']['llm_calls'], peak_vram=record['run']['metrics'].get('peak_vram')))
    return out


def _write(output, tables):
    for name, data in tables.items():
        fields = list(dict.fromkeys(k for row in data for k in row)) or ['group']
        with (output / f'{name}.csv').open('x', encoding='utf-8', newline='') as stream:
            writer_ = csv.DictWriter(stream, fieldnames=fields)
            writer_.writeheader()
            writer_.writerows(data)


def _summary(table, key='group'):
    out = []
    for group in sorted({r[key] for r in table}) + ['ALL']:
        sub = [r for r in table if group == 'ALL' or r[key] == group]
        out.append({key: group, 'n': len(sub), 'c0_correct': sum(r['c0_correct'] for r in sub),
                    'repeated_initial': sum(r['repeated_initial'] for r in sub),
                    'insufficient_switch': sum(r['repair_kind'] == 'insufficient_evidence' for r in sub),
                    'scale_issue_cleared': sum(r['scale_issue_after_repair'] is False for r in sub),
                    'conversion_step': sum(bool(r['conversion_step']) for r in sub),
                    'document_values_preserved': sum(bool(r['document_values_preserved']) for r in sub),
                    'value_mismatch': sum(bool(r['value_mismatch']) for r in sub),
                    'new_error': sum(bool(r['new_error_codes']) for r in sub),
                    'candidate_answer_correct': sum(r['candidate_answer_correct'] for r in sub),
                    'accepted_answer_correct': sum(r['accepted_answer_correct'] for r in sub),
                    'revalidation_failed': sum(r['revalidation'] == 'failed' for r in sub),
                    'one_call': sum(r['integrity_one_call'] for r in sub),
                    'callbacks_match': sum(r['integrity_callbacks_match'] for r in sub),
                    'mean_input_tokens': sum(r['input_tokens'] for r in sub) / len(sub) if sub else None,
                    'mean_output_tokens': sum(r['output_tokens'] for r in sub) / len(sub) if sub else None,
                    'mean_total_latency': sum(r['total_latency'] for r in sub) / len(sub) if sub else None,
                    'max_peak_vram': max((r['peak_vram'] for r in sub if r['peak_vram'] is not None), default=None)})
    return out


def analyze(root, c0_root, output, data_dir=D.DATA_DIR):
    table = rows(root, c0_root, data_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summary = _summary(table)
    _write(output, {'per_run': table, 'summary': summary})
    return dict(output=str(output), runs=len(table), summary=summary)


PAIRED = ('repair_kind', 'repeated_initial', 'conversion_step', 'document_values_preserved', 'value_mismatch',
          'scale_issue_after_repair', 'revalidation', 'candidate_answer_correct', 'accepted_answer_correct')


def compare(b8_root, b9_root, c0_root, output, data_dir=D.DATA_DIR):
    """B8 vs B9 on the same targets: per-variant summary and one paired row per qid (both read only)."""
    tables = {'B8': rows(b8_root, c0_root, data_dir), 'B9': rows(b9_root, c0_root, data_dir)}
    for label, table in tables.items():
        if {r['variant'] for r in table} - {label}:
            raise ValueError(f'{label} root holds runs of another variant')
    b8, b9 = ({r['qid']: r for r in t} for t in tables.values())
    paired = []
    for qid in sorted(set(b8) & set(b9)):
        row = dict(qid=qid, group=b8[qid]['group'], layout=b8[qid]['layout'], template=b8[qid]['template'])
        for name in PAIRED:
            row[f'B8_{name}'], row[f'B9_{name}'] = b8[qid][name], b9[qid][name]
        row['accepted_transition'] = ('C' if b8[qid]['accepted_answer_correct'] else 'W') + '->' + (
            'C' if b9[qid]['accepted_answer_correct'] else 'W')
        paired.append(row)
    summary = _summary(tables['B8'] + tables['B9'], key='variant')
    transitions = {t: sum(r['accepted_transition'] == t for r in paired) for t in ('W->C', 'C->W', 'C->C', 'W->W')}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _write(output, {'per_run': tables['B8'] + tables['B9'], 'summary': summary, 'paired': paired,
                    'transitions': [dict(transitions, compared=len(paired),
                                         only_b8=sorted(set(b8) - set(b9)), only_b9=sorted(set(b9) - set(b8)))]})
    return dict(output=str(output), summary=summary, paired=len(paired), transitions=transitions)