"""Checksummed per-run JSON, exclusive writer lock, explicit merge/export."""

from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
from agents.schemas import AgentResult, ExecutionMetrics


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def key(value):
    return value['qid'], value['condition'], value['repetition']


def save(path, payload):
    """Caller holds directory lock. A leftover temp file is an explicit incomplete write."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('xb') as stream:
        stream.write(encoded(dict(payload=payload, sha256=digest(payload))))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def load(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        if set(value) != {'payload', 'sha256'} or digest(value['payload']) != value['sha256']:
            raise ValueError('checksum mismatch')
        return value['payload']
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise ValueError(f'Corrupt record: {path}: {exc}') from exc


@contextmanager
def writer(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    lock = path / '.writer.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        yield path
    finally:
        lock.unlink()


def universe(manifest):
    common = manifest['common']
    return {(q, c, r) for q in common['dataset']['qids']
            for c in common['settings']['conditions'] for r in common['settings']['repetitions']}


def read_store(path, *, locked=False):
    path = Path(path)
    if not locked and (path / '.writer.lock').exists():
        raise ValueError(f'Active or stale writer lock: {path}')
    leftovers = list(path.rglob('*.tmp'))
    if leftovers:
        raise ValueError(f'Incomplete writes: {leftovers}')
    manifest = load(path / 'manifest.json')
    if manifest['format_version'] != 1 or manifest['fingerprint'] != digest(manifest['common']):
        raise ValueError('invalid manifest')
    sessions = {}
    for file in sorted((path / 'sessions').glob('*.json')):
        session = load(file)
        sid = session['session_id']
        if sid in sessions or file.stem != sid or session['fingerprint'] != manifest['fingerprint']:
            raise ValueError('duplicate or incompatible session')
        sessions[sid] = session
    expected, records = universe(manifest), {}
    warmups = {}
    for file in path.glob('warmup-*.json'):
        value = load(file)
        sid = value['session_id']
        if sid not in sessions or file.name != f'warmup-{sid}.json':
            raise ValueError('orphan warmup record')
        warmups[sid] = value
    for file in sorted((path / 'runs').glob('*.json')):
        record = load(file)
        identity = key(record)
        if identity in records or identity not in expected or file.stem != digest(list(identity)):
            raise ValueError('duplicate, unexpected, or misnamed execution')
        if record['fingerprint'] != manifest['fingerprint'] or record['session_id'] not in sessions:
            raise ValueError('execution has incompatible settings or missing session')
        warmup = warmups.get(record['session_id'])
        if warmup is None or warmup['failed']:
            raise ValueError('execution has no successful warmup record')
        run = record['run']
        if run['qid'] != record['qid'] or not isinstance(run['termination_reason'], str):
            raise ValueError('invalid AgentRun identity/reason')
        AgentResult.model_validate(run['result'])
        ExecutionMetrics.model_validate(run['metrics'])
        for name, cls in (('history', list), ('messages', list), ('coverage', dict),
                          ('memory', dict), ('callback_counts', dict), ('provided_evidence_ids', list)):
            if not isinstance(run[name], cls):
                raise ValueError(f'invalid AgentRun {name}')
        records[identity] = record
    return manifest, sessions, records


def inventory(path):
    manifest, sessions, records = read_store(path)
    missing = sorted(universe(manifest) - records.keys())
    selected = {key(t) for s in sessions.values() for t in s['schedule']}
    return dict(expected=len(universe(manifest)), actual=len(records), missing=[list(k) for k in missing],
                selected_expected=len(selected), selected_missing=[list(k) for k in sorted(selected-records.keys())],
                sessions=list(sessions), fingerprint=manifest['fingerprint'])


def merge(sources, output):
    if not sources:
        raise ValueError('at least one source required')
    manifest = None
    sessions, records, warmups = {}, {}, {}
    for source in sources:
        current, incoming_sessions, incoming = read_store(source)
        if manifest is not None and current['common'] != manifest['common']:
            raise ValueError('incompatible experiment conditions/data/code/model metadata')
        manifest = current
        duplicate = records.keys() & incoming.keys()
        if duplicate:
            raise ValueError(f'duplicate executions: {sorted(duplicate)}')
        for sid, session in incoming_sessions.items():
            if sid in sessions and sessions[sid] != session:
                raise ValueError('conflicting session metadata')
            sessions[sid] = session
        records.update(incoming)
        for file in Path(source).glob('warmup-*.json'):
            value = load(file)
            if file.name in warmups and warmups[file.name] != value:
                raise ValueError('conflicting warmup records')
            warmups[file.name] = value
    with writer(output) as root:
        if any(p.name != '.writer.lock' for p in root.iterdir()):
            raise FileExistsError('merge destination must be empty')
        (root / 'runs').mkdir()
        (root / 'sessions').mkdir()
        save(root / 'manifest.json', manifest)
        for sid, session in sessions.items():
            save(root / 'sessions' / f'{sid}.json', session)
        for identity, record in records.items():
            save(root / 'runs' / f'{digest(list(identity))}.json', record)
        for name, value in warmups.items():
            save(root / name, value)
    return inventory(output)


def export(path, output):
    """Never overwrite exports; canonical per-run records remain authoritative."""
    _, _, records = read_store(path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fields = ['qid', 'condition', 'repetition', 'session_id', 'status', 'answer', 'unit',
              'termination_reason', *ExecutionMetrics.model_fields]
    with (output / 'results.jsonl').open('x', encoding='utf-8') as detail, \
            (output / 'metrics.csv').open('x', encoding='utf-8', newline='') as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=fields)
        csv_writer.writeheader()
        for identity in sorted(records):
            record = records[identity]
            detail.write(encoded(record).decode('utf-8') + '\n')
            run = record['run']
            csv_writer.writerow({**{k: record[k] for k in ('qid', 'condition', 'repetition', 'session_id')},
                **{k: run['result'][k] for k in ('status', 'answer', 'unit')},
                'termination_reason': run['termination_reason'], **run['metrics']})
