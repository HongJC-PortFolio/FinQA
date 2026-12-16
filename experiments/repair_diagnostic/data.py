"""Frozen synthetic data of the repair diagnostic (generated once from synthetic.SEED, then only verified).

    data_v1/inputs.jsonl      model-facing: qid, QuestionInput, pre-generated initial response, R1/R2 lines
    data_v1/evaluation.jsonl  evaluation only: group, template, layout, reference response, expected answer,
                              injected-error metadata (the Runner never opens this file)
    data_v1/manifest.json     seed, dataset SHA-256 (synthetic.dataset_sha256), per-file SHA-256, counts,
                              qid lists per condition

File hashes are taken over LF-normalized bytes so a Windows checkout and a Colab clone hash identically.
Items are never edited after results are seen: a mismatch is an error, not something to repair here.
"""

import hashlib
import json
from pathlib import Path

from . import synthetic as S

DATA_DIR = Path(__file__).resolve().parent / 'data_v1'
INPUTS, EVALUATION, MANIFEST = 'inputs.jsonl', 'evaluation.jsonl', 'manifest.json'
DATASET_SHA256 = '3355e8f4ab6f2a2c206d92e3e965ccf2cd53e0bd5d9ac41c832856eccadf4f38'   # Phase 1, frozen
MODEL_FIELDS = ('qid', 'question', 'initial_response', 'oracle_r1', 'oracle_r2')
EVALUATION_FIELDS = ('qid', 'group', 'template', 'multi_step', 'layout', 'reference_response', 'expected', 'error')
DESIGN_COUNTS = dict(C0=70, R0=60, R1=60, R2=60, CTRL=10)


class ModelItem:
    """Model-facing part of one item; what feedback.build_context / diagnostic_block need."""
    __slots__ = MODEL_FIELDS

    def __init__(self, **values):
        for name in MODEL_FIELDS:
            setattr(self, name, values[name])


def _line(value):
    # Insertion order is kept: the initial response text sent to the model keeps the generator's key order.
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def file_sha256(data):
    return hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()


def render(items):
    """Exact bytes of inputs/evaluation files and the manifest for a generated dataset."""
    inputs = ''.join(_line({k: getattr(i, k) for k in MODEL_FIELDS}) + '\n' for i in items).encode('utf-8')
    evaluation = ''.join(_line({k: getattr(i, k) for k in EVALUATION_FIELDS}) + '\n' for i in items).encode('utf-8')
    errors = [i.qid for i in items if i.group != 'control']
    controls = [i.qid for i in items if i.group == 'control']
    manifest = dict(
        name='repair_diagnostic', version=1, seed=S.SEED, generator='experiments/repair_diagnostic/synthetic.py',
        dataset_sha256=S.dataset_sha256(items), items=len(items), error_items=len(errors), control_items=len(controls),
        files={INPUTS: dict(sha256=file_sha256(inputs), lines=len(items), role='model-facing'),
               EVALUATION: dict(sha256=file_sha256(evaluation), lines=len(items), role='evaluation-only')},
        line_endings='LF-normalized before hashing',
        design=dict(C0=[i.qid for i in items], R0=errors, R1=errors, R2=errors, CTRL=controls))
    return {INPUTS: inputs, EVALUATION: evaluation,
            MANIFEST: (json.dumps(manifest, ensure_ascii=False, indent=1) + '\n').encode('utf-8')}


def write(directory=DATA_DIR):
    """One-time freeze. Refuses to overwrite and refuses a dataset other than the frozen Phase 1 one."""
    directory = Path(directory)
    items = S.build_dataset(S.SEED)
    if S.dataset_sha256(items) != DATASET_SHA256:
        raise ValueError('generated dataset differs from the frozen Phase 1 dataset; stop and report')
    directory.mkdir(parents=True, exist_ok=True)
    files = render(items)
    for name in files:
        if (directory / name).exists():
            raise FileExistsError(directory / name)
    for name, data in files.items():
        with (directory / name).open('xb') as stream:
            stream.write(data)
    return json.loads(files[MANIFEST])


def read_manifest(directory=DATA_DIR):
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST).read_text(encoding='utf-8'))
    if manifest.get('dataset_sha256') != DATASET_SHA256 or manifest.get('seed') != S.SEED:
        raise ValueError('data manifest is not the frozen repair-diagnostic dataset')
    counts = {c: len(q) for c, q in manifest['design'].items()}
    if counts != DESIGN_COUNTS:
        raise ValueError(f'design counts {counts} differ from {DESIGN_COUNTS}')
    return manifest


def _read(directory, name, manifest):
    data = (Path(directory) / name).read_bytes()
    if file_sha256(data) != manifest['files'][name]['sha256']:
        raise ValueError(f'{name}: SHA-256 differs from the manifest; stop (data must not change)')
    rows = [json.loads(line) for line in data.decode('utf-8').splitlines()]
    if len(rows) != manifest['files'][name]['lines'] or [r['qid'] for r in rows] != manifest['design']['C0']:
        raise ValueError(f'{name}: rows/qids differ from the manifest')
    return rows


def manifest_sha256(directory=DATA_DIR):
    return file_sha256((Path(directory) / MANIFEST).read_bytes())


def load_inputs(directory=DATA_DIR):
    """Runner side: model-facing items only (the evaluation file is not opened)."""
    manifest = read_manifest(directory)
    rows = _read(directory, INPUTS, manifest)
    for row in rows:
        if set(row) != set(MODEL_FIELDS):
            raise ValueError(f'{row.get("qid")}: unexpected model-facing fields {sorted(row)}')
    return [ModelItem(**row) for row in rows], manifest


def load_items(directory=DATA_DIR):
    """Analysis side: full DiagnosticItems from both files; dataset SHA must equal the frozen one."""
    manifest = read_manifest(directory)
    inputs, evaluation = _read(directory, INPUTS, manifest), _read(directory, EVALUATION, manifest)
    items = [S.DiagnosticItem(**{name: ({**a, **b})[name] for name in S.DiagnosticItem.__dataclass_fields__})
             for a, b in zip(inputs, evaluation)]
    if S.dataset_sha256(items) != manifest['dataset_sha256']:
        raise ValueError('reassembled dataset SHA-256 differs from the manifest')
    return items, manifest


def verify_regeneration(directory=DATA_DIR, names=(INPUTS, EVALUATION, MANIFEST)):
    """The stored files are byte-identical (LF-normalized) to a fresh generation from the seed.
    The Runner checks only (INPUTS, MANIFEST) so that it never opens the evaluation file."""
    expected = render(S.build_dataset(S.SEED))
    for name in names:
        data = expected[name]
        if file_sha256((Path(directory) / name).read_bytes()) != file_sha256(data):
            raise ValueError(f'{name}: regeneration from the seed differs from the stored file')
    return True
