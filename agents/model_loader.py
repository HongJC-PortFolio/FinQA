"""Adapted from origin/baseline/p0:b09150e agents/model_loader.py.

Same loading settings; lazy imports and optional revision pinning only.
Calling load_model is an explicit GPU/model-loading action, never import-time.
"""

MODEL_ID = 'Qwen/Qwen2.5-7B-Instruct'


def _sha(value):
    import re
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{40}', value) is None:
        raise ValueError(f'Unverified model/tokenizer revision: {value!r}')
    return value


def _snapshot_revision(filename, revision, *, local_files_only):
    from pathlib import Path
    from transformers.utils.hub import cached_file
    # Prefer an existing snapshot even when normal loading permits downloads.
    try:
        cached = cached_file(MODEL_ID, filename, revision=revision, local_files_only=True)
    except OSError:
        if local_files_only:
            raise
        cached = cached_file(MODEL_ID, filename, revision=revision, local_files_only=False)
    if cached is None:
        raise ValueError(f'Cannot resolve cached snapshot for {filename}')
    path = Path(cached)  # Do not resolve symlinks: their targets are content-addressed blobs.
    if not path.is_file() or path.parent.parent.name != 'snapshots':
        raise ValueError(f'Not a verified snapshot file: {cached}')
    resolved = _sha(path.parent.name)
    if isinstance(revision, str) and len(revision) == 40 and revision != resolved:
        raise ValueError('Requested commit and cached snapshot disagree')
    return resolved


def resolved_revisions(tokenizer, model):
    def resolve(primary, fallback):
        if primary is not None:
            primary = _sha(primary)
        if fallback is not None:
            fallback = _sha(fallback)
        if primary is not None and fallback is not None and primary != fallback:
            raise ValueError('Object commit hash and cache snapshot disagree')
        return _sha(primary if primary is not None else fallback)
    model_sha = resolve(getattr(getattr(model, 'config', None), '_commit_hash', None),
                        getattr(model, '_finqa_resolved_revision', None))
    tokenizer_sha = resolve(getattr(tokenizer, 'init_kwargs', {}).get('_commit_hash'),
                            getattr(tokenizer, '_finqa_resolved_revision', None))
    if model_sha != tokenizer_sha:
        raise ValueError('Model and tokenizer revisions disagree')
    return model_sha, tokenizer_sha


def load_model(*, revision=None, local_files_only=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    resolved = _snapshot_revision('config.json', revision, local_files_only=local_files_only)
    # Pin both loads to the resolved immutable snapshot, never independently to main.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=resolved, local_files_only=local_files_only)
    tokenizer._finqa_resolved_revision = _snapshot_revision('tokenizer_config.json', resolved, local_files_only=True)
    token_primary = getattr(tokenizer, 'init_kwargs', {}).get('_commit_hash')
    if tokenizer._finqa_resolved_revision != resolved or (token_primary is not None and _sha(token_primary) != resolved):
        raise ValueError('Tokenizer does not match the pinned model snapshot')
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=quant_config, device_map='auto', dtype=torch.float16,
        revision=resolved, local_files_only=local_files_only,
    )
    model._finqa_resolved_revision = resolved
    resolved_revisions(tokenizer, model)
    model.eval()
    return tokenizer, model
