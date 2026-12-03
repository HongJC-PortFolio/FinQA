"""Adapted from origin/baseline/p0:b09150e agents/model_loader.py.

Same loading settings; lazy imports and optional revision pinning only.
Calling load_model is an explicit GPU/model-loading action, never import-time.
"""

MODEL_ID = 'Qwen/Qwen2.5-7B-Instruct'


def load_model(*, revision=None, local_files_only=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision, local_files_only=local_files_only)
    # Tokenizers do not consistently expose _commit_hash. Resolve the already
    # cached tokenizer config only; never treat a mutable branch name as a SHA.
    try:
        from pathlib import Path
        from transformers.utils.hub import cached_file
        cached = cached_file(MODEL_ID, 'tokenizer_config.json', revision=revision, local_files_only=True)
        parts = Path(cached).parts
        tokenizer._finqa_resolved_revision = parts[parts.index('snapshots') + 1]
    except (ImportError, OSError, ValueError, TypeError, AttributeError):
        pass  # Metadata explicitly reports unavailable revisions as None.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=quant_config, device_map='auto', dtype=torch.float16,
        revision=revision, local_files_only=local_files_only,
    )
    model.eval()
    return tokenizer, model
