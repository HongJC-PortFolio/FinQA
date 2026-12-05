"""Reusable Qwen engine. No tools, parsing, retries or strategy branches."""

import copy
from dataclasses import dataclass, field
import importlib.metadata
import time

from .measurement import CallMetrics
from .model_loader import MODEL_ID, load_model


MAX_LLM_CALLS = 8
MAX_TOOL_CALLS = 8
GENERATION_SETTINGS = dict(do_sample=False, max_new_tokens=768, num_beams=1, use_cache=True)


@dataclass(frozen=True)
class EngineError:
    code: str
    message: str
    category: str = 'system'
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationResult:
    raw_response: str | None
    metrics: CallMetrics
    error: EngineError | None = None
    token_limit_reached: bool = False
    # Text alone cannot establish completeness. The separate parser may do so.
    incomplete: bool | None = None


class TorchRuntime:
    """Only called at explicit inference time; imports are lazy."""
    def inference_mode(self):
        import torch
        return torch.inference_mode()

    def synchronize(self):
        import torch
        if torch.cuda.is_available():
            # device_map=auto can use more than one device.
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)

    def is_oom(self, error):
        import torch
        return isinstance(error, torch.cuda.OutOfMemoryError)


class QwenEngine:
    def __init__(self, tokenizer, model, *, runtime=None, clock=time.perf_counter, context_limit=None):
        self.tokenizer, self.model = tokenizer, model
        self.runtime = runtime if runtime is not None else TorchRuntime()
        self.clock = clock
        limits = [v for v in (getattr(getattr(model, 'config', None), 'max_position_embeddings', None),
                             getattr(tokenizer, 'model_max_length', None), context_limit)
                  if type(v) is int and 0 < v < 1_000_000_000]
        if context_limit is not None and (type(context_limit) is not int or context_limit <= 0):
            raise ValueError('context_limit must be a positive integer')
        self.context_limit = min(limits) if limits else None
        model.eval()

    @classmethod
    def from_pretrained(cls, *, revision=None, local_files_only=False):
        tokenizer, model = load_model(revision=revision, local_files_only=local_files_only)
        engine = cls(tokenizer, model)
        engine.requested_revision = revision
        return engine

    def metadata(self):
        versions = {}
        for name in ('torch', 'transformers', 'accelerate', 'bitsandbytes', 'tokenizers', 'huggingface-hub'):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        init = getattr(self.tokenizer, 'init_kwargs', {})
        return dict(model_id=MODEL_ID, requested_revision=getattr(self, 'requested_revision', None),
            model_revision=getattr(getattr(self.model, 'config', None), '_commit_hash', None),
            tokenizer_revision=init.get('_commit_hash') or getattr(self.tokenizer, '_finqa_resolved_revision', None), versions=versions,
            generation=dict(GENERATION_SETTINGS), context_limit=self.context_limit,
            max_llm_calls=MAX_LLM_CALLS, max_tool_calls=MAX_TOOL_CALLS)

    def generate(self, messages: list[dict]) -> GenerationResult:
        called = False
        input_count = output_count = None
        raw = None
        cap = False
        error = None
        start = self.clock()
        try:
            self.runtime.synchronize()
            start = self.clock()
            if not isinstance(messages, list) or not messages or any(
                not isinstance(m, dict) or set(m) != {'role', 'content'} or
                m['role'] not in ('system', 'user', 'assistant') or not isinstance(m['content'], str)
                for m in messages):
                raise ValueError('messages must be nonempty role/content chat messages')
            inputs = self.tokenizer.apply_chat_template(messages, tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors='pt')
            input_count = int(inputs['input_ids'].shape[-1])
            if self.context_limit is None:
                error = EngineError('context_limit_unknown', 'Cannot safely establish the context capacity.')
            elif input_count + GENERATION_SETTINGS['max_new_tokens'] > self.context_limit:
                error = EngineError('context_length_exceeded', 'Input plus reserved generation exceeds context; no evidence was truncated.',
                    details={'input_tokens': input_count, 'reserved_output_tokens': 768, 'context_limit': self.context_limit})
            else:
                inputs = inputs.to(self.model.device)
                options = dict(GENERATION_SETTINGS, pad_token_id=self.tokenizer.eos_token_id)
                config = getattr(self.model, 'generation_config', None)
                if config is not None:
                    config = copy.deepcopy(config)
                    # Qwen checkpoints may carry sampling defaults; neutralize on a
                    # private copy so inherited defaults cannot change greedy runs.
                    for name in ('temperature', 'top_p', 'top_k', 'min_p', 'typical_p', 'epsilon_cutoff', 'eta_cutoff'):
                        if hasattr(config, name):
                            setattr(config, name, None)
                    config.return_dict_in_generate = False
                    config.num_return_sequences = 1
                    options['generation_config'] = config
                with self.runtime.inference_mode():
                    called = True
                    outputs = self.model.generate(**inputs, **options)
                sequences = getattr(outputs, 'sequences', outputs)
                generated = sequences[0][input_count:]
                output_count = len(generated)
                cap = output_count >= GENERATION_SETTINGS['max_new_tokens']
                raw = self.tokenizer.decode(generated, skip_special_tokens=True)
        except Exception as exc:
            error = EngineError('gpu_oom' if self.runtime.is_oom(exc) else 'model_inference_failure',
                                f'{type(exc).__name__}: {exc}')
        finally:
            try:
                self.runtime.synchronize()
            except Exception as exc:
                if error is None:
                    error = EngineError('gpu_oom' if self.runtime.is_oom(exc) else 'model_inference_failure',
                                        f'synchronization: {exc}')
            elapsed = max(0.0, self.clock() - start)
        return GenerationResult(raw, CallMetrics(called, input_count, output_count, input_count, elapsed), error, cap)
