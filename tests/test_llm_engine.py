"""Offline CPU tests: no torch, Transformers, model, or GPU is required."""

from contextlib import nullcontext
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest
import json
from unittest.mock import Mock, patch

from agents.schemas import AgentResult, CalculationPlan
from agents.llm_engine import QwenEngine, GENERATION_SETTINGS, MAX_LLM_CALLS, MAX_TOOL_CALLS
from agents.measurement import MetricsAccumulator
from agents.output_parser import parse_json, validate_schema
from agents.gpu_memory import GpuMemoryMonitor


class Clock:
    value = 0.0
    def __call__(self): return self.value


class Vector:
    def __init__(self, values): self.values, self.shape = values, (1, len(values))


class Batch(dict):
    def to(self, device):
        self.device = device
        return self


class FakeOOM(RuntimeError): pass


class Runtime:
    def __init__(self): self.syncs = 0
    def synchronize(self): self.syncs += 1
    def inference_mode(self): return nullcontext()
    def is_oom(self, error): return isinstance(error, FakeOOM)


class Tokenizer:
    eos_token_id = 99
    model_max_length = 4096
    init_kwargs = {'_commit_hash': 'a' * 40}
    def __init__(self, clock):
        self.clock, self.calls, self.length = clock, [], 4
        self.response = '  {"status":"answered","answer":3}  '
    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        self.clock.value += 1
        return Batch(input_ids=Vector(list(range(self.length))))
    def decode(self, tokens, **kwargs):
        self.decoded = list(tokens)
        self.clock.value += 3
        return self.response


class Model:
    device = 'cpu'
    config = SimpleNamespace(max_position_embeddings=4096, _commit_hash='a' * 40)
    def __init__(self, clock):
        self.clock, self.calls, self.evals = clock, [], 0
        self.tokens, self.failure = [10, 11, 99], None
        self.generation_config = SimpleNamespace(temperature=.7, top_p=.8, top_k=20)
    def eval(self): self.evals += 1
    def generate(self, **kwargs):
        self.calls.append(kwargs)
        self.clock.value += 2
        if self.failure: raise self.failure
        return [kwargs['input_ids'].values + self.tokens]


def engine():
    clock = Clock()
    tokenizer, model, runtime = Tokenizer(clock), Model(clock), Runtime()
    return QwenEngine(tokenizer, model, runtime=runtime, clock=clock), tokenizer, model, runtime


class EngineTests(unittest.TestCase):
    def test_settings_template_new_tokens_raw_text_and_reuse(self):
        e, tokenizer, model, runtime = engine()
        for _ in range(2):
            result = e.generate([{'role': 'user', 'content': 'question'}])
            self.assertIsNone(result.error)
            self.assertEqual(result.raw_response, tokenizer.response)
            self.assertEqual(tokenizer.decoded, [10, 11, 99])
            self.assertEqual((result.metrics.input_tokens, result.metrics.output_tokens), (4, 3))
            self.assertEqual(result.metrics.llm_latency, 6)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.evals, 1)
        self.assertEqual(runtime.syncs, 4)
        self.assertEqual(tokenizer.calls[0][1], dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt'))
        for key, value in GENERATION_SETTINGS.items(): self.assertEqual(model.calls[0][key], value)
        self.assertNotIn('temperature', model.calls[0])
        self.assertIsNone(model.calls[0]['generation_config'].temperature)
        self.assertEqual(model.generation_config.temperature, .7)
        self.assertEqual((MAX_LLM_CALLS, MAX_TOOL_CALLS), (8, 8))

    def test_context_preflight_reserves_output_no_truncation_or_call(self):
        e, tokenizer, model, _ = engine()
        tokenizer.length = 4096-768+1
        result = e.generate([{'role': 'user', 'content': 'too large'}])
        self.assertEqual(result.error.code, 'context_length_exceeded')
        self.assertFalse(result.metrics.model_called)
        self.assertEqual(result.metrics.input_tokens, tokenizer.length)
        self.assertIsNone(result.metrics.output_tokens)
        self.assertEqual(model.calls, [])
        self.assertNotIn('truncation', tokenizer.calls[0][1])

    def test_limit_reached_complete_and_incomplete_are_distinct(self):
        e, tokenizer, model, _ = engine()
        model.tokens = [10] * 768
        result = e.generate([{'role': 'user', 'content': 'x'}])
        self.assertTrue(result.token_limit_reached)
        self.assertIsNone(result.incomplete)
        parsed = validate_schema(parse_json(result.raw_response), AgentResult)
        self.assertIsNone(parsed.error_code)
        self.assertFalse(parsed.incomplete)
        tokenizer.response = '{"status":'
        result = e.generate([{'role': 'user', 'content': 'x'}])
        self.assertTrue(result.token_limit_reached)
        self.assertTrue(parse_json(result.raw_response).incomplete)
        self.assertEqual(len(model.calls), 2)

    def test_inference_failure_and_oom_no_retry_costs_preserved(self):
        for exception, code in ((FakeOOM('oom'), 'gpu_oom'), (RuntimeError('broken'), 'model_inference_failure')):
            e, _, model, _ = engine()
            model.failure = exception
            result = e.generate([{'role': 'user', 'content': 'x'}])
            self.assertEqual(result.error.code, code)
            self.assertTrue(result.metrics.model_called)
            self.assertEqual(result.metrics.input_tokens, 4)
            self.assertIsNone(result.metrics.output_tokens)
            self.assertEqual(result.metrics.llm_latency, 3)
            self.assertEqual(len(model.calls), 1)

    def test_decode_failure_retains_generated_token_cost(self):
        e, tokenizer, _, _ = engine()
        tokenizer.decode = Mock(side_effect=ValueError('decode'))
        result = e.generate([{'role': 'user', 'content': 'x'}])
        self.assertEqual(result.error.code, 'model_inference_failure')
        self.assertEqual(result.metrics.output_tokens, 3)

    def test_aggregation_and_callback_adapter(self):
        e, _, model, _ = engine()
        acc = MetricsAccumulator()
        success = e.generate([{'role': 'user', 'content': 'x'}])
        acc.add(success.metrics)
        model.failure = FakeOOM('oom')
        acc.add(e.generate([{'role': 'user', 'content': 'x'}]).metrics)
        result = acc.snapshot(total_latency=15., tool_latency=2., validation_latency=1., tool_calls=2, repair_count=1, peak_vram=None)
        self.assertEqual((result.llm_calls, result.input_tokens, result.output_tokens), (2, 8, 3))
        self.assertEqual(result.llm_latency, 9)
        self.assertEqual(result.max_context_length, 4)
        self.assertEqual(acc.coverage()['output_tokens_unknown'], 1)
        self.assertEqual(success.metrics.callback_payload()['token_usage'], dict(prompt_tokens=4, completion_tokens=3))

    def test_revision_and_library_metadata(self):
        e, _, _, _ = engine()
        data = e.metadata()
        self.assertEqual(data['model_revision'], 'a' * 40)
        self.assertEqual(data['tokenizer_revision'], 'a' * 40)
        self.assertIn('transformers', data['versions'])

    def test_no_engine_call_budget_enforcement_and_invalid_input(self):
        e, _, model, _ = engine()
        for _ in range(9):
            e.generate([{'role': 'user', 'content': 'x'}])
        self.assertEqual(len(model.calls), 9)  # Future Harness owns the common cap.
        result = e.generate([{'role': 'user', 'content': 1}])
        self.assertFalse(result.metrics.model_called)
        self.assertIsNone(result.metrics.input_tokens)
        self.assertEqual(len(model.calls), 9)

    def test_template_failure_unknown_cost_and_context_unknown(self):
        e, tokenizer, model, _ = engine()
        tokenizer.apply_chat_template = Mock(side_effect=ValueError('template'))
        result = e.generate([{'role': 'user', 'content': 'x'}])
        self.assertFalse(result.metrics.model_called)
        self.assertIsNone(result.metrics.input_tokens)
        self.assertEqual(result.error.code, 'model_inference_failure')
        e, _, _, _ = engine()
        e.context_limit = None
        result = e.generate([{'role': 'user', 'content': 'x'}])
        self.assertEqual(result.error.code, 'context_limit_unknown')

    def test_invalid_measurement_values(self):
        from agents.measurement import CallMetrics
        for values in ((True, -1, 1, 1, 0.), (True, 1, 1, 1, float('nan')),
                       (True, True, 1, 1, 0.)):
            with self.assertRaises(ValueError): CallMetrics(*values)

    def test_loader_reuses_original_quantization_without_real_imports(self):
        from agents.model_loader import load_model
        quant = Mock()
        tokenizer, model = SimpleNamespace(init_kwargs={}), Mock(config=SimpleNamespace(_commit_hash=None))
        tf = SimpleNamespace(BitsAndBytesConfig=quant,
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model)))
        with patch.dict(sys.modules, torch=SimpleNamespace(float16='fp16'), transformers=tf), \
                patch('agents.model_loader._snapshot_revision', return_value='a' * 40):
            self.assertEqual(load_model(revision='pinned', local_files_only=True), (tokenizer, model))
        quant.assert_called_once_with(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype='fp16', bnb_4bit_use_double_quant=True)
        kwargs = tf.AutoModelForCausalLM.from_pretrained.call_args.kwargs
        self.assertEqual((kwargs['device_map'], kwargs['dtype'], kwargs['revision']), ('auto', 'fp16', 'a' * 40))
        model.eval.assert_called_once()

    def test_imports_do_not_load_gpu_dependencies(self):
        code = '''import sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('torch', 'transformers', 'bitsandbytes'):
            raise RuntimeError('forbidden import ' + name)
sys.meta_path.insert(0, Block())
import agents.llm_engine, agents.gpu_memory, agents.output_parser, agents.measurement
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class ParserTests(unittest.TestCase):
    def test_trailing_fence_preserves_raw_and_string_content(self):
        content = 'literal ` and ``` and \\n```'
        payload = {'status': 'answered', 'answer': 3, 'calculation_summary': content}
        for suffix in ('\n```', '\r\n```\r\n', '\n  ```  \n'):
            raw = json.dumps(payload) + suffix
            parsed = validate_schema(parse_json(raw), AgentResult)
            self.assertIsNone(parsed.error_code)
            self.assertEqual(parsed.raw_response, raw)
            self.assertEqual(parsed.value.answer, 3)
            self.assertEqual(parsed.value.calculation_summary, content)

    def test_trailing_fence_does_not_repair_invalid_json(self):
        for body in ('{} {}', 'prefix {}', '{} explanation', '{"a":',
                     '{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}',
                     '{"a":-Infinity}', '{"a":1e999}', '{bad}', '{}\n```',
                     '```json\n{}\n```', '```json\n{}\nexplanation'):
            raw = body + '\n```'
            with self.subTest(raw=raw):
                parsed = parse_json(raw)
                self.assertEqual(parsed.error_code, 'json_parse_failure')
                self.assertEqual(parsed.raw_response, raw)
        for raw in ('{} ```', '{}\n````', '```json\n{}'):
            self.assertEqual(parse_json(raw).error_code, 'json_parse_failure')
        self.assertTrue(parse_json('{"a":\n```').incomplete)

    def test_trailing_fence_cannot_bypass_schema(self):
        for body in ('[]', '3', '{"status":"answered","answer":true}',
                     '{"status":"answered","answer":3,"extra":1}'):
            raw = body + '\n```'
            parsed = validate_schema(parse_json(raw), AgentResult)
            self.assertEqual(parsed.error_code, 'schema_validation_failure')
            self.assertIsNone(parsed.value)
            self.assertEqual(parsed.raw_response, raw)

    def test_json_and_single_fence_and_schema(self):
        for raw in ('{"status":"answered","answer":3}', '```json\n{"status":"answered","answer":3}\n```'):
            parsed = parse_json(raw)
            self.assertIsNone(parsed.error_code)
            self.assertEqual(validate_schema(parsed, AgentResult).value.answer, 3)
            self.assertEqual(parsed.raw_response, raw)
        result = validate_schema(parse_json('{"steps":[{"step_id":"a","operator":"add","operands":[{"kind":"constant","value":1},{"kind":"constant","value":2}]}]}'), CalculationPlan)
        self.assertIsInstance(result.value, CalculationPlan)

    def test_ambiguous_and_invalid_json_not_repaired(self):
        for raw in ('{} {}', 'prefix {}', '```json\n{}\n```\n```json\n{}\n```',
                    '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}', '{bad}', '42 trailing'):
            result = parse_json(raw)
            self.assertEqual(result.error_code, 'json_parse_failure', raw)
            self.assertEqual(result.raw_response, raw)

    def test_incomplete_and_schema_failure_are_separate(self):
        self.assertTrue(parse_json('{"a":"unfinished').incomplete)
        self.assertTrue(parse_json('```json\n{}').incomplete)
        self.assertFalse(parse_json('{} {}').incomplete)
        parsed = parse_json('{"status":"answered","answer":true}')
        self.assertIsNone(parsed.error_code)
        result = validate_schema(parsed, AgentResult)
        self.assertEqual(result.error_code, 'schema_validation_failure')
        self.assertTrue(result.data['answer'])


class Cuda:
    def __init__(self, available=True): self.available, self.resets = available, 0
    def is_available(self): return self.available
    def synchronize(self, device): pass
    def reset_peak_memory_stats(self, device): self.resets += 1
    def max_memory_allocated(self, device): return 2_000_000
    def max_memory_reserved(self, device): return 3_000_000


class MemoryTests(unittest.TestCase):
    def test_cpu_none_and_no_sampler(self):
        sampler = Mock()
        monitor = GpuMemoryMonitor(cuda=Cuda(False), sampler=sampler)
        monitor.start()
        result = monitor.stop()
        self.assertIsNone(result.peak_vram)
        self.assertIsNone(result.torch_allocated_mb)
        self.assertIsNone(result.torch_reserved_mb)
        sampler.assert_not_called()
        self.assertEqual(monitor.stop(), result)

    def test_periodic_sampling_peak_resident_memory_and_thread_shutdown(self):
        cuda, sampled = Cuda(), threading.Event()
        count = 0
        def sample():
            nonlocal count
            count += 1
            if count > 1: sampled.set()
            return 100 if count == 1 else 80
        monitor = GpuMemoryMonitor(cuda=cuda, sampler=sample, interval_seconds=.001)
        monitor.start()
        self.assertTrue(sampled.wait(2))
        thread = monitor._thread
        result = monitor.stop()
        self.assertFalse(thread.is_alive())
        self.assertEqual(result.peak_vram, 100 * 1024**2 / 1_000_000)
        self.assertEqual((result.torch_allocated_mb, result.torch_reserved_mb), (2, 3))
        self.assertEqual(cuda.resets, 1)
        monitor.start()
        monitor.stop()
        self.assertEqual(cuda.resets, 2)

    def test_sampling_failure_is_none_not_zero_or_partial_peak(self):
        monitor = GpuMemoryMonitor(cuda=Cuda(), sampler=Mock(side_effect=RuntimeError('missing smi')))
        with monitor:
            thread = monitor._thread
        result = monitor.stop()
        self.assertIsNone(result.peak_vram)
        self.assertEqual(result.torch_allocated_mb, 2)
        self.assertTrue(result.errors)
        self.assertFalse(thread.is_alive())

    def test_nvidia_command_and_mib_conversion(self):
        with patch('agents.gpu_memory.subprocess.run', return_value=SimpleNamespace(stdout='512\n')) as run:
            monitor = GpuMemoryMonitor(cuda=Cuda(), interval_seconds=100, nvidia_device='GPU-test')
            monitor.start()
            result = monitor.stop()
        self.assertEqual(result.peak_vram, 512 * 1024**2 / 1e6)
        self.assertIn('--id=GPU-test', run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs['timeout'], 2)

    def test_torch_failure_separate_from_primary_and_context_cleanup(self):
        cuda = Cuda()
        cuda.max_memory_allocated = Mock(side_effect=RuntimeError('unavailable'))
        monitor = GpuMemoryMonitor(cuda=cuda, sampler=lambda: 0, interval_seconds=100)
        with self.assertRaises(RuntimeError):
            with monitor:
                thread = monitor._thread
                raise RuntimeError('question failed')
        result = monitor.stop()
        self.assertEqual(result.peak_vram, 0)  # Actual successful sample, not missing.
        self.assertIsNone(result.torch_allocated_mb)
        self.assertEqual(result.torch_reserved_mb, 3)
        self.assertFalse(thread.is_alive())


if __name__ == '__main__': unittest.main()
