"""Real LangGraph/LangChain orchestration, fake inference, synthetic documents."""

import copy
import json
import os
import unittest
from unittest.mock import patch
from langchain_core.callbacks import BaseCallbackHandler
from agents.actions import parse_action
from agents.gpu_memory import GpuMemoryMonitor
from agents.harness import Session
from agents.llm_engine import GenerationResult, EngineError
from agents.measurement import CallMetrics
from agents.p0 import build_p0_prompt, run_p0
from agents.p1 import build_p1_graph, run_p1
from agents.schemas import QuestionInput


def question():
    return QuestionInput(qid='synthetic', question='What was revenue in 2023?',
        table=[{'id': 'table_9', 'cells': ['Year', '2023', '2024']},
               {'id': 'table_20', 'cells': ['Revenue', '$100', '$120']}],
        text=[{'id': 'text_8', 'part': 'pre', 'sent': 'Revenue is shown below.'},
              {'id': 'text_2', 'part': 'post', 'sent': 'Profit was $20.'}])


def tool(name, **arguments): return json.dumps(dict(action='tool', tool=name, arguments=arguments))
def final(answer=100, status='answered', **kwargs):
    return json.dumps(dict(action='final', result=dict(status=status, answer=answer, **kwargs)))
def const(value): return dict(kind='constant', value=value)
def doc(value): return dict(kind='document', value=value, evidence_id='table_20')
def step(sid, op, *args): return dict(step_id=sid, operator=op, operands=list(args))
def plan(*steps): return dict(steps=list(steps))


class Clock:
    value = 0.0
    def __call__(self):
        self.value += .001
        return self.value


class FakeEngine:
    def __init__(self, outputs, clock):
        self.outputs, self.clock, self.inputs = list(outputs), clock, []
    def generate(self, messages):
        self.inputs.append(copy.deepcopy(messages))
        self.clock.value += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception): raise output
        if isinstance(output, GenerationResult): return output
        return GenerationResult(output, CallMetrics(True, 10, 3, 10, 1.0))


class NoCuda:
    def is_available(self): return False


class Spy(BaseCallbackHandler):
    def __init__(self): self.starts = self.ends = self.errors = self.tools = 0
    def on_llm_start(self, serialized, prompts, **kwargs): self.starts += 1
    def on_llm_end(self, response, **kwargs): self.ends += 1
    def on_llm_error(self, error, **kwargs): self.errors += 1
    def on_tool_start(self, serialized, input_str, **kwargs): self.tools += 1


def run(which, outputs, callbacks=()):
    clock = Clock()
    engine = FakeEngine(outputs, clock)
    monitor = GpuMemoryMonitor(cuda=NoCuda())
    result = which(question(), engine, memory_monitor=monitor, callbacks=callbacks, clock=clock)
    return result, engine, monitor


class P0Tests(unittest.TestCase):
    def test_numeric_yes_no_insufficient_and_single_call(self):
        for raw, status, answer in (('$1,200.50', 'answered', 1200.5), ('YES', 'answered', 'yes'),
                                    ('no', 'answered', 'no'), ('INSUFFICIENT_INFORMATION', 'insufficient_evidence', None)):
            with self.subTest(raw=raw):
                result, engine, monitor = run(run_p0, [raw])
                self.assertEqual((result.result.status, result.result.answer), (status, answer))
                self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (1, 0, 0))
                self.assertEqual(len(engine.inputs), 1)
                self.assertEqual(result.history[0]['raw_response'], raw)
                self.assertEqual(result.result.evidence_ids, [])
                self.assertEqual(len(result.provided_evidence_ids), 4)
                self.assertFalse(monitor._active)

    def test_ambiguous_or_invalid_output_no_numeric_extraction(self):
        for raw in ('100 or 120', 'The answer is 100.', '{"answer":100}', 'NaN', ''):
            result, engine, _ = run(run_p0, [raw])
            self.assertEqual(result.result.status, 'failed')
            self.assertEqual(result.termination_reason, 'p0_output_failure')
            self.assertTrue(result.history[-1]['error']['message'])
            self.assertEqual(len(engine.inputs), 1)

    def test_full_document_prompt_original_ids_and_no_tools(self):
        prompt = build_p0_prompt(question())
        for text in ('table_9: Year | 2023 | 2024', 'table_20: Revenue | $100 | $120',
                     'text_8: Revenue is shown below.', 'text_2: Profit was $20.'):
            self.assertIn(text, prompt)
        with patch('agents.harness.tools.search_evidence', side_effect=AssertionError('not allowed')):
            result, _, _ = run(run_p0, ['100'])
        self.assertEqual(result.result.status, 'answered')

    def test_refusal_duplicate_removed_and_output_format_rule_added(self):
        from agents.prompt_policy import ANSWER_POLICY
        prompt = build_p0_prompt(question())
        self.assertNotIn('If the information is insufficient, respond with INSUFFICIENT_INFORMATION.', prompt)
        self.assertIn(ANSWER_POLICY, prompt)
        self.assertIn('otherwise report insufficient_evidence (P0: INSUFFICIENT_INFORMATION)', ANSWER_POLICY)
        self.assertIn('Return only the final numerical answer, yes/no, or INSUFFICIENT_INFORMATION.\n'
                      'Do not output equations, intermediate calculations, or explanations.\n', prompt)
        self.assertIn('Perform any necessary calculations yourself without external tools.', prompt)
        self.assertEqual(prompt.count('Do not output equations'), 1)

    def test_equations_and_explanations_still_fail_with_one_call(self):
        for raw in ('(120 - 100) / 100 * 100 = 20%', '120 - 100 = 20', 'Revenue grew from 100 to 120, so 20.',
                    '20\nBecause 120 - 100 = 20.', 'INSUFFICIENT_INFORMATION because data is missing'):
            with self.subTest(raw=raw):
                result, engine, _ = run(run_p0, [raw])
                self.assertEqual(result.result.status, 'failed')
                self.assertEqual(result.termination_reason, 'p0_output_failure')
                self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (1, 0, 0))
                self.assertEqual(len(engine.inputs), 1)

    def test_p0_prompt_change_does_not_reach_other_conditions(self):
        from agents.p1 import build_p1_messages
        from agents.plan_once import planning_messages
        from agents.prompt_policy import REACT_OUTPUT_RULES, PLAN_OUTPUT_RULES
        for text in (build_p1_messages(question())[0]['content'], planning_messages(question())[0]['content'],
                     REACT_OUTPUT_RULES, PLAN_OUTPUT_RULES):
            self.assertNotIn('Do not output equations, intermediate calculations, or explanations.', text)

    def test_system_failure_and_unprovided_context(self):
        output = GenerationResult(None, CallMetrics(False, 40000, None, 40000, .3),
                                  EngineError('context_length_exceeded', 'too long'))
        result, _, _ = run(run_p0, [output])
        self.assertEqual(result.result.status, 'failed')
        self.assertEqual(result.metrics.llm_calls, 0)
        self.assertEqual(result.provided_evidence_ids, [])
        self.assertEqual(result.callback_counts['attempts'], 1)


class P1Tests(unittest.TestCase):
    def test_real_graph_search_read_multistep_calculation_and_final(self):
        p = plan(step('a', 'add', doc(100), const(20)), step('b', 'divide', dict(kind='result', step_id='a'), const(2)))
        script = [tool('search_evidence', query='revenue 2023'), tool('read_evidence', evidence_id='table_20'),
                  tool('execute_plan', plan=p), final(60)]
        spy = Spy()
        result, engine, _ = run(run_p1, script, callbacks=[spy])
        self.assertEqual(result.result.answer, 60, result.history)
        self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls), (4, 3))
        self.assertEqual((spy.starts, spy.ends, spy.tools), (4, 4, 3))
        calculations = [e for e in result.history if e.get('tool') == 'execute_plan']
        self.assertEqual(calculations[0]['output']['result'], 60)
        self.assertEqual(len(calculations[0]['output']['steps']), 2)
        self.assertIn('table_20', result.provided_evidence_ids)
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])
        self.assertEqual(result.metrics.repair_count, 0)
        self.assertIn('decide', build_p1_graph().get_graph().nodes)

    def test_immediate_final_without_forced_tools_or_validation(self):
        with patch('agents.harness.tools.check_inputs', side_effect=AssertionError('automatic check')):
            result, engine, _ = run(run_p1, [final(7, evidence_ids=['not_verified'])])
        self.assertEqual(result.result.answer, 7)
        self.assertEqual(result.result.evidence_ids, ['not_verified'])  # Structural check only.
        self.assertEqual((len(engine.inputs), result.metrics.tool_calls), (1, 0))

    def test_execute_result_is_not_finalized_automatically(self):
        result, engine, _ = run(run_p1, [tool('execute_plan', plan=plan(step('a', 'add', const(1), const(2)))), final(999)])
        self.assertEqual(result.result.answer, 999)
        self.assertEqual(len(engine.inputs), 2)

    def test_autonomous_check_uses_host_delivery_and_validation_time(self):
        p = plan(step('a', 'abs', doc(100)))
        with patch('agents.harness.tools.check_inputs', wraps=__import__('agents.tools', fromlist=['check_inputs']).check_inputs) as check:
            result, _, _ = run(run_p1, [tool('read_evidence', evidence_id='table_20'),
                tool('check_inputs', plan=p, final_result=dict(status='answered', answer=100, unit='$')), final(100)])
        self.assertEqual(check.call_count, 1)
        self.assertEqual(check.call_args.kwargs['provided_evidence_ids'], {'table_9', 'table_20'})
        self.assertEqual(result.metrics.tool_calls, 2)
        events = [e for e in result.history if e['event'] == 'tool']
        self.assertEqual(result.metrics.tool_latency, events[0]['latency'])
        self.assertGreaterEqual(result.metrics.validation_latency, events[1]['latency'])
        self.assertEqual(result.metrics.repair_count, 0)

    def test_unknown_evidence_and_zero_division_return_to_llm(self):
        result, engine, _ = run(run_p1, [tool('read_evidence', evidence_id='missing'),
            tool('execute_plan', plan=plan(step('a', 'divide', const(1), const(0)))), final(0)])
        self.assertEqual(result.result.status, 'answered')
        self.assertIn('unknown_evidence', engine.inputs[1][-1]['content'])
        self.assertIn('division_by_zero', engine.inputs[2][-1]['content'])
        self.assertEqual(result.metrics.repair_count, 0)

    def test_unsupported_operator_is_tool_error_not_harness_failure(self):
        result, engine, _ = run(run_p1, [tool('execute_plan', plan=plan(step('a', 'magic', const(1)))), final(2)])
        self.assertIn('unsupported_operator', engine.inputs[1][-1]['content'])
        self.assertEqual(result.metrics.tool_calls, 1)

    def test_tool_exception_is_observation_and_callback_error(self):
        with patch('agents.harness.tools.read_evidence', side_effect=ValueError('synthetic failure')):
            result, engine, _ = run(run_p1, [tool('read_evidence', evidence_id='table_20'), final(5)])
        self.assertEqual(result.result.answer, 5)
        self.assertIn('tool_exception', engine.inputs[1][-1]['content'])
        self.assertEqual(result.callback_counts['tool_errors'], 1)
        self.assertEqual(result.metrics.tool_calls, 1)

    def test_invalid_multistep_reference_consumes_no_tool_call(self):
        p = plan(step('a', 'abs', dict(kind='result', step_id='future')))
        result, engine, _ = run(run_p1, [tool('execute_plan', plan=p), final(2)])
        self.assertEqual(result.metrics.tool_calls, 0)
        self.assertIn('invalid_tool_arguments', engine.inputs[1][-1]['content'])

    def test_json_unknown_tool_invalid_arguments_and_multiple_actions(self):
        for raw in ('{} {}', tool('system_shell', command='x'), tool('search_evidence', top_k=1),
                    tool('read_evidence', evidence_id=1), tool('check_inputs', plan={}, provided_evidence_ids=['fake']),
                    json.dumps([dict(action='final', result=dict(status='answered', answer=1))])):
            with self.subTest(raw=raw):
                result, engine, _ = run(run_p1, [raw, final(1)])
                self.assertEqual(result.result.status, 'answered', result.history)
                self.assertEqual(result.metrics.tool_calls, 0)
                self.assertEqual(result.metrics.llm_calls, 2)
                self.assertTrue(any(e['event'] == 'action_error' for e in result.history))
                self.assertIn(raw, [m['content'] for m in engine.inputs[1]])

    def test_full_context_preserved_no_summary(self):
        result, engine, _ = run(run_p1, [tool('read_evidence', evidence_id='text_8'),
                                       tool('read_evidence', evidence_id='text_2'), final(1)])
        for previous, following in zip(engine.inputs, engine.inputs[1:]):
            self.assertEqual(previous, following[:len(previous)])
        self.assertEqual(engine.inputs[-1], result.messages[:-1])
        self.assertIn('Profit was $20.', engine.inputs[-1][-1]['content'])

    def test_eight_call_reserve_final_tool_forbidden_no_ninth(self):
        result, engine, _ = run(run_p1, [tool('read_evidence', evidence_id='missing')] * 8)
        self.assertEqual((len(engine.inputs), result.metrics.llm_calls, result.metrics.tool_calls), (8, 8, 7))
        self.assertEqual(result.result.status, 'failed')
        self.assertEqual(result.termination_reason, 'tool_forbidden_final_call')
        self.assertIn('only a final action', engine.inputs[-1][-1]['content'])

    def test_eighth_final_succeeds_and_malformed_final_fails(self):
        for last, status in ((final(10), 'answered'), ('broken json', 'failed')):
            result, engine, _ = run(run_p1, ['bad json'] * 7 + [last])
            self.assertEqual(result.result.status, status)
            self.assertEqual(len(engine.inputs), 8)
            self.assertEqual(result.metrics.tool_calls, 0)
            self.assertEqual(result.metrics.repair_count, 0)

    def test_tool_cap_dispatch_independently_enforced(self):
        session = Session(question(), None, [])
        session.tool_calls = 8
        action, _ = parse_action(tool('read_evidence', evidence_id='table_20'))
        with patch('agents.harness.tools.read_evidence', side_effect=AssertionError('must not run')):
            result = session.dispatch(action)
        self.assertEqual(result['error']['code'], 'tool_budget_exhausted')
        self.assertTrue(session.final_only)
        self.assertEqual(session.tool_calls, 8)

    def test_system_oom_stops_without_autonomous_retry(self):
        oom = GenerationResult(None, CallMetrics(True, 10, None, 10, .5), EngineError('gpu_oom', 'oom'))
        spy = Spy()
        result, engine, monitor = run(run_p1, [oom, final(1)], callbacks=[spy])
        self.assertEqual(result.termination_reason, 'gpu_oom')
        self.assertEqual(len(engine.inputs), 1)
        self.assertEqual((spy.starts, spy.errors), (1, 1))
        self.assertEqual(result.coverage['output_tokens_unknown'], 1)
        self.assertFalse(monitor._active)

    def test_context_failure_does_not_mark_queued_evidence_delivered(self):
        failure = GenerationResult(None, CallMetrics(False, 50000, None, 50000, .2), EngineError('context_length_exceeded', 'long'))
        result, _, _ = run(run_p1, [tool('read_evidence', evidence_id='table_20'), failure])
        self.assertEqual(result.metrics.llm_calls, 1)
        self.assertEqual(result.metrics.tool_calls, 1)
        self.assertEqual(result.provided_evidence_ids, [])
        self.assertIn('$100', result.messages[-1]['content'])

    def test_explicit_insufficient_and_failed_finals(self):
        for status in ('insufficient_evidence', 'failed'):
            result, _, _ = run(run_p1, [final(None, status=status)])
            self.assertEqual(result.result.status, status)
            self.assertEqual(result.termination_reason, 'llm_final_' + status)

    def test_metric_coverage_callback_audit_and_serialization(self):
        result, _, _ = run(run_p1, [tool('execute_plan', plan=plan(step('a', 'abs', const(-1)))), final(1)])
        self.assertEqual((result.metrics.input_tokens, result.metrics.output_tokens), (20, 6))
        self.assertEqual(result.metrics.llm_latency, 2)
        self.assertEqual(result.metrics.max_context_length, 10)
        self.assertGreaterEqual(result.metrics.total_latency, result.metrics.llm_latency + result.metrics.tool_latency + result.metrics.validation_latency)
        self.assertIsNone(result.metrics.peak_vram)
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])
        self.assertTrue(result.coverage['calls_complete'])
        json.dumps(result.to_dict(), allow_nan=False)

    def test_unexpected_engine_exception_is_unknown_cost_not_fake_zero(self):
        result, _, monitor = run(run_p1, [RuntimeError('adapter failure')])
        self.assertEqual(result.result.status, 'failed')
        self.assertFalse(result.coverage['calls_complete'])
        self.assertEqual(result.coverage['unreported_engine_attempts'], 1)
        self.assertFalse(monitor._active)

    def test_run_isolation_and_local_callbacks_even_when_tracing_enabled(self):
        with patch.dict(os.environ, {'LANGSMITH_TRACING': 'true', 'LANGCHAIN_TRACING_V2': 'true'}), \
                patch('socket.socket.connect', side_effect=AssertionError('network forbidden')) as connect:
            first, _, _ = run(run_p1, [tool('read_evidence', evidence_id='table_20'), final(100)])
            second, _, _ = run(run_p1, [final(1)])
            zero, _, _ = run(run_p0, ['1'])
        connect.assert_not_called()
        self.assertIn('table_20', first.provided_evidence_ids)
        self.assertEqual(second.provided_evidence_ids, [])
        self.assertEqual(second.metrics.llm_calls, 1)
        self.assertTrue(zero.callback_counts['matches_engine_and_tools'])


if __name__ == '__main__': unittest.main()
