"""Synthetic CPU tests for shared Batch Read and A/B/M controls."""

import json
import unittest
from unittest.mock import Mock, patch
from pydantic import ValidationError
from agents.actions import PlanResponse, parse_action
from agents.tools import read_evidence
from agents.plan_once import run_p1_a
from agents.strategies import run_p1_b, run_m
from agents.tools import execute_plan, check_inputs
from agents.tools.models import ExecutionResult
from agents.schemas import AgentResult
from agents.p0 import run_p0
from agents.p1 import run_p1
from agents.gpu_memory import GpuMemoryMonitor
from test_baselines import question, Clock, FakeEngine, NoCuda, Spy, tool, final, step, plan, doc, const


def planned(p, unit=None): return json.dumps(dict(kind='plan', plan=p, unit=unit))
def direct(value=100, eid='table_20', unit='$'):
    return json.dumps(dict(kind='direct', operand=dict(kind='document', value=value, evidence_id=eid), unit=unit))


def invoke(function, outputs, experiment=True):
    clock = Clock()
    engine = FakeEngine(outputs, clock)
    monitor = GpuMemoryMonitor(cuda=NoCuda())
    result = function(question(), engine, experiment=experiment, memory_monitor=monitor, clock=clock)
    return result, engine


class BatchTests(unittest.TestCase):
    def test_batch_preserves_individual_read_and_deduplicates_context(self):
        q = question()
        before = q.model_dump()
        batch = read_evidence(q, evidence_ids=['table_20', 'table_9', 'table_20', 'text_8', 'missing'])
        self.assertEqual(batch.processed_count, 4)
        self.assertEqual(len(batch.evidence), len({e.evidence_id for e in batch.evidence}))
        mapped = {e.evidence_id: e for e in batch.evidence}
        for item in batch.items:
            single = read_evidence(q, item.requested_id)
            if single.evidence:
                self.assertEqual(single.evidence, mapped[item.evidence_id])
            self.assertEqual(single.issues, item.issues)
        self.assertEqual(batch.items[0].header_id, 'table_9')
        self.assertEqual(batch.items[0].column_bindings[1]['header_raw'], '2023')
        self.assertEqual(batch.items[0].column_bindings[1]['cell_raw'], '$100')
        batch.evidence[0].raw_content.append('copy')
        self.assertEqual(q.model_dump(), before)

    def test_ambiguous_header_has_no_bindings_and_empty_batch_valid(self):
        q = question()
        q.table = q.table[1:]
        self.assertEqual(read_evidence(q, evidence_ids=['table_20']).items[0].column_bindings, [])
        self.assertEqual(read_evidence(q, evidence_ids=[]).processed_count, 0)
        with self.assertRaises(ValueError): read_evidence(q, 'table_20', evidence_ids=['table_9'])

    def test_batch_available_to_baseline_and_counted_once(self):
        result, _ = invoke(run_p1, [tool('read_evidence', evidence_ids=['table_20', 'text_8']), final(100)])
        self.assertEqual(result.metrics.tool_calls, 1)
        log = next(e for e in result.history if e['event'] == 'tool')
        self.assertEqual(log['processed_evidence_count'], 2)
        self.assertIn('table_9', result.provided_evidence_ids)


class PlanOnceTests(unittest.TestCase):
    def test_schema_forbids_contradictory_combinations(self):
        invalid = [dict(kind='insufficient_evidence', unit='$'), dict(kind='direct', plan={}),
                   dict(kind='plan', plan=plan(step('a', 'abs', const(1))), operand=doc(1))]
        for data in invalid:
            with self.assertRaises(ValidationError): PlanResponse.model_validate(data)

    def test_a_multistep_one_llm_one_execution_no_automatic_check(self):
        p = plan(step('a', 'subtract', doc(100), doc(120)), step('b', 'abs', dict(kind='result', step_id='a')))
        from agents import tools
        with patch('agents.harness.tools.execute_plan', wraps=tools.execute_plan) as execute, \
                patch('agents.harness.tools.check_inputs', side_effect=AssertionError('A must not verify')):
            result, engine = invoke(run_p1_a, [planned(p, '$')])
        self.assertEqual(result.result.answer, 20, result.history)
        self.assertEqual(result.result.evidence_ids, ['table_20'])
        self.assertEqual(len(json.loads(result.result.calculation_summary)), 2)
        self.assertEqual((len(engine.inputs), execute.call_count), (1, 1))
        self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (1, 3, 0))

    def test_a_direct_yesno_and_insufficient(self):
        for response, answer, status, count in ((direct(), 100, 'answered', 2),
            (planned(plan(step('a', 'greater', doc(120), doc(100)))), 'yes', 'answered', 3),
            ('{"kind":"insufficient_evidence"}', None, 'insufficient_evidence', 2)):
            result, _ = invoke(run_p1_a, [response])
            self.assertEqual((result.result.answer, result.result.status), (answer, status), result.history)
            self.assertEqual(result.metrics.tool_calls, count)

    def test_a_errors_fail_without_second_call(self):
        for response in ('bad json', '{"kind":"plan","plan":{}}', planned(plan(step('a', 'divide', const(1), const(0))))):
            result, engine = invoke(run_p1_a, [response])
            self.assertEqual(result.result.status, 'failed')
            self.assertEqual(len(engine.inputs), 1)
            self.assertEqual(result.metrics.repair_count, 0)

    def test_experiment_switch_keeps_core_identical_and_disables_observers(self):
        for function, responses in ((run_p0, ['100']), (run_p1, [tool('read_evidence', evidence_ids=['table_20']), final(100)]),
                                     (run_p1_a, [direct()])):
            observed, e1 = invoke(function, responses)
            practical, e2 = invoke(function, responses, experiment=False)
            self.assertEqual(observed.result, practical.result)
            self.assertEqual(e1.inputs, e2.inputs)
            self.assertEqual(observed.metrics.llm_calls, practical.metrics.llm_calls)
            self.assertEqual(observed.metrics.tool_calls, practical.metrics.tool_calls)
            self.assertEqual(practical.history, [])
            self.assertEqual(practical.messages, [])
            self.assertEqual(practical.callback_counts, {})
            spy, monitor = Spy(), Mock()
            clock = Clock()
            function(question(), FakeEngine(responses, clock), experiment=False, callbacks=[spy], memory_monitor=monitor, clock=clock)
            monitor.start.assert_not_called()
            self.assertEqual(spy.starts, 0)


class RecordAndDirectTests(unittest.TestCase):
    def test_host_record_reused_without_arithmetic_and_contract_roundtrip(self):
        p = plan(step('a', 'abs', doc(100)))
        actual = execute_plan(p)
        with patch('agents.tools.check_inputs.execute_plan', side_effect=AssertionError('must reuse')):
            result = check_inputs(question(), p, ['table_20'], AgentResult(status='answered', answer=100, unit='$'), execution=actual)
        self.assertEqual(result.status, 'valid')
        self.assertEqual(ExecutionResult.model_validate_json(actual.model_dump_json()), actual)

    def test_json_forgery_changed_plan_and_changed_result_rejected(self):
        p = plan(step('a', 'abs', doc(100)))
        actual = execute_plan(p)
        for record, target in ((actual.model_dump(), p), (ExecutionResult.model_validate(actual.model_dump()), p),
                               (actual, plan(step('a', 'abs', doc(120))))):
            with self.assertRaises(ValueError): check_inputs(question(), target, ['table_20'], execution=record)
        actual.result = 999
        with self.assertRaises(ValueError): check_inputs(question(), p, ['table_20'], execution=actual)
        action, error = parse_action(tool('check_inputs', plan=p, execution=actual.model_dump()))
        self.assertIsNone(action)
        self.assertEqual(error['code'], 'invalid_tool_arguments')

    def test_p1_voluntary_check_reuses_matching_host_record(self):
        p = plan(step('a', 'abs', const(2)))
        with patch('agents.tools.check_inputs.execute_plan', side_effect=AssertionError('cached plan already executed')):
            result, _ = invoke(run_p1, [tool('execute_plan', plan=p), tool('check_inputs', plan=p), final(2)])
        self.assertEqual(result.result.answer, 2)
        self.assertFalse(any(e.get('output', {}).get('error') for e in result.history if e.get('tool') == 'check_inputs'))

    def test_direct_verification_does_not_execute_and_checks_source_value_unit(self):
        with patch('agents.tools.check_inputs.execute_plan', side_effect=AssertionError('no calculator for direct')):
            good = check_inputs(question(), None, ['table_20'], AgentResult(status='answered', answer=100, unit='$', evidence_ids=['table_20']))
            bad = check_inputs(question(), None, [], AgentResult(status='answered', answer=99, unit='EUR', evidence_ids=['table_20']))
        self.assertEqual(good.status, 'valid')
        self.assertIsNone(good.execution)
        self.assertEqual(bad.status, 'invalid')
        self.assertTrue({'evidence_not_provided', 'value_mismatch'} <= {i.code for i in bad.issues})


class BTests(unittest.TestCase):
    def test_normal_calc_and_final_checked_and_reuse_host_record(self):
        with patch('agents.tools.check_inputs.execute_plan', side_effect=AssertionError('automatic check should reuse')):
            result, _ = invoke(run_p1_b, [tool('read_evidence', evidence_id='table_20'),
                tool('execute_plan', plan=plan(step('a', 'abs', doc(100)))), final(100, unit='$', evidence_ids=['table_20'])])
        self.assertEqual(result.result.answer, 100, result.history)
        self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (3, 4, 0))
        checks = [e for e in result.history if e['event'] == 'automatic_validation']
        self.assertEqual([e['status'] for e in checks], ['partial', 'passed'])
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])
        validation_tools = [e for e in result.history if e.get('tool') == 'check_inputs']
        other_tools = [e for e in result.history if e['event'] == 'tool' and e['tool'] != 'check_inputs']
        self.assertEqual(result.metrics.tool_latency, sum(e['latency'] for e in other_tools))
        self.assertGreaterEqual(result.metrics.validation_latency, sum(e['latency'] for e in validation_tools))

    def test_plan_repair_from_start_and_final_llm_preserved(self):
        script = [tool('read_evidence', evidence_id='table_20'), tool('execute_plan', plan=plan(step('a', 'abs', doc(999)))),
                  json.dumps({'plan': plan(step('a', 'abs', doc(100)))}), final(100, unit='$', evidence_ids=['table_20'])]
        result, engine = invoke(run_p1_b, script)
        self.assertEqual(result.result.answer, 100, result.history)
        self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (4, 6, 1))
        repair_prompt = engine.inputs[2][-1]['content']
        self.assertIn(question().question, str(engine.inputs[2][:-1]))
        self.assertIn('$100', str(engine.inputs[2][:-1]))
        self.assertIn('Available evidence IDs:', repair_prompt)
        self.assertIn('value_mismatch', repair_prompt)
        costs = next(e for e in result.history if e['event'] == 'repair_cost')
        self.assertEqual((costs['llm_calls'], costs['tool_calls']), (1, 2))

    def test_bad_final_repaired_only_by_llm(self):
        result, _ = invoke(run_p1_b, [tool('read_evidence', evidence_id='table_20'),
            final(99, unit='$', evidence_ids=['table_20']), final(100, unit='$', evidence_ids=['table_20'])])
        self.assertEqual(result.result.answer, 100)
        self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (3, 3, 1))

    def test_second_error_after_plan_repair_cannot_use_react_bypass(self):
        result, engine = invoke(run_p1_b, [tool('execute_plan', plan=plan(step('a', 'divide', const(1), const(0)))),
            json.dumps({'plan': plan(step('a', 'divide', const(1), const(1)))}),
            tool('execute_plan', plan=plan(step('b', 'divide', const(2), const(0))))])
        self.assertEqual(result.result.status, 'failed')
        self.assertEqual(result.termination_reason, 'repair_limit_exhausted')
        self.assertEqual((len(engine.inputs), result.metrics.repair_count), (3, 1))

    def test_failed_repair_and_search_in_repair_are_terminal(self):
        bad = tool('execute_plan', plan=plan(step('a', 'divide', const(1), const(0))))
        for response in (json.dumps({'plan': plan(step('a', 'divide', const(1), const(0)))}), tool('search_evidence', query='new'), 'broken json'):
            result, engine = invoke(run_p1_b, [bad, response])
            self.assertEqual(result.result.status, 'failed')
            self.assertEqual(result.metrics.repair_count, 1)
            self.assertEqual(len(engine.inputs), 2)
            self.assertFalse(any(e.get('tool') == 'search_evidence' for e in result.history))

    def test_partial_and_insufficient_do_not_trigger_repair(self):
        for script in ([tool('execute_plan', plan=plan(step('a', 'abs', const(3)))), final(3)],
                       [final(None, status='insufficient_evidence')]):
            result, _ = invoke(run_p1_b, script)
            self.assertNotEqual(result.result.status, 'failed', result.history)
            self.assertEqual(result.metrics.repair_count, 0)

    def test_json_schema_errors_keep_baseline_react_policy(self):
        result, engine = invoke(run_p1_b, ['bad json', tool('search_evidence', top_k=2), final(None, status='insufficient_evidence')])
        self.assertEqual(result.result.status, 'insufficient_evidence')
        self.assertEqual((len(engine.inputs), result.metrics.repair_count, result.metrics.tool_calls), (3, 0, 1))

    def test_budget_cannot_return_unchecked_final_or_make_ninth_call(self):
        script = [tool('read_evidence', evidence_id='table_20')] * 6 + [
            tool('execute_plan', plan=plan(step('a', 'abs', doc(100)))), final(100, unit='$')]
        result, engine = invoke(run_p1_b, script)
        self.assertEqual(result.result.status, 'answered')
        self.assertEqual(result.termination_reason, 'validated_final_answered')
        self.assertEqual((result.metrics.tool_calls, len(engine.inputs)), (7, 8))
        self.assertFalse(any(e.get('tool') == 'execute_plan' for e in result.history if e['event'] == 'tool'))
        self.assertEqual([e['tool'] for e in result.history if e['event'] == 'tool'][-1], 'check_inputs')
        result, engine = invoke(run_p1_b, ['bad json'] * 7 + [final(99, unit='$', evidence_ids=['table_20'])])
        self.assertEqual(result.termination_reason, 'repair_budget_exhausted')
        self.assertEqual((len(engine.inputs), result.metrics.repair_count), (8, 0))

    def test_autonomous_check_error_uses_same_repair_gate(self):
        bad_plan = plan(step('a', 'divide', const(1), const(0)))
        good_plan = plan(step('a', 'divide', const(1), const(1)))
        response = json.dumps(dict(plan=good_plan))
        result, _ = invoke(run_p1_b, [tool('check_inputs', plan=bad_plan), response,
            tool('execute_plan', plan=bad_plan)])
        self.assertEqual(result.termination_reason, 'repair_limit_exhausted')
        self.assertEqual(result.metrics.repair_count, 1)


class MTests(unittest.TestCase):
    def test_system_errors_are_never_repair_targets(self):
        from agents.llm_engine import GenerationResult, EngineError
        from agents.measurement import CallMetrics
        failure = GenerationResult(None, CallMetrics(True, 10, None, 10, .2), EngineError('gpu_oom', 'synthetic'))
        for function in (run_p1_a, run_p1_b, run_m):
            result, engine = invoke(function, [failure])
            self.assertEqual(result.termination_reason, 'gpu_oom')
            self.assertEqual((len(engine.inputs), result.metrics.repair_count), (1, 0))

    def test_normal_and_repair_calculator_limits(self):
        from agents import tools
        for script, expected_calls in (([planned(plan(step('a', 'abs', doc(100))), '$')], 1),
            ([planned(plan(step('a', 'abs', doc(999))), '$'), planned(plan(step('a', 'abs', doc(100))), '$')], 2)):
            with patch('agents.harness.tools.execute_plan', wraps=tools.execute_plan) as execute, \
                    patch('agents.tools.check_inputs.execute_plan', side_effect=AssertionError('extra arithmetic')):
                result, engine = invoke(run_m, script)
            self.assertEqual(result.result.answer, 100, result.history)
            self.assertEqual((len(engine.inputs), execute.call_count), (expected_calls, expected_calls))
            self.assertEqual(result.metrics.repair_count, expected_calls-1)
            self.assertEqual(result.metrics.tool_calls, 2 + 2*expected_calls)

    def test_direct_and_insufficient_have_no_calculator_or_final_call(self):
        for script in ([direct()], [direct(999), direct(100)], ['{"kind":"insufficient_evidence"}']):
            with patch('agents.harness.tools.execute_plan', side_effect=AssertionError('unnecessary calculation')), \
                    patch('agents.tools.check_inputs.execute_plan', side_effect=AssertionError('unnecessary validation arithmetic')):
                result, engine = invoke(run_m, script)
            self.assertNotEqual(result.result.status, 'failed', result.history)
            self.assertEqual(len(engine.inputs), len(script))

    def test_bad_repair_or_structure_stops_at_strategy_limit(self):
        bad = planned(plan(step('a', 'divide', const(1), const(0))))
        for script in ([bad, bad], [bad, 'bad json'], ['bad json']):
            result, engine = invoke(run_m, script)
            self.assertEqual(result.result.status, 'failed')
            self.assertEqual(len(engine.inputs), len(script))
            self.assertLessEqual(result.metrics.repair_count, 1)
            self.assertLessEqual(result.metrics.tool_calls, 8)

    def test_observation_switch_preserves_b_m_repair_paths(self):
        for function, script in ((run_m, [direct(999), direct(100)]),
            (run_p1_b, [tool('read_evidence', evidence_id='table_20'), final(99, unit='$', evidence_ids=['table_20']),
                        final(100, unit='$', evidence_ids=['table_20'])])):
            observed, e1 = invoke(function, script)
            practical, e2 = invoke(function, script, experiment=False)
            self.assertEqual(observed.result, practical.result)
            self.assertEqual(e1.inputs, e2.inputs)
            self.assertEqual(observed.metrics.repair_count, practical.metrics.repair_count)
            self.assertEqual(observed.metrics.tool_calls, practical.metrics.tool_calls)
            self.assertEqual(practical.history, [])
            self.assertEqual(practical.messages, [])
            self.assertEqual(practical.callback_counts, {})

    def test_policy_shared_without_grading_rules(self):
        from agents.prompt_policy import ANSWER_POLICY
        from agents.p0 import build_p0_prompt
        from agents.p1 import build_p1_messages
        from agents.plan_once import planning_messages
        for prompt in (build_p0_prompt(question()), build_p1_messages(question())[0]['content'], planning_messages(question())[0]['content']):
            self.assertIn(ANSWER_POLICY, prompt)
            for forbidden in ('exe_ans', 'answer_text', 'is_percent', '1%'):
                self.assertNotIn(forbidden, prompt)


if __name__ == '__main__': unittest.main()
