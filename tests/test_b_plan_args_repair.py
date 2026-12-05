"""4-1: B calculation repair uses the existing execute_plan argument contract."""
import json
import unittest
from agents.actions import PlanArgs
from agents.strategies import run_p1_b
from test_baselines import tool, final, plan, step, const
from test_strategies import invoke, planned


class PlanArgsRepairTests(unittest.TestCase):
    def test_valid_whole_plan_reexecutes_and_revalidates(self):
        bad=plan(step('a','divide',const(1),const(0)))
        good=plan(step('a','add',const(2),const(3)),
                  step('b','multiply',{'kind':'result','step_id':'a'},const(2)))
        raw=json.dumps({'plan':good})
        result,engine=invoke(run_p1_b,[tool('execute_plan',plan=bad),raw,final(10)])
        self.assertEqual(result.result.answer,10,result.history)
        self.assertEqual((result.metrics.llm_calls,result.metrics.tool_calls,result.metrics.repair_count),(3,5,1))
        from agents.verification import _repair_schema
        request=engine.inputs[1][-1]['content']
        contract=json.loads(request.split('Contract (annotations removed; constraints retained):\n')[1])
        self.assertEqual(contract,_repair_schema(PlanArgs.model_json_schema()))
        executions=[e for e in result.history if e.get('event')=='tool' and e.get('tool')=='execute_plan']
        self.assertEqual(len(executions),2)
        self.assertEqual(executions[-1]['arguments']['plan'],good)
        checks=[e for e in result.history if e.get('event')=='automatic_validation']
        self.assertEqual(len(checks),3)
        log=next(e for e in result.history if e.get('profile')=='plan_args')
        self.assertEqual(log['raw_response'],raw)
        self.assertTrue(log['success'])
        self.assertEqual(log['rules'],[])
        self.assertGreater(result.metrics.validation_latency,0)
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])

    def test_invalid_contracts_stop_without_execution_or_second_repair(self):
        bad=plan(step('a','divide',const(1),const(0)))
        good=plan(step('a','abs',const(2)))
        responses=[planned(good),final(2),'broken json',json.dumps({'plan':{}}),
            json.dumps({'plan':plan(step('a','abs',{'kind':'result','step_id':'later'}))}),
            json.dumps({'plan':good,'unit':None}),tool('execute_plan',plan=good),
            tool('search_evidence',query='new'),tool('read_evidence',evidence_id='table_20')]
        for raw in responses:
            with self.subTest(raw=raw):
                result,engine=invoke(run_p1_b,[tool('execute_plan',plan=bad),raw])
                self.assertEqual(result.termination_reason,'repair_output_failure')
                self.assertEqual((len(engine.inputs),result.metrics.tool_calls,result.metrics.repair_count),(2,2,1))
                tools=[e['tool'] for e in result.history if e['event']=='tool']
                self.assertEqual(tools,['execute_plan','check_inputs'])
                self.assertTrue(any(e['event']=='repair_output_error' for e in result.history))
                self.assertFalse(next(e for e in result.history if e.get('profile')=='plan_args')['success'])
                self.assertTrue(any(e['event']=='repair_cost' for e in result.history))
                self.assertTrue(result.callback_counts['matches_engine_and_tools'])


if __name__=='__main__':unittest.main()
