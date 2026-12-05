"""PR10: matched calculation pairs and B-only required-validation reserves."""
import json
import unittest
from unittest.mock import patch
from agents.actions import parse_action
from agents.harness import Session
from agents.strategies import ReactWork, b_tool, remember_calculation, run_p1_b
from agents.tools import execute_plan
from agents.tools.execute_plan import verify_execution_record
from test_baselines import question, Clock, FakeEngine, tool, final, plan, step, const
from test_strategies import invoke, planned


class BStateBudgetTests(unittest.TestCase):
    def state(self, outputs=()):
        clock=Clock()
        session=Session(question(),FakeEngine(outputs,clock),[],clock=clock)
        p=plan(step('old','abs',const(3)))
        return {'session':session,'work':ReactWork(p,execute_plan(p))}

    def call(self,state,raw):
        action,error=parse_action(raw)
        self.assertIsNone(error)
        state['session'].pending=action
        b_tool(state)

    def test_planless_check_and_planless_repair_preserve_pair(self):
        good={'status':'insufficient_evidence','answer':None}
        for args,outputs in (({'final_result':good},[]),
                ({'final_result':{'status':'answered','answer':99,'evidence_ids':['missing']}},
                 [json.dumps({'final_result':good})])):
            state=self.state(outputs)
            p,e=state['work'].plan,state['work'].execution
            self.call(state,tool('check_inputs',**args))
            self.assertIs(state['work'].plan,p)
            self.assertIs(state['work'].execution,e)
            self.assertIsNone(state['session'].result)

    def test_new_check_and_repaired_plan_use_matching_records(self):
        good=plan(step('new','abs',const(5)))
        bad=plan(step('bad','divide',const(1),const(0)))
        for initial,outputs in ((good,[]),(bad,[json.dumps({'plan':good})])):
            state=self.state(outputs)
            self.call(state,tool('check_inputs',plan=initial))
            self.assertEqual(state['work'].plan,good)
            self.assertTrue(verify_execution_record(good,state['work'].execution))
            self.assertEqual(state['work'].execution.result,5)

    def test_mismatched_receipt_cannot_replace_pair(self):
        state=self.state()
        old=state['work'].plan,state['work'].execution
        new=plan(step('new','abs',const(8)))
        self.assertFalse(remember_calculation(state,new,old[1]))
        self.assertEqual((state['work'].plan,state['work'].execution),old)
        self.assertEqual(state['session'].reason,'calculation_record_mismatch')

    def test_failed_new_execution_replaces_old_success_even_without_repair_budget(self):
        state=self.state()
        state['session'].attempts=7
        bad=plan(step('new','divide',const(1),const(0)))
        self.call(state,tool('execute_plan',plan=bad))
        self.assertEqual(state['work'].plan,bad)
        self.assertEqual(state['work'].execution.status,'error')
        self.assertTrue(verify_execution_record(bad,state['work'].execution))
        self.assertEqual(state['session'].reason,'repair_budget_exhausted')

    def test_execute_repair_updates_both_without_reexecuting_in_checker(self):
        bad=plan(step('bad','divide',const(1),const(0)))
        good=plan(step('fixed','abs',const(4)))
        state=self.state([json.dumps({'plan':good})])
        with patch('agents.tools.check_inputs.execute_plan',side_effect=AssertionError('must reuse')):
            self.call(state,tool('execute_plan',plan=bad))
        self.assertEqual(state['work'].plan,good)
        self.assertTrue(verify_execution_record(good,state['work'].execution))
        self.assertEqual(state['session'].repair_count,1)

    def test_exact_execute_boundary_reserves_auto_and_final_checks(self):
        p=plan(step('a','abs',const(3)))
        script=[tool('read_evidence',evidence_id='table_20')]*5+[tool('execute_plan',plan=p),final(3)]
        result,engine=invoke(run_p1_b,script)
        self.assertEqual(result.result.answer,3)
        self.assertEqual((result.metrics.tool_calls,len(engine.inputs)),(8,7))
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])
        self.assertEqual([e['tool'] for e in result.history if e['event']=='tool'][-3:],
                         ['execute_plan','check_inputs','check_inputs'])

    def test_budget_decline_never_dispatches_and_forces_final(self):
        for count,name,args in ((6,'execute_plan',{'plan':plan(step('a','abs',const(3)))}),
                                (7,'read_evidence',{'evidence_id':'table_20'})):
            state=self.state()
            state['session'].tool_calls=count
            with patch.object(state['session'],'dispatch',side_effect=AssertionError('must not execute')):
                self.call(state,tool(name,**args))
            self.assertTrue(state['work'].final_only)
            self.assertEqual(state['session'].tool_calls,count)

    def test_planless_check_cannot_hide_final_calculation_mismatch(self):
        p=plan(step('a','abs',const(3)))
        result,engine=invoke(run_p1_b,[tool('execute_plan',plan=p),
            tool('check_inputs',final_result={'status':'insufficient_evidence','answer':None}),
            final(4),final(3)])
        self.assertEqual(result.result.answer,3)
        self.assertEqual((len(engine.inputs),result.metrics.repair_count),(4,1))
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])


if __name__=='__main__':unittest.main()
