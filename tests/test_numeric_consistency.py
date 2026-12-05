"""Synthetic arithmetic consistency, separate from official answer scoring."""

import json
import math
import unittest
from agents.schemas import AgentResult
from agents.tools import check_inputs
from agents.tools.numbers import same_number, same_calculated_number
from agents.strategies import run_p1_b, run_m
from test_baselines import question, tool, final, plan, step, doc, const
from test_strategies import invoke, planned


class NumericConsistencyTests(unittest.TestCase):
    def test_float_representation_noise(self):
        for actual, expected in ((1.9, 328.4-326.5), (0.3, 0.1+0.2), (-0.3, -0.1-0.2),
                                 (0.7, 0.8-0.1)):
            self.assertTrue(same_calculated_number(actual,expected))
            self.assertTrue(same_calculated_number(expected,actual))

    def test_actual_difference_rounding_and_percent_scaling_rejected(self):
        for left,right in ((1.89,1.9),(1.89999,1.9),(1.2345,1.23),(1.9,190.),(.019,1.9),
                           (.3,.30000000001),(-.3,.3)):
            self.assertFalse(same_calculated_number(left,right))

    def test_zero_and_small_values_have_no_absolute_acceptance_floor(self):
        self.assertTrue(same_calculated_number(0.,-0.))
        self.assertFalse(same_calculated_number(0.,1e-15))
        self.assertFalse(same_calculated_number(1e-15,2e-15))
        self.assertFalse(same_calculated_number(0.,.3-.2-.1))
        self.assertTrue(same_calculated_number(1e-15,math.nextafter(1e-15,math.inf)))

    def test_large_values_and_integer_semantics_remain_exact(self):
        for left,right in ((10**20,10**20+1),(2**53+1,float(2**53)),(10**300,10**300+1),
                           (1,math.nextafter(1.,0.)),(1.,math.nextafter(1.,0.)),
                           (1e12+.1,1e12+.2)):
            self.assertFalse(same_calculated_number(left,right))
        self.assertTrue(same_calculated_number(10**300,10**300))
        self.assertTrue(same_calculated_number(3,3.))
        self.assertTrue(same_calculated_number(1e12+.1,math.nextafter(1e12+.1,math.inf)))

    def test_large_nonintegral_float_one_ulp_only(self):
        left, right = 627442960.8199999, 627442960.82
        self.assertEqual(math.nextafter(left, math.inf), right)
        self.assertTrue(same_calculated_number(left, right))
        self.assertTrue(same_calculated_number(right, left))
        two_ulps = math.nextafter(right, math.inf)
        self.assertGreater(two_ulps - left, 1e-12)
        self.assertFalse(same_calculated_number(left, two_ulps))
        self.assertFalse(same_number(left, right))

    def test_nan_infinity_boolean_and_strings_are_not_numbers(self):
        for value in (float('nan'),float('inf'),float('-inf'),True,False,'yes','1.9',None):
            self.assertFalse(same_calculated_number(value,value))
            self.assertFalse(same_calculated_number(value,1.9))
        self.assertFalse(same_calculated_number(2**4096,2**4096))

    def test_source_literal_and_direct_lookup_stay_exact(self):
        self.assertFalse(same_number(.3,.1+.2))
        q=question()
        q.table[1].cells=['Value','0.3','0.4']
        p=plan(step('a','abs',doc(.1+.2)))
        check=check_inputs(q,p,['table_20'],AgentResult(status='answered',answer=.3))
        self.assertIn('value_mismatch',{i.code for i in check.issues})
        direct=check_inputs(q,None,['table_20'],AgentResult(status='answered',answer=.1+.2,evidence_ids=['table_20']))
        self.assertIn('value_mismatch',{i.code for i in direct.issues})

    def test_common_checker_accepts_float_noise_but_not_wrong_final(self):
        p=plan(step('a','add',const(.1),const(.2)))
        for value,wrong in ((.3,False),(.31,True)):
            report=check_inputs(question(),p,[],AgentResult(status='answered',answer=value))
            self.assertEqual('answer_mismatch' in {i.code for i in report.issues},wrong)
        comparison=plan(step('a','greater',const(2),const(1)))
        for value,wrong in (('yes',False),('no',True),(1,True)):
            report=check_inputs(question(),comparison,[],AgentResult(status='answered',answer=value))
            self.assertEqual('answer_mismatch' in {i.code for i in report.issues},wrong)

    def test_b_has_no_spurious_repair_and_preserves_raw_calculation(self):
        p=plan(step('a','add',const(.1),const(.2)))
        result,engine=invoke(run_p1_b,[tool('execute_plan',plan=p),final(.3)])
        self.assertEqual(result.result.answer,.3)
        self.assertEqual((len(engine.inputs),result.metrics.tool_calls,result.metrics.repair_count),(2,3,0))
        execution=next(e for e in result.history if e.get('tool')=='execute_plan')
        self.assertEqual(execution['output']['result'],.1+.2)
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])

    def test_b_real_mismatch_still_repairs_once(self):
        p=plan(step('a','add',const(.1),const(.2)))
        result,engine=invoke(run_p1_b,[tool('execute_plan',plan=p),final(.31),final(.3)])
        self.assertEqual(result.result.answer,.3)
        self.assertEqual((len(engine.inputs),result.metrics.tool_calls,result.metrics.repair_count),(3,4,1))

    def test_m_uses_common_validator_without_rounding_or_extra_call(self):
        p=plan(step('a','add',const(.1),const(.2)))
        result,engine=invoke(run_m,[planned(p)])
        self.assertEqual(result.result.answer,.1+.2)
        self.assertEqual((len(engine.inputs),result.metrics.tool_calls,result.metrics.repair_count),(1,4,0))
        self.assertTrue(result.callback_counts['matches_engine_and_tools'])


if __name__=='__main__': unittest.main()
