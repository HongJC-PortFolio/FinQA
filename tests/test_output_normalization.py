"""Format-only normalization tests with invented values and source IDs."""

import copy
import json
import unittest
from unittest.mock import patch

from agents.actions import PlanResponse, parse_action
from agents.output_parser import normalize_output, validate_schema
from agents.prompt_policy import REACT_EXAMPLES, PLAN_EXAMPLES, REACT_OUTPUT_RULES, PLAN_OUTPUT_RULES
from agents.p1 import run_p1, build_p1_messages
from agents.plan_once import run_p1_a, planning_messages
from agents.strategies import run_p1_b, run_m
from test_baselines import question, tool, final, plan, step, doc, const
from test_strategies import invoke, planned


def plan_parse(raw, record=None):
    return normalize_output(raw, profile='plan', validator=lambda p: validate_schema(p, PlanResponse), record=record)


class NormalizationTests(unittest.TestCase):
    def test_all_prompt_examples_are_strictly_valid_and_unchanged(self):
        for example in REACT_EXAMPLES:
            raw=json.dumps(example, indent=2)
            logs=[]
            action,error=parse_action(raw,record=logs.append)
            self.assertIsNone(error)
            self.assertEqual(logs[0]['normalized_response'],raw)
            self.assertEqual(logs[0]['rules'],[])
        for example in PLAN_EXAMPLES:
            raw=json.dumps(example, indent=2)
            logs=[]
            self.assertIsNone(plan_parse(raw,logs.append).error_code)
            self.assertEqual(logs[0]['normalized_response'],raw)
            self.assertEqual(logs[0]['rules'],[])

    def test_single_wrapper_and_tool_discriminator_are_one_to_one(self):
        for wrapper in ('Action','toolAction','ToolAction'):
            original={'action':'search_evidence','tool':'search_evidence','arguments':{'query':'synthetic query'}}
            logs=[]
            action,error=parse_action(json.dumps({wrapper:original}),record=logs.append)
            self.assertIsNone(error)
            self.assertEqual(action.arguments['query'],original['arguments']['query'])
            self.assertEqual(action.action,'tool')
            self.assertEqual(logs[0]['rules'],['unwrap:'+wrapper,'action:tool'])
            self.assertTrue(logs[0]['applied'])

    def test_field_aliases_preserve_arguments_and_plan(self):
        p=plan(step('a','subtract',doc(24),const(6)))
        value={'action':'tool_call','tool_name':'execute_plan','args':{'plan':p}}
        action,error=parse_action(json.dumps(value))
        self.assertIsNone(error)
        self.assertEqual(action.arguments['plan'],p)
        response={'type':'direct','operand':doc(24),'unit':None}
        parsed=plan_parse(json.dumps(response))
        self.assertEqual(parsed.value.root.operand.model_dump(),doc(24))

    def test_bare_final_and_explicit_final_alias(self):
        payload={'status':'insufficient_evidence','answer':None}
        for value in (payload,{'AgentResult':payload},{'action':'final_answer','result':payload},
                      {'FinalAction':{'action':'final','result':payload}}):
            action,error=parse_action(json.dumps(value))
            self.assertIsNone(error)
            self.assertEqual(action.result.status,'insufficient_evidence')

    def test_plan_envelopes_preserve_exact_steps(self):
        p=plan(step('a','add',doc(24),const(6)),step('b','abs',{'kind':'result','step_id':'a'}))
        for value in (p,{'CalculationPlan':p},{'plan':p,'unit':'USD'},
                      {'PlanResponse':{'kind':'plan','plan':p}}):
            parsed=plan_parse(json.dumps(value))
            self.assertIsNone(parsed.error_code)
            self.assertEqual(parsed.value.root.plan.model_dump(),p)

    def test_ambiguous_wrappers_and_conflicting_aliases_fail(self):
        values=[{'toolAction':REACT_EXAMPLES[0],'finalAction':REACT_EXAMPLES[-1]},
                {'toolAction':REACT_EXAMPLES[0],'comment':'extra'},
                {'action':'tool','tool':'search_evidence','tool_name':'read_evidence','arguments':{}},
                {'action':'tool_call','tool':'search_evidence','args':{},'arguments':{}},
                {'toolAction':{'ToolAction':REACT_EXAMPLES[0]}},
                {'toolAction':REACT_EXAMPLES[-1]},
                {'FinalAction':REACT_EXAMPLES[0]},
                {'action':'read_evidence','tool':'search_evidence','arguments':{}}]
        for value in values:
            action,error=parse_action(json.dumps(value))
            self.assertIsNone(action,value)
            self.assertIsNotNone(error,value)

    def test_invalid_json_is_never_repaired(self):
        for raw in ('{"action":','{} {}','{"action":"tool","action":"final"}',
                    '{"status":"answered","answer":NaN}','text '+json.dumps(REACT_EXAMPLES[0])):
            logs=[]
            action,error=parse_action(raw,record=logs.append)
            self.assertIsNone(action)
            self.assertEqual(error['code'],'json_parse_failure')
            self.assertFalse(logs[0]['applied'])

    def test_forward_ref_document_operator_and_dollar_ref_are_not_rebuilt(self):
        # Same invalid structural pattern as the pilot, with invented literals/IDs.
        payload={'CalculationPlan':{'steps':[
            {'step_id':'s1','operator':'subtract','operands':[{'$ref':'#s2'},{'$ref':'#s3'}]},
            {'step_id':'s2','operator':'document','value':24,'evidence_id':'invented_row'},
            {'step_id':'s3','operator':'document','value':6,'evidence_id':'invented_row'}]}}
        before=copy.deepcopy(payload)
        logs=[]
        parsed=plan_parse(json.dumps(payload),logs.append)
        self.assertEqual(parsed.error_code,'schema_validation_failure')
        self.assertEqual(parsed.data['plan'],before['CalculationPlan'])
        self.assertFalse(logs[0]['applied'])
        self.assertFalse(logs[0]['success'])
        self.assertEqual(payload,before)
        forward=plan(step('a','abs',{'kind':'result','step_id':'b'}),step('b','abs',const(1)))
        self.assertIsNotNone(plan_parse(json.dumps({'CalculationPlan':forward})).error_code)

    def test_incomplete_or_extra_fields_and_types_remain_strict(self):
        for value in ({'plan':{}}, {'kind':'direct','operand':{'value':24}},
                      {'type':'direct','operand':doc('24')},
                      {'CalculationPlan':plan(step('a','abs',const(1))),'extra':True}):
            self.assertIsNotNone(plan_parse(json.dumps(value)).error_code)
        action,error=parse_action(json.dumps({'toolAction':{'action':'tool','tool':'search_evidence','arguments':{'top_k':1}}}))
        self.assertIsNone(action)
        self.assertEqual(error['code'],'invalid_tool_arguments')

    def test_missing_semantic_information_is_not_filled(self):
        for value in ({'tool':'search_evidence','arguments':{}},{'status':'insufficient_evidence'},
                      {'action':'final','result':{'answer':24}}):
            self.assertIsNotNone(parse_action(json.dumps(value))[1])
        self.assertIsNotNone(plan_parse(json.dumps({'operand':doc(24)})).error_code)

    def test_shared_prompts_explain_contracts_without_pilot_details(self):
        self.assertIn(REACT_OUTPUT_RULES,build_p1_messages(question())[0]['content'])
        self.assertIn(PLAN_OUTPUT_RULES,planning_messages(question())[0]['content'])
        for text in (REACT_OUTPUT_RULES,PLAN_OUTPUT_RULES):
            self.assertNotIn('D001',text)
            self.assertNotIn('328.4',text)
            self.assertNotIn('326.5',text)


class NormalizationIntegrationTests(unittest.TestCase):
    def test_a_and_m_trailing_fence_matches_plain_plan_without_extra_calls(self):
        raw = planned(plan(step('s', 'subtract', doc(120), doc(100))), '$')
        for function in (run_p1_a, run_m):
            plain, _ = invoke(function, [raw])
            fenced, engine = invoke(function, [raw + '\n```'])
            self.assertEqual(fenced.result.model_dump(), plain.result.model_dump())
            self.assertEqual(fenced.result.answer, 20)
            for field in ('llm_calls', 'tool_calls', 'repair_count'):
                self.assertEqual(getattr(fenced.metrics, field), getattr(plain.metrics, field))
            self.assertEqual(len(engine.inputs), 1)
            self.assertTrue(fenced.callback_counts['matches_engine_and_tools'])
            llm = next(e for e in fenced.history if e['event'] == 'llm')
            self.assertEqual(llm['raw_response'], raw + '\n```')
            log = next(e for e in fenced.history if e['event'] == 'output_normalization')
            self.assertEqual(log['raw_response'], raw + '\n```')
            self.assertEqual(log['normalized_response'], raw + '\n```')
            self.assertEqual(log['rules'], [])
            self.assertFalse(log['applied'])
            self.assertTrue(log['success'])

    def test_a_and_m_invalid_trailing_plan_still_fails_without_execution(self):
        raw = json.dumps({'kind': 'plan', 'plan': plan(step('a', 'abs', {'$ref': '#b'}))})
        for function in (run_p1_a, run_m):
            for suffix in ('', '\n```'):
                with patch('agents.harness.tools.execute_plan', side_effect=AssertionError('must not calculate')):
                    result, engine = invoke(function, [raw + suffix])
                self.assertEqual(result.result.status, 'failed')
                self.assertEqual(result.termination_reason, 'schema_validation_failure')
                self.assertEqual((len(engine.inputs), result.metrics.repair_count), (1, 0))

    def test_trailing_fence_keeps_action_argument_validation(self):
        action, error = parse_action(tool('read_evidence', evidence_id='table_20') + '\n```')
        self.assertIsNone(error)
        plain, plain_error = parse_action(tool('read_evidence', evidence_id='table_20'))
        self.assertIsNone(plain_error)
        self.assertEqual(action.arguments, plain.arguments)
        action, error = parse_action(tool('search_evidence', top_k=1) + '\n```')
        self.assertIsNone(action)
        self.assertEqual(error['code'], 'invalid_tool_arguments')

    def test_p1_and_b_share_format_processing_without_repair_calls(self):
        wrapped=json.dumps({'toolAction':{'action':'read_evidence','tool':'read_evidence','arguments':{'evidence_id':'table_20'}}})
        bare=json.dumps({'status':'answered','answer':100,'unit':'$','evidence_ids':['table_20']})
        for function,tools in ((run_p1,1),(run_p1_b,2)):
            result,engine=invoke(function,[wrapped,bare])
            self.assertEqual(result.result.answer,100,result.history)
            self.assertEqual((result.metrics.llm_calls,result.metrics.tool_calls,result.metrics.repair_count),(2,tools,0))
            self.assertTrue(result.callback_counts['matches_engine_and_tools'])
            logs=[e for e in result.history if e['event']=='output_normalization']
            self.assertEqual([e['raw_response'] for e in logs],[wrapped,bare])
            self.assertTrue(all(e['success'] and e['applied'] for e in logs))
            self.assertGreater(result.metrics.validation_latency,0)

    def test_a_and_m_same_plan_format_and_original_numeric_execution(self):
        p=plan(step('s1','subtract',doc(120),doc(100)))
        raw=json.dumps({'CalculationPlan':p,'unit':'$'})
        for function,tools in ((run_p1_a,3),(run_m,4)):
            result,engine=invoke(function,[raw])
            self.assertEqual(result.result.answer,20,result.history)
            self.assertEqual((len(engine.inputs),result.metrics.tool_calls,result.metrics.repair_count),(1,tools,0))
            executed=next(e for e in result.history if e.get('tool')=='execute_plan')
            self.assertEqual(executed['arguments']['plan'],p)
            self.assertTrue(result.callback_counts['matches_engine_and_tools'])

    def test_invalid_plan_remains_failed_without_extra_model_or_calculator(self):
        raw=json.dumps({'CalculationPlan':plan(step('a','abs',{'$ref':'#b'}))})
        for function in (run_p1_a,run_m):
            with patch('agents.harness.tools.execute_plan',side_effect=AssertionError('must not calculate')):
                result,engine=invoke(function,[raw])
            self.assertEqual(result.termination_reason,'schema_validation_failure')
            self.assertEqual((len(engine.inputs),result.metrics.repair_count),(1,0))

    def test_budget_error_path_and_repair_limit_unchanged(self):
        for function in (run_p1,run_p1_b):
            result,engine=invoke(function,['{"toolAction":{"unknown":1}}']*8)
            self.assertEqual((len(engine.inputs),result.metrics.tool_calls,result.metrics.repair_count),(8,0,0))
            self.assertEqual(result.termination_reason,'final_output_failure')

    def test_normalization_inside_one_repair_does_not_add_repairs(self):
        bad=planned(plan(step('a','abs',doc(999))),'$')
        repaired=json.dumps({'CalculationPlan':plan(step('a','abs',doc(100))),'unit':'$'})
        result,engine=invoke(run_m,[bad,repaired])
        self.assertEqual(result.result.answer,100,result.history)
        self.assertEqual((len(engine.inputs),result.metrics.repair_count),(2,1))
        self.assertEqual(len([e for e in result.history if e['event']=='output_normalization']),2)

    def test_practical_mode_has_same_processing_without_detail_logs(self):
        raw=json.dumps({'CalculationPlan':plan(step('a','abs',doc(100))),'unit':'$'})
        for function in (run_p1_a,run_m):
            observed,e1=invoke(function,[raw])
            practical,e2=invoke(function,[raw],experiment=False)
            self.assertEqual(observed.result,practical.result)
            self.assertEqual(e1.inputs,e2.inputs)
            self.assertEqual(practical.history,[])
            self.assertEqual(practical.messages,[])
            self.assertEqual(practical.callback_counts,{})


if __name__=='__main__': unittest.main()
