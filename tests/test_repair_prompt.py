"""4-2: readable repair instructions without dropping contracts or evidence context."""
import copy
import json
import unittest
from agents.actions import PlanArgs, CheckArgs, FinalAction, PlannedResponse, DirectResponse, InsufficientResponse
from agents.harness import Session, dumps
from agents.verification import _repair_schema, _repair_prompt
from agents.strategies import run_p1_b, run_m
from experiments.retrieval.retrieval_methods import original_evidence
from test_baselines import question, Clock, FakeEngine, tool, final, plan, step, doc
from test_strategies import invoke, planned, direct


class RepairPromptTests(unittest.TestCase):
    def test_each_contract_is_preserved_without_annotations(self):
        def compare(original, compact):
            if isinstance(original,list):
                self.assertEqual(len(original),len(compact))
                for a,b in zip(original,compact):compare(a,b)
            elif isinstance(original,dict):
                for key,value in original.items():
                    if key in ('title','description','$comment','examples'):continue
                    self.assertIn(key,compact)
                    if key in ('properties','$defs','definitions','patternProperties'):
                        self.assertEqual(set(value),set(compact[key]))
                        for name,child in value.items():compare(child,compact[key][name])
                    elif key in ('default','const','enum'):self.assertEqual(value,compact[key])
                    else:compare(value,compact[key])
            else:self.assertEqual(original,compact)
        for cls in (PlanArgs,CheckArgs,FinalAction,PlannedResponse,DirectResponse,InsufficientResponse):
            schema=cls.model_json_schema()
            saved=copy.deepcopy(schema)
            compact=_repair_schema(schema)
            compare(schema,compact)
            self.assertEqual(schema,saved)
            self.assertLess(len(dumps(compact)),len(dumps(schema)))

    def test_failures_target_fields_and_contract_are_separate(self):
        session=Session(question(),FakeEngine([],Clock()),[])
        session.provided={'table_20'}
        target={'plan':plan(step('a','abs',doc(999)))}
        issues=[dict(code='value_mismatch',step_id='a',operand_index=0,evidence_id='table_20',
                     status='error',message='Selected value is absent.',details={'selected_value':999})]
        text=_repair_prompt(session,{'issues':issues},target,PlanArgs.model_json_schema())
        for token in ('FAILURES AND AFFECTED FIELDS','CURRENT TARGET','REQUIRED RESPONSE FORMAT',
                      'Top-level fields: plan. Required: plan.',dumps(issues[0]),dumps(target),
                      'ENTIRE corrected response','Do not search, read more evidence, use outside knowledge'):
            self.assertIn(token,text)
        self.assertNotIn(question().question,text)
        self.assertNotIn('$100',text)

    def test_actual_b_and_m_repair_context_retains_original_evidence(self):
        cases=[(run_p1_b,[tool('read_evidence',evidence_id='table_20'),
            tool('execute_plan',plan=plan(step('a','abs',doc(999)))),
            json.dumps({'plan':plan(step('a','abs',doc(100)))}),final(100,unit='$',evidence_ids=['table_20'])],PlanArgs),
            (run_m,[planned(plan(step('a','abs',doc(999))),'$'),planned(plan(step('a','abs',doc(100))),'$')],PlannedResponse),
            (run_m,[direct(999),direct(100)],DirectResponse),
            (run_p1_b,[tool('read_evidence',evidence_id='table_20'),final(99,unit='$',evidence_ids=['table_20']),
                       final(100,unit='$',evidence_ids=['table_20'])],FinalAction),
            (run_p1_b,[tool('read_evidence',evidence_id='table_20'),
                tool('check_inputs',final_result={'status':'answered','answer':99,'unit':'$','evidence_ids':['table_20']}),
                json.dumps({'final_result':{'status':'answered','answer':100,'unit':'$','evidence_ids':['table_20']}}),
                final(100,unit='$',evidence_ids=['table_20'])],CheckArgs)]
        for function,script,cls in cases:
            with self.subTest(contract=cls.__name__):
                result,engine=invoke(function,script)
                self.assertEqual(result.result.answer,100,result.history)
                messages=next(m for m in engine.inputs if m[-1]['content'].startswith('ONE REPAIR ONLY'))
                current=messages[-1]['content']
                history=dumps(messages[:-1])
                self.assertIn(question().question,history)
                self.assertIn('$100',history)
                self.assertIn('table_20',current)
                contract=json.loads(current.split('Contract (annotations removed; constraints retained):\n')[1])
                self.assertEqual(contract,_repair_schema(cls.model_json_schema()))
                self.assertEqual(result.metrics.repair_count,1)
                self.assertLessEqual(result.metrics.llm_calls,8)
                self.assertLessEqual(result.metrics.tool_calls,8)
                self.assertTrue(result.callback_counts['matches_engine_and_tools'])
                self.assertTrue(any(e['event']=='repair_llm' and e['issues'] for e in result.history))
                self.assertTrue(any(e['event']=='repair_cost' for e in result.history))

    def test_representative_plan_repair_is_shorter_than_old_payload(self):
        session=Session(question(),FakeEngine([],Clock()),[])
        evidence=original_evidence(question())
        session.provided={e.evidence_id for e in evidence}
        target={'plan':plan(step('a','abs',doc(999)))}
        report={'issues':[dict(code='value_mismatch',message='Selected value is absent.',evidence_id='table_20')]}
        schema=PlanArgs.model_json_schema()
        old=dumps({'repair_request':dict(question=session.question.question,qid=session.question.qid,
            evidence=[e.model_dump() for e in evidence],target=target,errors=report['issues'],response_schema=schema,
            instruction='This is the only automatic repair for this question. Correct the entire target. No searches or reads. Use only the evidence already provided. Return only the required JSON; no tools.')})
        new=_repair_prompt(session,report,target,schema)
        self.assertLess(len(new),len(old))


if __name__=='__main__':unittest.main()
