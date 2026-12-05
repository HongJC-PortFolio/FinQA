"""4-5: concise PlanResponse prompt contract and explicit A/M output rules (synthetic, CPU only)."""
import copy
import json
import unittest
from pydantic import ValidationError
from agents.actions import PlanResponse, DirectResponse
from agents.harness import dumps
from agents.plan_once import planning_messages, prompt_schema, run_p1_a
from agents.prompt_policy import ANSWER_POLICY, PLAN_OUTPUT_RULES, PLAN_EXAMPLES, REACT_OUTPUT_RULES
from agents.strategies import run_m, run_p1_b
from agents.verification import _repair_schema
from agents.p0 import build_p0_prompt
from agents.p1 import build_p1_messages
from test_baselines import question, tool, final, plan, step, doc, const
from test_strategies import invoke, planned, direct

ANNOTATIONS = ('title', 'description', '$comment', 'examples')
NEW_RULES = ('never "planned_response"', 'never kind=table', 'unit is allowed only as a top-level field')


def walk(schema, path=()):
    """Yield (path, key) for every schema keyword, skipping property/definition names."""
    if isinstance(schema, list):
        for item in schema:
            yield from walk(item, path)
    elif isinstance(schema, dict):
        for key, value in schema.items():
            yield path, key
            if key in ('properties', '$defs', 'definitions', 'patternProperties'):
                for name, child in value.items():
                    yield from walk(child, path + (key, name))
            elif key not in ('default', 'const', 'enum'):
                yield from walk(value, path + (key,))


class PromptSchemaTests(unittest.TestCase):
    def assert_preserved(self, original, compact):
        if isinstance(original, list):
            self.assertEqual(len(original), len(compact))
            for a, b in zip(original, compact): self.assert_preserved(a, b)
        elif isinstance(original, dict):
            expected = {k for k in original if k not in ANNOTATIONS}
            self.assertEqual(expected, set(compact))
            for key in expected:
                if key in ('properties', '$defs', 'definitions', 'patternProperties'):
                    self.assertEqual(set(original[key]), set(compact[key]))
                    for name, child in original[key].items(): self.assert_preserved(child, compact[key][name])
                elif key in ('default', 'const', 'enum'):
                    self.assertEqual(original[key], compact[key])
                else:
                    self.assert_preserved(original[key], compact[key])
        else:
            self.assertEqual(original, compact)

    def test_annotations_removed_and_all_constraints_preserved(self):
        original = PlanResponse.model_json_schema()
        compact = prompt_schema()
        self.assertEqual(compact, _repair_schema(original))
        self.assertFalse([k for _, k in walk(compact) if k in ANNOTATIONS])
        self.assertTrue([k for _, k in walk(original) if k == 'title'])
        self.assert_preserved(original, compact)
        text = dumps(compact)
        for keyword in ('$defs', '$ref', 'discriminator', 'oneOf', 'additionalProperties', 'required',
                        'minItems', 'minLength', 'pattern', 'const', '"default":null'):
            self.assertIn(keyword, text)
        self.assertLess(len(text), len(dumps(original)))
        # The PlannedResponse title no longer appears as a title; the $defs/$ref name is structural.
        self.assertNotIn('"title"', text)
        self.assertEqual(set(compact['discriminator']['mapping']), {'plan', 'direct', 'insufficient_evidence'})

    def test_prompt_embeds_compact_schema_and_real_schema_is_unchanged(self):
        before = copy.deepcopy(PlanResponse.model_json_schema())
        content = planning_messages(question())[0]['content']
        self.assertIn('Schema: ' + dumps(prompt_schema()) + '\n', content)
        self.assertNotIn(dumps(before), content)
        self.assertEqual(PlanResponse.model_json_schema(), before)
        self.assertEqual(DirectResponse.model_json_schema()['title'], 'DirectResponse')


class PlanRulesTests(unittest.TestCase):
    def test_three_explicit_rules_present(self):
        self.assertIn('top-level kind is "plan", "direct", or "insufficient_evidence"', PLAN_OUTPUT_RULES)
        self.assertIn('A calculation plan uses top-level kind "plan", never "planned_response".', PLAN_OUTPUT_RULES)
        self.assertIn('A value taken from a table is still kind=document, never kind=table.', PLAN_OUTPUT_RULES)
        self.assertIn('unit is allowed only as a top-level field of a plan or direct response', PLAN_OUTPUT_RULES)
        self.assertIn('never put unit\ninside plan, steps, or any operand (including constant)', PLAN_OUTPUT_RULES)

    def test_existing_guidance_and_examples_kept(self):
        content = planning_messages(question())[0]['content']
        for text in (ANSWER_POLICY, PLAN_OUTPUT_RULES, 'binary add/subtract/multiply/divide/power/greater/less/',
                     'equal/max/min/log (argument, base), unary sqrt/abs', 'Do not round intermediate results.',
                     'document is an operand kind, never an operator.', 'A result may refer only to an EARLIER step.',
                     'Never reorder steps or create forward references.', 'Do not use a CalculationPlan wrapper'):
            self.assertIn(text, content)
        for example in PLAN_EXAMPLES:
            self.assertIn(json.dumps(example, separators=(',', ':')), PLAN_OUTPUT_RULES)
            PlanResponse.model_validate(example)
        self.assertEqual({e['kind'] for e in PLAN_EXAMPLES}, {'plan', 'direct', 'insufficient_evidence'})
        for forbidden in ('D00', 'D01', 'D02', 'D03', 'exe_ans', 'answer_text', 'is_percent', '1%'):
            self.assertNotIn(forbidden, PLAN_OUTPUT_RULES)

    def test_validation_unchanged_for_the_forms_the_rules_forbid(self):
        good = dict(kind='plan', plan=plan(step('s1', 'divide', doc(24), const(2))), unit='$')
        PlanResponse.model_validate(good)
        bad = [dict(good, kind='planned_response'),
               dict(good, plan=plan(step('s1', 'divide', dict(doc(24), kind='table'), const(2)))),
               dict(good, plan=dict(good['plan'], unit='%')),
               dict(good, plan=plan(step('s1', 'divide', doc(24), dict(const(2), unit='euro')))),
               dict(kind='insufficient_evidence', unit='$')]
        for value in bad:
            with self.assertRaises(ValidationError): PlanResponse.model_validate(value)

    def test_other_prompts_do_not_receive_plan_rules(self):
        for prompt in (build_p0_prompt(question()), build_p1_messages(question())[0]['content'], REACT_OUTPUT_RULES):
            for rule in NEW_RULES:
                self.assertNotIn(rule, prompt)


class SharedInitialPromptTests(unittest.TestCase):
    def test_a_and_m_send_identical_initial_plan_prompt(self):
        script = [planned(plan(step('s1', 'subtract', doc(120), doc(100))), '$')]
        a, engine_a = invoke(run_p1_a, script)
        m, engine_m = invoke(run_m, script)
        self.assertEqual(engine_a.inputs[0][0], planning_messages(question())[0])
        self.assertEqual(engine_a.inputs[0][:2], engine_m.inputs[0][:2])
        self.assertEqual(engine_a.inputs[0], engine_m.inputs[0])
        # A: search+read+execute_plan; M additionally runs check_inputs (unchanged existing policy).
        for result, tools in ((a, 3), (m, 4)):
            self.assertEqual((result.result.status, result.result.answer, result.result.unit), ('answered', 20, '$'))
            self.assertEqual((result.metrics.llm_calls, result.metrics.tool_calls, result.metrics.repair_count), (1, tools, 0))

    def test_m_repair_keeps_per_kind_contract_and_one_repair(self):
        result, engine = invoke(run_m, [direct(999), direct(100)])
        self.assertEqual(len(engine.inputs), 2)
        self.assertEqual(result.metrics.repair_count, 1)
        self.assertEqual(engine.inputs[1][0], planning_messages(question())[0])
        repair = engine.inputs[1][-1]['content']
        self.assertIn('ONE REPAIR ONLY', repair)
        self.assertIn(dumps(_repair_schema(DirectResponse.model_json_schema())), repair)
        for rule in NEW_RULES:
            self.assertNotIn(rule, repair)

    def test_b_react_prompt_has_no_plan_rules(self):
        script = [tool('read_evidence', evidence_id='table_20'), final(100, unit='$', evidence_ids=['table_20'])]
        result, engine = invoke(run_p1_b, script)
        self.assertNotIn(PLAN_OUTPUT_RULES, engine.inputs[0][0]['content'])
        self.assertNotIn('Schema: ' + dumps(prompt_schema()), engine.inputs[0][0]['content'])


if __name__ == '__main__': unittest.main()
