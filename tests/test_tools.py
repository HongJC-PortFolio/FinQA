"""CPU-only common tool tests using synthetic evidence; no dataset access."""

import json
import unittest

from agents.schemas import AgentResult, CalculationPlan, QuestionInput
from agents.tools import search_evidence, read_evidence, execute_plan, check_inputs
from agents.tools.numbers import parse_number, extract_numbers, canonical_unit, explicit_unit_label
from experiments.retrieval_fusion.retrieval_methods import Condition, build_index, search


def question():
    return QuestionInput(qid='synthetic', question='revenue 2023', table=[
        {'id': 'table_9', 'cells': ['Year', '2023', '2024']},
        {'id': 'table_20', 'cells': ['Revenue', '$100', '$120']},
        {'id': 'table_25', 'cells': ['Cost', '$50', '$60']},
    ], text=[
        {'id': 'text_8', 'part': 'pre', 'sent': 'Revenue is summarized below.'},
        {'id': 'text_2', 'part': 'pre', 'sent': 'The rate is 5% and margin is .455.'},
        {'id': 'text_7', 'part': 'post', 'sent': 'Profit is 20 USD.'},
        {'id': 'text_1', 'part': 'post', 'sent': 'Cost is 10 EUR.'},
        {'id': 'text_4', 'part': 'post', 'sent': 'Loss was (1,200.50) dollars.'},
    ])


def const(value): return {'kind': 'constant', 'value': value}
def doc(value, eid='table_20'): return {'kind': 'document', 'value': value, 'evidence_id': eid}
def ref(sid): return {'kind': 'result', 'step_id': sid}
def step(sid, op, *operands): return {'step_id': sid, 'operator': op, 'operands': list(operands)}
def plan(*steps): return {'steps': list(steps)}
def final(answer, unit=None): return AgentResult(status='answered', answer=answer, unit=unit)


class ToolTests(unittest.TestCase):
    def test_search_exact_r5_and_fixed_k_interface(self):
        q = question()
        q.text.extend(type(q.text[0])(id=f'extra_{i}', part='post', sent='revenue 2023') for i in range(15))
        before = q.model_dump()
        expected, _ = search(build_index(q, Condition(4, 4)), q.question)
        actual = search_evidence(q)
        self.assertEqual(actual, [h.evidence for h in expected[:10]])
        self.assertEqual(len(actual), 10)
        self.assertEqual(set(actual[0].model_dump()), {'evidence_id', 'source_type', 'raw_content'})
        self.assertEqual(q.model_dump(), before)
        with self.assertRaises(TypeError): search_evidence(q, top_k=1)

    def test_read_table_original_header_and_units_no_neighbor_rows(self):
        q = question()
        result = read_evidence(q, 'table_20')
        self.assertEqual(result.evidence.raw_content, ['Revenue', '$100', '$120'])
        self.assertEqual(result.header.evidence_id, 'table_9')
        self.assertEqual(result.context, [])
        self.assertTrue(any(u.evidence_id == 'table_20' and u.unit == '$' for u in result.units))
        result.evidence.raw_content.append('copy')
        self.assertEqual(len(q.table[1].cells), 3)

    def test_read_pre_post_boundaries_and_original_order(self):
        q = question()
        self.assertEqual([e.evidence_id for e in read_evidence(q, 'text_2').context], ['text_8'])
        self.assertEqual([e.evidence_id for e in read_evidence(q, 'text_7').context], ['text_1'])
        self.assertEqual([e.evidence_id for e in read_evidence(q, 'text_1').context], ['text_7', 'text_4'])
        self.assertEqual([e.evidence_id for e in read_evidence(q, 'text_4').context], ['text_1'])

    def test_read_no_header_and_unknown_id(self):
        q = question()
        q.table = q.table[1:]
        result = read_evidence(q, 'table_25')
        self.assertIsNone(result.header)
        self.assertEqual(result.issues[0].code, 'header_unavailable')
        result = read_evidence(q, 'missing')
        self.assertIsNone(result.evidence)
        self.assertEqual(result.issues[0].code, 'unknown_evidence')

    def test_parse_literals_and_preserved_units(self):
        cases = [('-12', -12, None), ('+.455', .455, None), ('−.455', -.455, None),
            ('1,234.50', 1234.5, None), ('($1,234.50)', -1234.5, '$'),
            ('$-12', -12, '$'), ('5%', 5, '%'), ('5 percent', 5, '%'),
            ('2 million', 2, 'million'), ('2 USD millions', 2, '$ million'),
            ('100 EUR', 100, 'eur'), ('¥100', 100, '¥')]
        for raw, value, unit in cases:
            with self.subTest(raw=raw):
                parsed = parse_number(raw)
                self.assertEqual((parsed.raw, parsed.value, parsed.unit), (raw, value, unit))
        self.assertNotEqual(parse_number('5%').value, .05)

    def test_invalid_literals_and_no_partial_match(self):
        for raw in ('1,23', '--5', '(-5)', '(5', '5)', 'nan', 'Infinity', 'profit 5', '12abc', '1..2'):
            with self.subTest(raw=raw), self.assertRaises(ValueError): parse_number(raw)
        values = [n.value for n in extract_numbers('Amounts 1,234 and 12345; malformed 1,23; abc100def.')]
        self.assertEqual(values, [1234, 12345])
        self.assertEqual([n.value for n in extract_numbers('Rate 5% and .455.')], [5, .455])

    def test_explanatory_parenthesis_numbers_extracted(self):
        def values(text): return [(n.value, n.unit) for n in extract_numbers(text)]
        # Existing literals keep value, sign and unit.
        for text, expected in (('100', [(100, None)]), ('$100', [(100, '$')]), ('(100)', [(-100, None)]),
                               ('($100)', [(-100, '$')]), ('(100 million)', [(-100, 'million')]),
                               ('(10%)', [(-10, '%')]), ('-100', [(-100, None)])):
            with self.subTest(text=text):
                self.assertEqual(values(text), expected)
        # A number closing an explanatory parenthesis is no longer dropped; no word list is involved.
        for text, expected in (('(approximately $100)', [(100, '$')]), ('( approximately $ 100 )', [(100, '$')]),
                               ('(about $100)', [(100, '$')]), ('(equivalent to $100)', [(100, '$')]),
                               ('(approximately $1,000.50)', [(1000.5, '$')]), ('(approximately 10%)', [(10, '%')]),
                               ('(approximately -100)', [(-100, None)]), ('(roughly 2 million)', [(2, 'million')]),
                               ('(zzz qqq $7)', [(7, '$')]), ('Price (approximately $ 1029 ) .', [(1029, '$')])):
            with self.subTest(text=text):
                self.assertEqual(values(text), expected)
        # Several parentheses, mixed with accounting negatives; order kept, no duplicates.
        self.assertEqual(values('Revenue 50 (about $5) and cost (20) (approximately $7) and ($3).'),
                         [(50, None), (5, '$'), (-20, None), (7, '$'), (-3, '$')])

    def test_explanatory_parenthesis_keeps_strict_rejections(self):
        for text in ('100)', 'value 100)', '(approximately $1,00)', '(approximately --100)', '(approximately $)',
                     '(approximately nan)', '(approximately 1..2)', '(USD 100)', '(in millions 100)',
                     '(2019: $100)', '(outer (approximately $100))', ') x (approximately 100)',
                     '(approximately 100) shares'):
            with self.subTest(text=text):
                self.assertEqual(extract_numbers(text), [])
        # A prefix holding digits is ambiguous: the standalone 3 was already extracted, 100) stays rejected.
        self.assertEqual([n.value for n in extract_numbers('(note 3 and 100)')], [3])
        for raw in ('(approximately $100)', '$100)', '(-5)', '(5', '5)'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_number(raw)  # Single-literal contract unchanged.
        self.assertEqual([n.value for n in extract_numbers('Amounts 1,234 and 12345; malformed 1,23; abc100def.')],
                         [1234, 12345])

    def test_explanatory_parenthesis_value_matches_in_check_inputs(self):
        q = QuestionInput(qid='synthetic', question='price', table=[], text=[
            {'id': 'text_3', 'part': 'pre', 'sent': 'The remaining amount ( approximately $ 1029 ) may be used.'},
            {'id': 'text_5', 'part': 'pre', 'sent': 'The charge was (250) in total.'}])
        result = check_inputs(q, plan(step('a', 'abs', doc(1029, 'text_3'))), ['text_3'], final(1029, '$'))
        self.assertNotIn('value_mismatch', {e.code for e in result.issues}, result.issues)
        # Strict comparisons unchanged: sign and nearby values still mismatch.
        for value, eid in ((-1029, 'text_3'), (1029.5, 'text_3'), (250, 'text_5')):
            with self.subTest(value=value):
                result = check_inputs(q, plan(step('a', 'abs', doc(value, eid))), [eid], final(abs(value)))
                self.assertIn('value_mismatch', {e.code for e in result.issues})

    def test_dollar_aliases_and_other_currencies_unchanged(self):
        for label in ('$', 'dollar', 'dollars', 'USD', 'usd'):
            with self.subTest(label=label):
                self.assertEqual(canonical_unit(label), '$')
        self.assertEqual(canonical_unit('USD million'), '$ million')
        self.assertEqual(explicit_unit_label('dollars in millions'), '$ million')
        for label in ('EUR', 'GBP', 'JPY', '€', '£', '¥', 'euro', 'pound', 'yen'):
            with self.subTest(label=label):
                self.assertEqual(canonical_unit(label), label.lower())

    def test_d07_ratio_percent_final_comparison_preserves_records(self):
        cases = [(False, 10, '%', set()), (True, .1, None, set()),
                 (False, .1, '%', {'final_unit_mismatch'}),
                 (False, 10, None, {'answer_mismatch'})]
        for percent_result, answer, unit, expected_errors in cases:
            with self.subTest(percent_result=percent_result, answer=answer, unit=unit):
                q = question()
                q.table[1].cells = ['Value', '10%'] if percent_result else ['Value', '$1', '$10']
                p = plan(step('s', 'abs', doc(10))) if percent_result else plan(step('s', 'divide', doc(1), doc(10)))
                execution = execute_plan(p)
                result = final(answer, unit)
                before_execution, before_result = execution.model_dump(), result.model_dump()
                checked = check_inputs(q, p, ['table_20'], result, execution=execution)
                self.assertEqual({issue.code for issue in checked.issues}, expected_errors)
                self.assertEqual(checked.status, 'invalid' if expected_errors else 'valid')
                self.assertEqual(execution.model_dump(), before_execution)
                self.assertEqual(checked.execution.model_dump(), before_execution)
                self.assertEqual(result.model_dump(), before_result)

    def test_d07_unlabeled_divide_ratio_to_percent_stays_partial_without_error(self):
        q = question()
        q.table[1].cells = ['Payments', '453815', '3450152']
        div_plan = plan(step('s1', 'divide', doc(453815), doc(3450152)))
        ratio = 453815 / 3450152
        ok = check_inputs(q, div_plan, ['table_20'], final(ratio * 100, 'percent'))
        self.assertEqual(ok.status, 'partial')
        self.assertNotIn('answer_mismatch', {i.code for i in ok.issues})
        self.assertIn('final_unit_unverifiable', {i.code for i in ok.issues})

        no_unit = check_inputs(q, div_plan, ['table_20'], final(ratio * 100, None))
        self.assertEqual(no_unit.status, 'invalid')
        self.assertIn('answer_mismatch', {i.code for i in no_unit.issues})

        add_plan = plan(step('s1', 'add', doc(453815), doc(3450152)))
        add_scaled = check_inputs(q, add_plan, ['table_20'], final((453815 + 3450152) * 100, '%'))
        self.assertEqual(add_scaled.status, 'invalid')
        self.assertIn('answer_mismatch', {i.code for i in add_scaled.issues})

    def test_all_allowed_operations(self):
        cases = [('add', [3, 2], 5), ('subtract', [3, 2], 1), ('multiply', [3, 2], 6),
            ('divide', [3, 2], 1.5), ('power', [3, 2], 9), ('greater', [3, 2], 'yes'),
            ('less', [3, 2], 'no'), ('equal', [3, 3], 'yes'), ('max', [3, 2], 3),
            ('min', [3, 2], 2), ('log', [8, 2], 3), ('sqrt', [9], 3), ('abs', [-3], 3)]
        for op, args, expected in cases:
            with self.subTest(op=op):
                result = execute_plan(CalculationPlan.model_validate(plan(step('s', op, *map(const, args)))))
                self.assertEqual(result.status, 'ok')
                self.assertEqual(result.result, expected)
                self.assertEqual(result.steps[0].inputs, args)
                AgentResult(status='answered', answer=result.result)

    def test_multistep_reuse_no_rounding_and_boolean_not_numeric(self):
        result = execute_plan(plan(step('a', 'divide', const(1), const(3)),
                                   step('b', 'add', ref('a'), ref('a'))))
        self.assertEqual(result.result, 1/3 + 1/3)
        result = execute_plan(plan(step('a', 'greater', const(2), const(1)), step('b', 'add', ref('a'), const(1))))
        self.assertEqual(result.steps[0].result, 'yes')
        self.assertIn('nonnumeric_input', {e.code for e in result.issues})

    def test_execution_domain_and_numeric_limits(self):
        cases = [('divide', [1, 0]), ('sqrt', [-1]), ('log', [0, 2]), ('log', [2, 1]),
                 ('log', [2, -1]), ('power', [-1, .5]), ('power', [0, -1]),
                 ('multiply', [1e308, 1e308]), ('power', [2, 10**9])]
        for op, args in cases:
            with self.subTest(op=op, args=args):
                result = execute_plan(plan(step('s', op, *map(const, args))))
                self.assertEqual(result.status, 'error')
                self.assertIsNone(result.result)
                self.assertTrue(result.issues)

    def test_invalid_schema_operator_arity_refs_and_duplicates(self):
        cases = [plan(step('a', 'eval', const(1))), plan(step('a', 'add', const(1))),
            plan(step('a', 'abs', ref('a'))), plan(step('a', 'abs', ref('missing'))),
            plan(step('a', 'abs', ref('b')), step('b', 'abs', const(1))),
            plan(step('a', 'abs', const(1)), step('a', 'abs', const(2))),
            plan(step('a', 'abs', const(True))), plan(step('a', 'abs', const(float('inf')))),
            plan(step('a', 'abs', const(float('nan')))), {'steps': [], 'code': 'bad'}]
        for value in cases:
            with self.subTest(value=value): self.assertEqual(execute_plan(value).status, 'error')

    def test_failed_dependency_and_independent_steps_continue(self):
        result = execute_plan(plan(step('a', 'divide', const(1), const(0)),
            step('b', 'add', ref('a'), const(2)), step('c', 'add', const(1), const(2))))
        self.assertEqual([s.status for s in result.steps], ['error', 'blocked', 'ok'])
        self.assertEqual(result.steps[2].result, 3)
        self.assertIsNone(result.result)

    def test_valid_document_plan_and_final_result(self):
        q = question()
        result = check_inputs(q, plan(step('a', 'add', doc(100), doc(50, 'table_25'))),
                              ['table_20', 'table_25'], final(150, '$'))
        self.assertEqual(result.status, 'valid', result.issues)
        self.assertEqual(result.issues, [])
        self.assertEqual(result.repair_context['question'], q.question)

    def test_evidence_unknown_not_provided_and_numeric_mismatch_collected(self):
        result = check_inputs(question(), plan(step('a', 'add', doc(10), doc(3, 'missing'))), [], final(13))
        codes = {e.code for e in result.issues}
        self.assertTrue({'evidence_not_provided', 'value_mismatch', 'unknown_evidence'} <= codes)
        self.assertEqual(result.status, 'invalid')
        self.assertTrue(any(e.details.get('candidates') for e in result.issues))

    def test_partial_numeric_and_percent_ratio_rejected(self):
        for value in (10, 1):
            result = check_inputs(question(), plan(step('a', 'abs', doc(value))), ['table_20'], final(value, '$'))
            self.assertIn('value_mismatch', {e.code for e in result.issues})
        result = check_inputs(question(), plan(step('a', 'abs', doc(.05, 'text_2'))), ['text_2'], final(.05))
        self.assertIn('value_mismatch', {e.code for e in result.issues})

    def test_unit_mismatch_and_final_mismatch(self):
        result = check_inputs(question(), plan(step('a', 'add', doc(20, 'text_7'), doc(10, 'text_1'))),
                              ['text_7', 'text_1'], final(999, 'USD'))
        self.assertTrue({'unit_mismatch', 'answer_mismatch'} <= {e.code for e in result.issues})
        result = check_inputs(question(), plan(step('a', 'abs', doc(100))), ['table_20'], final(100, 'EUR'))
        self.assertIn('final_unit_mismatch', {e.code for e in result.issues})

    def test_constants_cannot_bypass_provenance_checks(self):
        result = check_inputs(question(), plan(step('a', 'add', const(100), const(50))), [], final(150))
        self.assertEqual(result.execution.result, 150)
        self.assertEqual(result.status, 'partial')
        self.assertEqual(sum(e.code == 'constant_provenance_unverifiable' for e in result.issues), 2)

    def test_conversion_is_explicit_and_not_certified_by_constants(self):
        result = check_inputs(question(), plan(step('a', 'divide', doc(5, 'text_2'), const(100))), ['text_2'], final(.05))
        self.assertEqual(result.execution.result, .05)
        self.assertEqual(result.status, 'partial')
        self.assertNotIn('value_mismatch', {e.code for e in result.issues})

    def test_unit_ambiguity_unknown_and_dependency_validation(self):
        q = question()
        q.text[0].sent = 'Values are 5 USD and 5 EUR.'
        result = check_inputs(q, plan(step('a', 'abs', doc(5, 'text_8'))), ['text_8'], final(5))
        self.assertEqual(result.status, 'partial')
        self.assertIn('ambiguous_value_unit', {e.code for e in result.issues})
        result = check_inputs(q, plan(step('a', 'abs', doc(99)), step('b', 'abs', ref('a'))), ['table_20'], final(99))
        self.assertIn('dependency_validation_blocked', {e.code for e in result.issues})

    def test_execution_errors_all_collected_and_downstream_blocked(self):
        result = check_inputs(question(), plan(step('a', 'divide', doc(100), const(0)),
            step('b', 'sqrt', ref('a')), step('c', 'log', const(-1), const(1))), ['table_20'], final(1))
        codes = {e.code for e in result.issues}
        self.assertTrue({'division_by_zero', 'domain_error', 'dependency_failed', 'final_validation_blocked'} <= codes)
        self.assertEqual(result.status, 'invalid')

    def test_ratio_and_comparison_outputs(self):
        q = question()
        result = check_inputs(q, plan(step('a', 'divide', doc(100), doc(50, 'table_25'))), ['table_20', 'table_25'], final(2))
        self.assertEqual(result.status, 'valid', result.issues)
        result = check_inputs(q, plan(step('a', 'greater', doc(100), doc(50, 'table_25'))), ['table_20', 'table_25'], final('yes'))
        self.assertEqual(result.status, 'valid', result.issues)

    def test_roundtrip_missing_final_and_invalid_final(self):
        p = plan(step('a', 'abs', doc(100)))
        result = check_inputs(question(), p, ['table_20'])
        self.assertEqual(result.status, 'partial')
        self.assertEqual(type(result).model_validate_json(result.model_dump_json()), result)
        result = check_inputs(question(), p, ['table_20'], {'status': 'answered', 'answer': True})
        self.assertEqual(result.status, 'invalid')
        result = check_inputs(question(), p, ['table_20'], AgentResult(status='failed', answer=None))
        self.assertEqual(result.status, 'partial')

    def test_explicit_unit_header_requires_delivery_and_preserves_scale(self):
        q = question()
        q.table[0].cells = ['', 'USD millions', 'EUR']
        q.table[1].cells = ['Revenue', '2', '3']
        result = check_inputs(q, plan(step('a', 'abs', doc(2))), ['table_20', 'table_9'], final(2, 'USD million'))
        self.assertEqual(result.status, 'valid', result.issues)
        result = check_inputs(q, plan(step('a', 'abs', doc(2))), ['table_20'], final(2, 'USD million'))
        self.assertEqual(result.status, 'partial')
        self.assertIn('unit_context_not_provided', {e.code for e in result.issues})
        result = check_inputs(q, plan(step('a', 'abs', doc(2000000))), ['table_20', 'table_9'], final(2000000, 'USD'))
        self.assertIn('value_mismatch', {e.code for e in result.issues})

    def test_table_description_unit_is_observation_with_original_id(self):
        q = question()
        q.text[0].sent = 'Revenue in millions is shown below.'
        result = read_evidence(q, 'table_20')
        self.assertEqual([e.evidence_id for e in result.context], ['text_8'])
        self.assertTrue(any(u.evidence_id == 'text_8' and u.unit == 'million' for u in result.units))

    def test_period_accounting_suffix_and_ambiguous_numeric_boundaries(self):
        self.assertEqual([(n.value, n.unit) for n in extract_numbers('Loss was (1,200.50) dollars.')], [(-1200.5, '$')])
        self.assertEqual(extract_numbers('12/31/2023 and 2023-2024'), [])
        with self.assertRaises(ValueError): parse_number('9007199254740993.1')

    def test_nonfinite_diagnostics_are_json_safe(self):
        result = check_inputs(question(), plan(step('a', 'abs', const(float('nan')))), [], final(1))
        self.assertEqual(result.status, 'invalid')
        json.dumps(result.model_dump(), allow_nan=False)
        self.assertEqual(result.repair_context['plan']['steps'][0]['operands'][0]['value'], {'invalid_number': 'nan'})

    def test_blocked_step_still_reports_independent_zero_divisor(self):
        result = execute_plan(plan(step('a', 'sqrt', const(-1)), step('b', 'divide', ref('a'), const(0))))
        self.assertTrue({'dependency_failed', 'division_by_zero'} <= {e.code for e in result.steps[1].issues})

    def test_large_integer_sign_precision_and_resource_diagnostics(self):
        value = 123456789012345678901234567890123456789
        self.assertEqual(parse_number(f'-{value}').value, -value)
        self.assertEqual(parse_number(f'({value})').value, -value)
        result = check_inputs(question(), plan(step('a', 'abs', const(10**5000))), [], final(0))
        self.assertEqual(result.status, 'invalid')
        json.dumps(result.model_dump(), allow_nan=False)


if __name__ == '__main__': unittest.main()
