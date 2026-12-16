"""Strategy-B independent repair diagnostic, Phase 1: synthetic data, injection, R0/R1/R2 inputs.

CPU only. No model call, no FinQA dev/eval file is opened.
"""

import builtins
from collections import Counter
import importlib.util
import json
import re
import unittest
from unittest.mock import patch

from agents.actions import PlannedResponse
from agents.constrained_decoding import calculator_arity, schema_json
from agents.schemas import QuestionInput
from agents.tools.execute_plan import execute_plan
from agents.tools.numbers import extract_numbers, same_number
from agents.verification_variants import PlannedOrInsufficientResponse, repair_setup
from experiments.repair_diagnostic import feedback as F
from experiments.repair_diagnostic import scoring as SC
from experiments.repair_diagnostic import synthetic as S

ITEMS = S.build_dataset()
BY_GROUP = {g: [i for i in ITEMS if i.group == g] for g in S.GROUPS}


def document_cells(item):
    """(evidence_id, value) pairs present in the evidence, via the existing parser."""
    out = []
    for row in item.question['table']:
        for c in row['cells'][1:]:
            out += [(row['id'], n.value) for n in extract_numbers(c)]
    for t in item.question['text']:
        out += [(t['id'], n.value) for n in extract_numbers(t['sent'])]
    return out


def in_evidence(item, eid, value):
    return any(e == eid and same_number(v, value) for e, v in document_cells(item))


def step_diff(a, b):
    """Positions that differ between two resolved plans (step count, operator, operand or unit)."""
    sa, sb = a['plan']['steps'], b['plan']['steps']
    diffs = [('unit',)] if a['unit'] != b['unit'] else []
    if len(sa) != len(sb):
        return diffs + [('steps', len(sa), len(sb))]
    for k, (x, y) in enumerate(zip(sa, sb)):
        if x['operator'] != y['operator']:
            diffs.append(('operator', k))
        if x['operands'] != y['operands']:
            if sorted(map(json.dumps, x['operands'])) == sorted(map(json.dumps, y['operands'])):
                diffs.append(('order', k))
            else:
                diffs += [('operand', k, j) for j, (p, q) in enumerate(zip(x['operands'], y['operands'])) if p != q]
    return diffs


class DatasetTests(unittest.TestCase):
    def test_counts_ids_and_reproducibility(self):                          # CPU 1-3
        self.assertEqual(len(ITEMS), 70)
        self.assertEqual(Counter(i.group for i in ITEMS), {g: 10 for g in S.GROUPS})
        self.assertEqual(len({i.qid for i in ITEMS}), 70)
        self.assertEqual(S.dataset_sha256(S.build_dataset()), S.dataset_sha256(ITEMS))
        self.assertNotEqual(S.dataset_sha256(S.build_dataset(S.SEED + 1)), S.dataset_sha256(ITEMS))

    def test_question_ids_do_not_reveal_group(self):
        order = [i.group for i in ITEMS]
        self.assertGreater(sum(a != b for a, b in zip(order, order[1:])), 40)
        for item in ITEMS:
            self.assertRegex(item.qid, r'^RD\d{3}$')

    def test_schema_compatibility(self):                                   # CPU 4
        for item in ITEMS:
            QuestionInput.model_validate(item.question)
            for response in (item.initial_response, item.reference_response):
                PlannedResponse.model_validate(response)
                PlannedOrInsufficientResponse.model_validate(response)

    def test_reference_executes_and_matches_independent_expectation(self):  # CPU 5-6
        for item in ITEMS:
            run = execute_plan(item.reference_response['plan'])
            self.assertEqual(run.status, 'ok', item.qid)
            self.assertAlmostEqual(run.result, item.expected['value'], delta=1e-9 * max(1, abs(item.expected['value'])))
            for st in item.reference_response['plan']['steps']:
                for o in st['operands']:
                    if o['kind'] == 'document':
                        self.assertTrue(in_evidence(item, o['evidence_id'], o['value']), item.qid)

    def test_single_and_multi_step_mix(self):
        for group, items in BY_GROUP.items():
            self.assertEqual(Counter(i.multi_step for i in items), {True: 5, False: 5}, group)
            self.assertEqual(sorted(Counter(i.layout for i in items).values()), [3, 3, 4], group)
            self.assertGreaterEqual(len({i.template for i in items}), 3, group)


class InjectionTests(unittest.TestCase):
    def test_controls_are_unchanged_and_errors_change_exactly_one_thing(self):   # CPU 7-8
        for item in BY_GROUP['control']:
            self.assertEqual(item.initial_response, item.reference_response)
            self.assertIsNone(item.error)
        for group in S.ERROR_TYPES:
            for item in BY_GROUP[group]:
                diffs = step_diff(item.reference_response, item.initial_response)
                self.assertEqual(len(diffs), 1, (item.qid, diffs))
                run = execute_plan(item.initial_response['plan'])
                self.assertFalse(run.status == 'ok' and SC._close(run.result, item.expected['value']), item.qid)

    def test_injection_matches_its_type(self):                                   # CPU 9
        for item in BY_GROUP['year_selection'] + BY_GROUP['item_selection']:
            e = item.error
            op = item.initial_response['plan']['steps'][e['step_index']]['operands'][e['operand_index']]
            self.assertTrue(in_evidence(item, op['evidence_id'], op['value']), item.qid)   # value exists in evidence
            if item.group == 'year_selection':
                self.assertEqual(e['original']['item'], e['injected']['item'])
                self.assertNotEqual(e['original']['year'], e['injected']['year'])
                self.assertNotIn(str(e['injected']['year']), item.question['question'])
            else:
                self.assertEqual(e['original']['year'], e['injected']['year'])
                self.assertNotEqual(e['original']['item'], e['injected']['item'])
        for item in BY_GROUP['formula']:
            self.assertEqual(step_diff(item.reference_response, item.initial_response)[0][0], 'operator')
            self.assertIn(item.initial_response['plan']['steps'][item.error['step_index']]['operator'], calculator_arity())
        for item in BY_GROUP['operand_order']:
            kind, k = step_diff(item.reference_response, item.initial_response)[0]
            self.assertEqual(kind, 'order')
            self.assertIn(item.initial_response['plan']['steps'][k]['operator'], ('subtract', 'divide'))
        for item in BY_GROUP['unit_scale']:
            ref_docs = [o for st in item.reference_response['plan']['steps'] for o in st['operands'] if o['kind'] == 'document']
            bad_docs = [o for st in item.initial_response['plan']['steps'] for o in st['operands'] if o['kind'] == 'document']
            self.assertEqual(ref_docs, bad_docs, item.qid)                       # same evidence values
            self.assertEqual(item.reference_response['unit'], item.initial_response['unit'])
            self.assertNotIn(item.reference_response['unit'], ('%', None))       # no ratio/percent equivalence injected
        for item in BY_GROUP['value_not_in_evidence']:
            e = item.error
            op = item.initial_response['plan']['steps'][e['step_index']]['operands'][e['operand_index']]
            self.assertFalse(any(same_number(v, op['value']) for _, v in document_cells(item)), item.qid)


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.cases = {(i.qid, c): F.build_case(i, c)[0] for i in ITEMS for c in F.CONDITIONS}

    def test_conditions_differ_only_by_the_diagnostic_block(self):              # CPU 13
        for item in ITEMS:
            r0, r1, r2 = (self.cases[(item.qid, c)] for c in F.CONDITIONS)
            for case in (r1, r2):
                self.assertEqual(case['messages'][:-1], r0['messages'][:-1])
                self.assertEqual(case['neutral_prompt'], r0['neutral_prompt'])
                for key in ('response_format', 'contract', 'initial_status', 'initial_issue_codes'):
                    self.assertEqual(case[key], r0[key])
                stripped = case['prompt'].replace('\n\n' + case['diagnostic'], '', 1) if case['diagnostic'] else case['prompt']
                self.assertEqual(stripped, r0['prompt'])
            self.assertEqual(r0['diagnostic'], '')
            if item.group == 'control':
                self.assertEqual(r1['messages'], r0['messages'])           # identical input: not independent samples
                self.assertEqual(r2['messages'], r0['messages'])
            else:
                self.assertTrue(r2['diagnostic'].startswith(r1['diagnostic']))
                self.assertGreater(len(r2['diagnostic']), len(r1['diagnostic']))

    def test_b5_repair_setup_and_message_order(self):                          # CPU 15
        setup = repair_setup('B5', PlannedResponse)
        for case in self.cases.values():
            self.assertEqual(case['response_format'], setup['response_format'])
            self.assertEqual(case['response_format'], 'planned_or_insufficient_response_arity')
            self.assertEqual([m['role'] for m in case['messages']], ['system', 'user', 'user', 'assistant', 'user', 'user', 'user'])
            self.assertIn('ONE REVIEW ONLY', case['prompt'])            # diagnostic neutral wording (Phase 2)
            self.assertIn('ONE REPAIR ONLY', case['operational_prompt'])
        schema_json('planned_or_insufficient_response_arity')
        arity = calculator_arity()
        for item in ITEMS:
            for response in (item.initial_response, item.reference_response):
                for st in response['plan']['steps']:
                    self.assertEqual(len(st['operands']), arity[st['operator']])

    def test_same_neutral_wording_whatever_the_check_result(self):
        # Phase 2: one neutral instruction for every item (Phase 1's extra block for unfailed items is gone).
        for case in self.cases.values():
            self.assertTrue(case['prompt'].startswith('ONE REVIEW ONLY\nReview the current calculation plan'))
            self.assertEqual(case['would_repair_in_m'], case['initial_status'] == 'failed')

    def test_no_answer_or_reference_leak(self):                                 # CPU 14
        leaks = []
        for item in ITEMS:
            for c in F.CONDITIONS:
                case = self.cases[(item.qid, c)]
                text = json.dumps(case['messages'], ensure_ascii=False)
                if item.group != 'control' and F.raw_response(item.reference_response) in text:
                    leaks.append((item.qid, c, 'reference plan'))
                for word in S.GROUPS + ('expected answer', 'injected', 'reference plan'):
                    if word in text:
                        leaks.append((item.qid, c, word))
                if c == 'R0' and any(t in text for t in S.TYPE_TEXT.values()):
                    leaks.append((item.qid, c, 'type text'))
                block = case['diagnostic']
                if block and item.error:
                    numbers = [n.value for n in extract_numbers(block)]
                    expected = item.expected['value']
                    if any(same_number(n, expected) or same_number(n, expected * 100) for n in numbers):
                        leaks.append((item.qid, c, 'expected value'))
                    original = item.error['original']
                    if 'value' in original and any(same_number(n, original['value']) for n in numbers):
                        leaks.append((item.qid, c, 'original value'))
                    lines = block.split('\n', 1)[1]          # without the fixed header
                    if item.group == 'unit_scale' and re.search(r'divide by 1000(?!\d)', lines):
                        leaks.append((item.qid, c, 'correct conversion'))
                    if item.group == 'formula' and re.search(r'\b%s\b' % item.error['original']['operator'], lines):
                        leaks.append((item.qid, c, 'correct operator'))
        self.assertEqual(leaks, [])

    def test_no_dataset_file_is_opened(self):                                   # FinQA data never read
        opened = []
        real_open = builtins.open
        def spy(path, *args, **kwargs):
            opened.append(str(path))
            return real_open(path, *args, **kwargs)
        with patch('builtins.open', spy):
            S.build_dataset()
            F.build_case(ITEMS[0], 'R2')
        self.assertEqual([p for p in opened if 'data_processed' in p or p.endswith('.jsonl')], [])


class DetectionAndScoringTests(unittest.TestCase):
    def test_existing_checker_distribution_is_recorded_not_forced(self):        # CPU 10-12
        rows = [dict(group=i.group, **F.detection(i)) for i in ITEMS]
        for row in rows:
            self.assertIn(row['status'], ('passed', 'partial', 'failed'))
        controls = [r for r in rows if r['group'] == 'control']
        self.assertTrue(all(r['injection_error_codes'] == [] for r in controls))
        for r in (r for r in rows if r['group'] == 'value_not_in_evidence'):
            self.assertIn('value_mismatch', r['injection_error_codes'])

    def test_scoring_separates_resolution_execution_and_correctness(self):       # metric design (section 11)
        def scored(item, raw):
            case, state = F.build_case(item, 'R0')
            outcome = F.apply_repair(state, raw)
            result = F.accept(state, outcome)
            return SC.score_repair(item, dict(diagnostic=dict(outcome=outcome, initial_answer=case['initial_answer']),
                                              run=dict(result=result.model_dump())))
        for item in ITEMS:
            fixed = scored(item, F.raw_response(item.reference_response))
            self.assertTrue(fixed['candidate_answer_correct'], item.qid)
            self.assertTrue(fixed['executed'], item.qid)
            if item.group != 'control':
                self.assertTrue(fixed['error_form_removed'], item.qid)
                self.assertFalse(fixed['repeated_initial'])
            same = scored(item, F.raw_response(item.initial_response))
            self.assertTrue(same['repeated_initial'])
            if item.group == 'control':
                self.assertTrue(same['control_preserved'])
                self.assertFalse(same['control_damaged'])
            else:
                self.assertFalse(same['error_form_removed'], item.qid)
                self.assertFalse(same['candidate_answer_correct'], item.qid)
            gave_up = scored(item, '{"kind":"insufficient_evidence"}')
            self.assertTrue(gave_up['insufficient_switch'])
            self.assertFalse(gave_up['candidate_answer_correct'])

    def test_equivalent_plan_counts_as_correct(self):
        item = next(i for i in BY_GROUP['operand_order'] if i.template == 'change')
        steps = item.reference_response['plan']['steps']
        a, b = steps[0]['operands']
        # a - b == (b - a) * -1 : a different plan with the same value
        alt = {'kind': 'plan', 'plan': {'steps': [
            {'step_id': 's1', 'operator': 'subtract', 'operands': [b, a]},
            {'step_id': 's2', 'operator': 'multiply', 'operands': [{'kind': 'result', 'step_id': 's1'}, {'kind': 'constant', 'value': -1}]}]},
            'unit': item.reference_response['unit']}
        case, state = F.build_case(item, 'R1')
        outcome = F.apply_repair(state, F.raw_response(alt))
        self.assertTrue(SC.answer_correct(outcome['candidate'], item.expected))

    def test_ratio_and_percent_are_equivalent_in_scoring(self):
        expected = dict(value=0.125, kind='ratio', unit=None)
        self.assertTrue(SC.answer_correct(dict(status='answered', answer=12.5, unit='%'), expected))
        self.assertTrue(SC.answer_correct(dict(status='answered', answer=0.125, unit=None), expected))
        self.assertFalse(SC.answer_correct(dict(status='answered', answer=0.125, unit='%'), expected))


@unittest.skipUnless(importlib.util.find_spec('xgrammar'), 'xgrammar is not installed (Colab checks it)')
class XGrammarTests(unittest.TestCase):
    def test_all_plans_are_accepted_by_the_b5_repair_grammar(self):
        import xgrammar as xgr
        vocab = [chr(i) for i in range(128)] + ['<eos>']
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[128]))
        for name in ('planned_or_insufficient_response_arity', 'plan_response'):   # repair and C0 grammars
            compiled = compiler.compile_json_schema(schema_json(name), any_whitespace=True, strict_mode=True)
            for item in ITEMS:
                for response in (item.initial_response, item.reference_response):
                    matcher = xgr.GrammarMatcher(compiled)
                    text = F.raw_response(response)
                    self.assertTrue(matcher.accept_string(text) and (matcher.is_terminated() or matcher.accept_token(128)),
                                    (name, item.qid))


if __name__ == '__main__':
    unittest.main()
