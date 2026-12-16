"""M verifier/repair follow-up (A0/A1 x B1/B2): synthetic data, fake engine, CPU only."""

import copy
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from agents.actions import DirectResponse, PlannedResponse
from agents.gpu_memory import GpuMemoryMonitor
from agents.harness import Session, dumps
from agents.p1 import build_p1_messages
from agents.prompt_variants import variant_messages
from agents.schemas import QuestionInput
from agents.strategies import run_m, run_p1_b
from agents.tools.check_inputs import check_inputs
from agents.verification import _repair_prompt, _repair_schema
from agents import verification_variants as vv
from experiments import prompt_experiment as pe
from experiments import verification_experiment as ve
from experiments import verification_analysis as va
from experiments.runner_config import RunnerConfig
from experiments.runner_storage import read_store
from test_baselines import Clock, FakeEngine, NoCuda, tool, final, step, plan
from test_experiment_runner import Runtime
from test_strategies import planned
import test_prompt_experiment as tpe

ALL = {'table_9', 'table_20', 'table_21', 'text_2'}


def money_question():
    return QuestionInput(qid='money', question='What was the change in revenue?',
        table=[{'id': 'table_9', 'cells': ['Year', '2023', '2024']},
               {'id': 'table_20', 'cells': ['Revenue', '$100 million', '$120 million']},
               {'id': 'table_21', 'cells': ['Cost', '€50 million', '€70 million']}],
        text=[{'id': 'text_2', 'part': 'post', 'sent': 'Units were 30 million and 10 million.'}])


def d(value, eid='table_20'):
    return dict(kind='document', value=value, evidence_id=eid)


def answer(value, unit, eids=('table_20',)):
    return dict(status='answered', answer=value, unit=unit, evidence_ids=list(eids))


def check(steps, result, opt, **kwargs):
    return check_inputs(money_question(), plan(*steps) if steps else None, ALL, result,
                        currency_omission_partial=opt, **kwargs)


def direct_json(value, unit, eid='table_20'):
    return json.dumps(dict(kind='direct', operand=d(value, eid), unit=unit))


def invoke(function, outputs, q=None, **kwargs):
    clock = Clock()
    engine = FakeEngine(outputs, clock)
    result = function(q or money_question(), engine, experiment=True,
                      memory_monitor=GpuMemoryMonitor(cuda=NoCuda()), clock=clock, **kwargs)
    return result, engine


def b(variant, prompt='A0'):
    return lambda *a, **k: run_m(*a, prompt_variant=prompt, verification_variant=variant, **k)


SUBTRACT = [step('s1', 'subtract', d(120), d(100))]


class CurrencyOmissionTests(unittest.TestCase):
    def assert_same_except_currency(self, default, opted):
        """Every issue is unchanged except the substituted final_unit_mismatch -> currency_omitted."""
        self.assertEqual(len(default.issues), len(opted.issues))
        for old, new in zip(default.issues, opted.issues):
            if old != new:
                self.assertEqual((old.code, old.status), ('final_unit_mismatch', 'error'))
                self.assertEqual((new.code, new.status), ('final_unit_unverifiable', 'unverifiable'))
                self.assertEqual(new.details, {'reason': 'currency_omitted', 'expected': old.details['expected'],
                                               'actual': old.details['actual']})

    def test_calculation_unit_table(self):
        # (submitted unit, default status, opt-in status)
        for unit, default_status, opt_status in (
                ('$ million', 'valid', 'valid'), ('USD million', 'valid', 'valid'),
                ('million', 'invalid', 'partial'), ('millions', 'invalid', 'partial'),
                ('Millions', 'invalid', 'partial'),
                ('EUR million', 'invalid', 'invalid'), ('€ million', 'invalid', 'invalid'),
                ('$ billion', 'invalid', 'invalid'), ('billion', 'invalid', 'invalid'),
                ('$', 'invalid', 'invalid'), (None, 'invalid', 'invalid'),
                ('million shares', 'invalid', 'invalid'), ('thousand', 'invalid', 'invalid')):
            with self.subTest(unit=unit):
                default = check(SUBTRACT, answer(20, unit), False)
                opted = check(SUBTRACT, answer(20, unit), True)
                self.assertEqual((default.status, opted.status), (default_status, opt_status))
                self.assert_same_except_currency(default, opted)
                if opt_status == 'partial':
                    issue = opted.issues[-1]
                    self.assertEqual(issue.details, {'reason': 'currency_omitted', 'expected': '$ million',
                                                     'actual': unit})

    def test_other_currency_scale_also_partial(self):
        steps = [step('s1', 'subtract', d(70, 'table_21'), d(50, 'table_21'))]
        self.assertEqual(check(steps, answer(20, 'million', ['table_21']), True).status, 'partial')
        self.assertEqual(check(steps, answer(20, '$ million', ['table_21']), True).status, 'invalid')

    def test_missing_currency_or_scale_in_source_keeps_existing_result(self):
        from test_baselines import question, doc
        dollars = [step('s1', 'subtract', doc(120), doc(100))]  # Source unit '$' (no scale).
        for unit in ('million', None, '$ million'):
            for opt in (False, True):
                self.assertEqual(check_inputs(question(), plan(*dollars), {'table_9', 'table_20', 'text_8', 'text_2'},
                                              answer(20, unit), currency_omission_partial=opt).status, 'invalid')
        scale_only = [step('s1', 'subtract', d(30, 'text_2'), d(10, 'text_2'))]  # Source unit 'million'.
        for opt in (False, True):
            self.assertEqual(check(scale_only, answer(20, '$ million', ['text_2']), opt).status, 'invalid')
            self.assertEqual(check(scale_only, answer(20, 'million', ['text_2']), opt).status, 'valid')

    def test_d07_ratio_percent_and_dimensionless_unchanged(self):
        ratio = [step('s1', 'divide', d(120), d(100))]
        for opt in (False, True):
            self.assertEqual(check(ratio, answer(120, '%'), opt).status, 'valid')
            self.assertEqual(check(ratio, answer(1.2, None), opt).status, 'valid')
            self.assertEqual(check(ratio, answer(1.2, 'million'), opt).status, 'invalid')

    def test_other_errors_keep_failed(self):
        cases = ((SUBTRACT, answer(21, 'million')),  # answer_mismatch + currency omission
                 ([step('s1', 'subtract', d(999), d(100))], answer(899, 'million')),  # value_mismatch
                 ([step('s1', 'percent', d(120), d(100))], answer(20, 'million')),  # unsupported operator
                 ([step('s1', 'subtract', d(120))], answer(120, 'million')))  # arity
        for steps, result in cases:
            with self.subTest(steps=steps):
                default, opted = check(steps, result, False), check(steps, result, True)
                self.assertEqual((default.status, opted.status), ('invalid', 'invalid'))
                self.assert_same_except_currency(default, opted)
        opted = check(*cases[0], True)
        self.assertEqual([i.code for i in opted.issues], ['answer_mismatch', 'final_unit_unverifiable'])

    def test_constant_and_literal_checks_unchanged(self):
        steps = [step('s1', 'multiply', d(100), dict(kind='constant', value=2))]
        default, opted = check(steps, answer(200, 'million'), False), check(steps, answer(200, 'million'), True)
        self.assertEqual(default.model_dump(), opted.model_dump())
        self.assertIn('constant_provenance_unverifiable', [i.code for i in opted.issues])

    def test_direct_lookup_consistent_and_inputs_untouched(self):
        result = answer(100, 'million')
        before = copy.deepcopy(result)
        for operand in (d(100), None):  # Direct operand path and evidence-ID-only path.
            default = check(None, result, False, direct_operand=operand)
            opted = check(None, result, True, direct_operand=operand)
            self.assertEqual((default.status, opted.status), ('invalid', 'partial'))
            self.assert_same_except_currency(default, opted)
            self.assertEqual(opted.repair_context['final_result']['unit'], 'million')
        self.assertEqual(result, before)
        self.assertEqual(check(None, answer(100, 'EUR million'), True, direct_operand=d(100)).status, 'invalid')


class AgentPolicyTests(unittest.TestCase):
    def test_default_paths_have_no_check_option(self):
        self.assertEqual(Session(money_question(), None, []).check_options, {})

    def test_b1_currency_omission_no_repair_default_m_repairs(self):
        script = [planned(plan(*SUBTRACT), 'million'), planned(plan(*SUBTRACT), '$ million')]
        default, engine = invoke(run_m, script)
        self.assertEqual((len(engine.inputs), default.metrics.repair_count), (2, 1))
        for variant in vv.VERIFICATION_VARIANTS:
            run, engine = invoke(b(variant), script)
            self.assertEqual((len(engine.inputs), run.metrics.repair_count), (1, 0))
            self.assertEqual((run.result.status, run.result.answer, run.result.unit), ('answered', 20, 'million'))
            check_event = next(e for e in run.history if e['event'] == 'automatic_validation')
            self.assertEqual(check_event['status'], 'partial')
            self.assertEqual(check_event['report']['issues'][-1]['details']['reason'], 'currency_omitted')
            # The option is host-owned: never part of recorded tool arguments or LLM messages.
            tool_event = next(e for e in run.history if e['event'] == 'tool' and e['tool'] == 'check_inputs')
            self.assertNotIn('currency_omission_partial', tool_event['arguments'])
            self.assertNotIn('currency_omission', dumps(engine.inputs))

    def test_v3_p1b_policy_unchanged(self):
        script = [tool('read_evidence', evidence_id='table_20'), final(100, unit='million', evidence_ids=['table_20']),
                  final(100, unit='$ million', evidence_ids=['table_20'])]
        run, engine = invoke(run_p1_b, script)
        self.assertTrue(any(e['event'] == 'repair_llm' for e in run.history))
        self.assertEqual(engine.inputs[0], build_p1_messages(money_question()))
        first = next(e for e in run.history if e['event'] == 'automatic_validation')
        self.assertEqual((first['status'], [i['code'] for i in first['report']['issues']]),
                         ('failed', ['final_unit_mismatch']))

    def test_variant_guards(self):
        with self.assertRaises(ValueError):
            invoke(b('B3'), [direct_json(100, '$ million')])
        from agents.plan_once import run_plan_once
        with self.assertRaises(ValueError):
            invoke(lambda *a, **k: run_plan_once(*a, verification_variant='B1', **k), [direct_json(100, '$ million')])


ERRORS = [dict(code='value_mismatch', message='m', status='error', step_id='s1', operand_index=0,
               evidence_id='table_20', details={'selected_value': 999}),
          dict(code='value_mismatch', message='m', status='error', step_id='s2', operand_index=1,
               evidence_id='table_21', details={'selected_value': 7}),
          dict(code='step_validation_blocked', message='b', status='blocked', step_id='s2', operand_index=None,
               evidence_id=None, details={}),
          dict(code='constant_provenance_unverifiable', message='u', status='unverifiable', step_id='s1',
               operand_index=1, evidence_id=None, details={'value': 2}),
          dict(code='unknown_evidence', message='e', status='error', step_id='s3', operand_index=0,
               evidence_id='nope', details={})]


class RepairPromptTests(unittest.TestCase):
    def build(self, issues=ERRORS, target=None, schema=PlannedResponse):
        target = target or dict(kind='plan', plan=dict(steps=[]), unit='$')
        return vv.compromise_repair_prompt(type('S', (), {'provided': {'table_20'}})(), dict(issues=issues),
                                           target, schema.model_json_schema())

    def test_groups_issue_details_and_order(self):
        report = dict(issues=copy.deepcopy(ERRORS))
        text = self.build(report['issues'])
        self.assertEqual(report['issues'], ERRORS)  # Report not modified.
        for issue in ERRORS:
            self.assertEqual(text.count('- ' + dumps(issue)), 1)
        order = [text.index(t) for t in ('ERRORS TO CORRECT', 'BLOCKED CHECKS', 'UNVERIFIABLE ITEMS',
                                          'CORRECTION GUIDANCE', 'CURRENT RESPONSE', 'FINAL CONSISTENCY CHECK',
                                          'OUTPUT REQUIREMENTS')]
        self.assertEqual(order, sorted(order))
        errors = text[text.index('ERRORS TO CORRECT'):text.index('BLOCKED CHECKS')]
        self.assertLess(errors.index(dumps(ERRORS[0])), errors.index(dumps(ERRORS[1])))
        self.assertLess(errors.index(dumps(ERRORS[1])), errors.index(dumps(ERRORS[4])))
        self.assertNotIn(dumps(ERRORS[2]), errors)
        self.assertTrue(text.startswith('ONE REPAIR ONLY\n'))

    def test_guidance_only_for_errors_once_each(self):
        text = self.build()
        self.assertEqual(text.count(vv.REPAIR_GUIDANCE['value_mismatch']), 1)
        for code in ('unsupported_operator', 'arity', 'final_unit_mismatch', 'answer_mismatch'):
            self.assertNotIn(vv.REPAIR_GUIDANCE[code], text)
        # A blocked/unverifiable issue never adds guidance even if its code has some.
        demoted = [dict(ERRORS[0], code='arity', status='blocked'), ERRORS[4]]
        text = self.build(demoted)
        self.assertNotIn('CORRECTION GUIDANCE', text)
        self.assertNotIn('UNVERIFIABLE ITEMS', text)
        all_codes = [dict(ERRORS[0], code=c) for c in vv.REPAIR_GUIDANCE] * 2
        text = self.build(all_codes)
        for guidance in vv.REPAIR_GUIDANCE.values():
            self.assertEqual(text.count(guidance), 1)

    def test_contract_kept_and_direct_has_no_plan_only_instruction(self):
        plan_text = self.build()
        schema = _repair_schema(PlannedResponse.model_json_schema())
        self.assertIn('Contract (annotations removed; constraints retained):\n' + dumps(schema), plan_text)
        self.assertIn('Top-level fields: kind, plan, unit. Required: kind, plan.', plan_text)
        self.assertIn('reconstruct the plan', plan_text)
        self.assertIn('References use earlier calculation steps.', plan_text)
        direct_target = dict(kind='direct', operand=d(999), unit='$')
        direct_text = self.build(target=direct_target, schema=DirectResponse)
        self.assertIn(dumps(_repair_schema(DirectResponse.model_json_schema())), direct_text)
        self.assertIn('CURRENT RESPONSE\n' + dumps(direct_target), direct_text)
        for text in ('plan', 'Operators and operand counts', 'References use earlier'):
            self.assertNotIn(text, direct_text[:direct_text.index('CURRENT RESPONSE')] +
                             direct_text[direct_text.index('FINAL CONSISTENCY'):direct_text.index('OUTPUT REQ')])
        self.assertNotIn('FAILURES AND AFFECTED FIELDS', plan_text)  # Replaced, not appended.

    def test_b1_uses_existing_repair_b2_compromise(self):
        script = [direct_json(999, '$ million'), direct_json(100, '$ million')]
        default, engine_default = invoke(run_m, script)
        b1, engine_b1 = invoke(b('B1'), script)
        b2, engine_b2 = invoke(b('B2'), script)
        self.assertEqual(engine_b1.inputs[1][-1], engine_default.inputs[1][-1])
        self.assertIn('FAILURES AND AFFECTED FIELDS', engine_b1.inputs[1][-1]['content'])
        repair = engine_b2.inputs[1][-1]['content']
        self.assertIn('ERRORS TO CORRECT', repair)
        self.assertIn(vv.REPAIR_GUIDANCE['value_mismatch'], repair)
        self.assertNotIn('FAILURES AND AFFECTED FIELDS', repair)
        self.assertNotIn(money_question().question, repair)  # Question/evidence are not re-inserted.
        # Prior conversation is kept unchanged; only the repair message differs.
        self.assertEqual(engine_b2.inputs[1][:-1], engine_b1.inputs[1][:-1])
        for run in (b1, b2):
            self.assertEqual((run.result.answer, run.metrics.repair_count, run.metrics.llm_calls), (100, 1, 2))
            self.assertEqual(run.metrics.tool_calls, default.metrics.tool_calls)
            self.assertTrue(any(e['event'] == 'repair_cost' for e in run.history))
            self.assertTrue(run.callback_counts['matches_engine_and_tools'])

    def test_b2_limits_and_failure_policy(self):
        script = [direct_json(999, '$ million'), direct_json(998, '$ million'), direct_json(100, '$ million')]
        b1, _ = invoke(b('B1'), script)
        b2, engine = invoke(b('B2'), script)
        self.assertEqual(len(engine.inputs), 2)
        for run in (b1, b2):
            self.assertEqual((run.result.status, run.termination_reason), ('failed', 'repair_validation_failed'))
        tools = lambda run: [e['tool'] for e in run.history if e['event'] == 'tool']
        self.assertEqual(tools(b1), tools(b2))
        self.assertNotIn('search_evidence', tools(b2)[1:])
        # Kind change still fails, as in the existing M.
        changed, _ = invoke(b('B2'), [direct_json(999, '$ million'), planned(plan(*SUBTRACT), '$ million')])
        self.assertEqual(changed.termination_reason, 'repair_execution_kind_changed')
        plans = [e['response'] for e in changed.history if e['event'] == 'plan']
        self.assertEqual([p['kind'] for p in plans], ['direct', 'plan'])  # Original and repair plans kept.

    def test_b1_b2_initial_stage_identical(self):
        for script in ([direct_json(999, '$ million'), direct_json(100, '$ million')],
                       [planned(plan(step('s1', 'percent', d(120), d(100))), 'million'), planned(plan(*SUBTRACT), 'million')],
                       [planned(plan(*SUBTRACT), 'million')], ['{"kind":"insufficient_evidence"}']):
            for prompt in ('A0', 'A1'):
                runs = {v: invoke(b(v, prompt), script) for v in vv.VERIFICATION_VARIANTS}
                (r1, e1), (r2, e2) = runs['B1'], runs['B2']
                self.assertEqual(e1.inputs[0], e2.inputs[0])
                self.assertEqual(e1.inputs[0][:2], variant_messages(money_question(), prompt))
                cut = lambda run: next((i for i, e in enumerate(run.history) if e['event'] == 'repair_llm'),
                                       len(run.history))
                self.assertEqual(r1.history[:cut(r1)], r2.history[:cut(r2)])
                self.assertEqual(va.facts(r1.to_dict())['raw_initial'], va.facts(r2.to_dict())['raw_initial'])

    def test_definitions(self):
        b1, b2 = vv.verification_definition('B1'), vv.verification_definition('B2')
        self.assertTrue(b1['parser_fix_applied'] and b2['parser_fix_applied'])
        self.assertEqual((b1['repair_prompt'], b2['repair_prompt']), ('existing', 'compromise'))
        self.assertNotEqual(b1['repair_sample_sha256'], b2['repair_sample_sha256'])
        self.assertEqual(b1, vv.verification_definition('B1'))
        with patch.object(vv, 'extract_numbers', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'parser fix'):
                vv.verification_definition('B1')
        for forbidden in ('D0', 'exe_ans', 'gold', 'revenue', 'qid'):
            self.assertNotIn(forbidden, dumps(vv.REPAIR_GUIDANCE) + vv.INTRO + dumps(vv.RECONSTRUCT))


class RepairChangeTests(unittest.TestCase):
    def history(self, initial, repaired):
        events = [dict(event='plan', response=initial, repair=0)]
        if repaired is not ...:
            events.append(dict(event='repair_llm'))
            if repaired is not None:
                events.append(dict(event='plan', response=repaired, repair=1))
        return events

    def test_classification(self):
        base = dict(kind='plan', plan=dict(steps=[step('s1', 'subtract', d(120), d(100))]), unit='$')
        self.assertIsNone(va.repair_change(self.history(base, ...)))
        self.assertEqual(va.repair_change(self.history(base, copy.deepcopy(base))), 'identical')
        self.assertEqual(va.repair_change(self.history(base, dict(base, unit='$ million'))), 'unit_only')
        self.assertEqual(va.repair_change(self.history(base, dict(base, plan=dict(steps=[])))),
                         'plan_or_operand_changed')
        self.assertEqual(va.repair_change(self.history(base, None)), 'no_valid_repair_response')


class StoreAndAnalysisTests(unittest.TestCase):
    setUp = tpe.ExperimentStoreTests.setUp
    tearDown = tpe.ExperimentStoreTests.tearDown

    def run_new(self, labels=tuple(ve.LABELS), splits=tuple(ve.SPLITS), *, engine=None, shard='shard-one', **kwargs):
        engine = engine or ve.SharedEngine(lambda **kw: tpe.ScriptedEngine())
        with patch.object(pe, 'RUNTIME_SHARD', shard):
            reports = ve.run_all(self.repo, self.new_root, labels=labels, splits=splits, revision='test-revision',
                                 engine_factory=engine, runtime=Runtime(), provenance_factory=tpe.provenance, **kwargs)
        return reports, engine

    @property
    def new_root(self):
        return Path(self.temp.name) / 'drive' / 'verification_experiment'

    def test_stores_settings_definitions_and_single_engine_load(self):
        reports, engine = self.run_new()
        self.assertEqual((engine.loads, len(reports), sum(r['executed'] for r in reports)), (1, 8, 28))
        for label, (condition, prompt, verification) in ve.LABELS.items():
            for split in ve.SPLITS:
                manifest, _, records = read_store(self.new_root / label / split / 'shard-one')
                common = manifest['common']
                self.assertEqual((common['settings']['conditions'], common['settings']['prompt_variant'],
                                  common['settings']['verification_variant']), ([condition], prompt, verification))
                self.assertEqual(common['verification'], vv.verification_definition(verification))
                self.assertTrue(common['verification']['parser_fix_applied'])
                for record in records.values():
                    run = record['run']
                    self.assertLessEqual(run['metrics']['llm_calls'], 2)
                    self.assertTrue(run['callback_counts']['matches_engine_and_tools'])
        repairs = [m[-1]['content'] for m, _ in engine.engine.calls if 'ONE REPAIR ONLY' in m[-1]['content']]
        self.assertTrue(any('ERRORS TO CORRECT' in r for r in repairs))
        self.assertTrue(any('FAILURES AND AFFECTED FIELDS' in r for r in repairs))
        rows = ve.status(self.repo, self.new_root)
        self.assertTrue(all(r['error'] is None and r['missing'] == [] for r in rows))

    def test_resume_and_mismatch_detection(self):
        self.run_new(labels=('A0_B2',), splits=('dev',), question_ids={'dev': ['Q1', 'Q2']})
        with self.assertRaises(FileExistsError):
            self.run_new(labels=('A0_B2',), splits=('dev',), shard='shard-two')
        reports, _ = self.run_new(labels=('A0_B2',), splits=('dev',), shard='shard-two', resume=True)
        self.assertEqual(reports[0]['executed'], 3)
        reports, engine = self.run_new(labels=('A0_B2',), splits=('dev',), shard='shard-three', resume=True)
        self.assertEqual((reports[0]['executed'], engine.loads), (0, 0))
        shard = self.new_root / 'A0_B2' / 'dev' / 'shard-one'
        shutil.copytree(shard, self.new_root / 'A0_B1' / 'dev' / 'shard-one')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            ve.completed(self.new_root, 'A0_B1', 'dev')
        shutil.rmtree(self.new_root / 'A0_B1')
        changed = dict(vv.verification_definition('B2'), repair_sample_sha256='0' * 64)
        with patch.object(ve, 'verification_definition', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'verification definition'):
                ve.completed(self.new_root, 'A0_B2', 'dev')

    def test_runner_config_guards(self):
        config = ve.store_config(self.repo, self.new_root / 'x', 'A1_B2', 'dev', revision='r')
        self.assertEqual(RunnerConfig.model_validate(config).common()['verification_variant'], 'B2')
        prompt_only = pe.store_config(self.repo, self.new_root / 'x', 'A1', 'dev', revision='r')
        self.assertNotIn('verification_variant', RunnerConfig.model_validate(prompt_only).common())
        for bad in (dict(config, prompt_variant=None), dict(config, conditions=['P1']),
                    dict(config, verification_variant='B0'), dict(config, verification_variant='B3')):
            with self.assertRaises(ValueError):
                RunnerConfig.model_validate(bad)

    def test_analysis_reuses_earlier_results_and_compares_all(self):
        with patch.object(pe, 'RUNTIME_SHARD', 'shard-one'):
            pe.run_all(self.repo, self.root, labels=('P1', 'A0', 'A1'), splits=tuple(pe.SPLITS),
                       revision='test-revision', engine_factory=pe.SharedEngine(lambda **kw: tpe.ScriptedEngine()),
                       runtime=Runtime(), provenance_factory=tpe.provenance)
        self.run_new(question_ids={'dev': ['Q1', 'Q2', 'Q3'], 'dev_unans': ['U1']})
        self.run_new(shard='shard-two', resume=True)
        out = Path(self.temp.name) / 'analysis'
        tables = va.analyze(self.repo, self.root, self.new_root, self.answers, out)
        final = {r['label']: r for r in tables['final_performance']}
        self.assertEqual(list(final), list(va.LABELS))
        self.assertEqual([final[l]['reused'] for l in va.LABELS], [True] * 3 + [False] * 4)
        self.assertAlmostEqual(final['P1']['final_accuracy'], 6 / 7)
        self.assertAlmostEqual(final['A0_B0']['final_accuracy'], final['A0_B1']['final_accuracy'])
        self.assertIsNone(final['P1']['mean_peak_vram'])
        self.assertEqual(len(tables['vs_p1']), 6)
        self.assertEqual([r['comparison'] for r in tables['pairwise']],
                         ['B0->B1', 'B0->B1', 'B1->B2', 'B1->B2', 'A0->A1', 'A0->A1', 'A0->A1'])
        vs = {r['other']: r for r in tables['vs_p1']}['A0_B2']
        self.assertEqual(vs['compared_questions'], 7)
        self.assertIsNotNone(vs['reduction_rate_input_tokens'])
        self.assertIsNone(vs['reduction_rate_peak_vram'])
        repair = {r['label']: r for r in tables['verification_repair']}
        self.assertEqual(repair['A0_B2']['repairs'], 3)
        self.assertEqual(sum(repair['A0_B2'][k] for k in ('repair_identical', 'repair_unit_only',
            'repair_plan_or_operand_changed', 'repair_no_valid_response')), 3)
        summary = [r for r in tables['initial_identity'] if r['qid'] == 'ALL']
        for row in summary:
            if row['comparison'] == 'B1 vs B2':
                self.assertEqual(row['raw_response_equal'], row['compared'])
                self.assertEqual(row['initial_validation_equal'], row['compared'])
        self.assertTrue(all(r['compatible'] for r in tables['compatibility']))
        self.assertEqual({r['label'] for r in tables['compatibility'] if r['reused']}, {'P1', 'A0_B0', 'A1_B0'})
        self.assertTrue(all(r['missing'] == [] and r['callback_mismatches'] == 0 for r in tables['integrity']))
        for name in ('final_performance', 'vs_p1', 'pairwise', 'verification_repair', 'error_codes',
                     'per_question', 'per_question_wide', 'initial_identity', 'integrity', 'compatibility'):
            self.assertTrue((out / f'{name}.csv').exists(), name)
        # Earlier results were only read.
        self.assertEqual(len(list((self.root / 'A0' / 'dev').iterdir())), 1)

    def test_compatibility_rejects_hard_differences(self):
        self.run_new(labels=('A0_B1',), splits=('dev',))
        manifest = read_store(self.new_root / 'A0_B1' / 'dev' / 'shard-one')[0]
        manifests = {('A0_B1', 'dev'): manifest}
        self.assertEqual(va.check_compatibility(manifests)[0]['soft_differences'], [])
        for path, value in ((('engine', 'model_revision'), 'b' * 40),
                            (('engine', 'generation', 'max_new_tokens'), 512),
                            (('engine', 'constrained_decoding_info', 'schema_version'), 'v0'),
                            (('dataset', 'sha256'), 'x'), (('settings', 'seed'), 7)):
            other = copy.deepcopy(manifest)
            target = other['common']
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = value
            with self.assertRaisesRegex(ValueError, 'not comparable'):
                va.check_compatibility({**manifests, ('A0_B0', 'dev'): other})
        soft_change = copy.deepcopy(manifest)
        soft_change['common']['engine']['constrained_decoding_info']['compile_seconds'] = 9.9
        soft_change['common']['software']['packages'] = {'fake': '2'}
        rows = va.check_compatibility({**manifests, ('A0_B0', 'dev'): soft_change})
        self.assertEqual({r['label']: r['soft_differences'] for r in rows}['A0_B0'], ['packages'])


class NotebookTests(unittest.TestCase):
    def test_verification_notebooks_compile_without_outputs(self):
        root = Path(__file__).resolve().parents[1]
        files = sorted((root / 'notebooks').glob('1[56]_Verification_*.ipynb'))
        self.assertEqual(len(files), 2)
        for file in files:
            nb = json.loads(file.read_text(encoding='utf-8'))
            for cell in nb['cells']:
                if cell['cell_type'] == 'code':
                    source = ''.join(cell['source'])
                    compile(source.replace('!', '#!'), str(file), 'exec')
                    self.assertEqual(cell['outputs'], [])
                    self.assertNotIn('eval_questions', source)
                    self.assertNotIn('eval_answers', source)


if __name__ == '__main__':
    unittest.main()
