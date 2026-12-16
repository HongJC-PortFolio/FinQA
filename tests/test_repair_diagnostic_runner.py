"""Strategy-B repair diagnostic, Phase 2: frozen data, Runner, scoring and analysis with a fake engine.

CPU only. No model is loaded and no FinQA dev/eval file is opened.
"""

import builtins
import copy
import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.gpu_memory import GpuMemoryMonitor
from agents.llm_engine import GENERATION_SETTINGS, EngineError, GenerationResult
from agents.measurement import CallMetrics
from agents.model_loader import MODEL_ID
from experiments.repair_diagnostic import analysis as A
from experiments.repair_diagnostic import data as D
from experiments.repair_diagnostic import feedback as F
from experiments.repair_diagnostic import runner as R
from experiments.repair_diagnostic import scoring as SC
from experiments.repair_diagnostic import synthetic as S
from experiments.runner_storage import digest, load, save

ITEMS, MANIFEST = D.load_items()
BY_QID = {i.qid: i for i in ITEMS}
BY_QUESTION = {i.question['question']: i for i in ITEMS}
REPAIR_FORMAT = 'planned_or_insufficient_response_arity'


def reference(item, messages, response_format):
    return F.raw_response(item.reference_response)


class Engine:
    """Scripted engine: policy(item, messages, response_format) -> raw text (or an EngineError)."""
    constrained_decoding = True
    constrained_repair = True

    def __init__(self, policy=reference, revision=R.MODEL_REVISION):
        self.policy, self.revision, self.calls = policy, revision, []

    def metadata(self):
        return dict(model_id=MODEL_ID, requested_revision=R.MODEL_REVISION, model_revision=self.revision,
                    tokenizer_revision=self.revision, generation=GENERATION_SETTINGS, constrained_decoding=True,
                    constrained_repair=True, constrained_decoding_info=dict(
                        schema_version='v1-strict-schema', compile_seconds=0.5,
                        schemas=['plan_response', REPAIR_FORMAT, 'planned_response']))

    def generate(self, messages, response_format=None):
        if response_format is None:                                   # warmup
            return GenerationResult('1', CallMetrics(True, 5, 1, 5, 0.01))
        item = BY_QUESTION[messages[1]['content']]
        self.calls.append((item.qid, response_format, copy.deepcopy(messages)))
        raw = self.policy(item, messages, response_format)
        if isinstance(raw, EngineError):
            return GenerationResult(None, CallMetrics(True, 40, 0, 40, 0.1), error=raw)
        return GenerationResult(raw, CallMetrics(True, 50, 5, 50, 0.25))


class NoCuda:
    def is_available(self):
        return False


class Runtime:
    def environment(self):
        return dict(python='3', packages={}, cuda=None, cuda_available=False, gpu_inventory=None)

    def seed(self, seed):
        pass

    def prepare(self, config):
        pass

    def monitor(self, config):
        return GpuMemoryMonitor(cuda=NoCuda())


def provenance(commit='c' * 40):
    return lambda: dict(commit=commit, branch='b', worktree_status='', source_sha256='s' * 64)


def run(root, engine=None, **kwargs):
    engine = engine or Engine()
    kwargs.setdefault('shard', 'shard-a')
    return R.run(root, engine_factory=lambda **k: engine, runtime=Runtime(),
                 provenance_factory=kwargs.pop('provenance_factory', provenance()), require_t4=False, **kwargs)


def records(root):
    return R.completed(root, MANIFEST)


class TempRoot(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)


class FrozenDataTests(unittest.TestCase):
    def test_frozen_files_match_seed_and_manifest(self):                       # 5-3
        self.assertEqual(MANIFEST['dataset_sha256'], D.DATASET_SHA256)
        self.assertEqual(S.dataset_sha256(ITEMS), D.DATASET_SHA256)
        self.assertTrue(D.verify_regeneration())
        built = S.build_dataset()
        self.assertEqual([i.to_dict() for i in ITEMS], [i.to_dict() for i in built])
        for a, b in zip(D.load_inputs()[0], built):          # same initial-response text sent to the model
            self.assertEqual(F.raw_response(a.initial_response), F.raw_response(b.initial_response))

    def test_counts_and_design(self):                                          # 13: 70/60/60/60/10, 260 keys
        self.assertEqual({c: len(q) for c, q in MANIFEST['design'].items()}, D.DESIGN_COUNTS)
        keys = R.design_keys(MANIFEST)
        self.assertEqual(len(keys), 260)
        self.assertEqual(len(set(keys)), 260)
        errors = {i.qid for i in ITEMS if i.group != 'control'}
        for c in ('R0', 'R1', 'R2'):
            self.assertEqual(set(MANIFEST['design'][c]), errors)
        self.assertEqual(set(MANIFEST['design']['CTRL']), {i.qid for i in ITEMS if i.group == 'control'})

    def test_model_facing_file_has_no_evaluation_fields(self):
        items, _ = D.load_inputs()
        text = (D.DATA_DIR / D.INPUTS).read_text(encoding='utf-8')
        for name in ('reference_response', 'expected', '"group"', 'template', 'layout', '"error"'):
            self.assertNotIn(name, text)
        self.assertEqual(set(D.MODEL_FIELDS), {'qid', 'question', 'initial_response', 'oracle_r1', 'oracle_r2'})
        self.assertEqual(len(items), 70)

    def test_hash_mismatch_stops(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        for name in (D.INPUTS, D.EVALUATION, D.MANIFEST):
            shutil.copy(D.DATA_DIR / name, tmp / name)
        data = (tmp / D.INPUTS).read_bytes().replace(b'"unit":"million"', b'"unit":"billion"', 1)
        (tmp / D.INPUTS).write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            D.load_inputs(tmp)
        with self.assertRaises(FileExistsError):
            D.write(tmp)

    def test_line_endings_do_not_change_the_hash(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        for name in (D.INPUTS, D.EVALUATION, D.MANIFEST):
            (tmp / name).write_bytes((D.DATA_DIR / name).read_bytes().replace(b'\n', b'\r\n'))
        self.assertEqual(len(D.load_items(tmp)[0]), 70)


class NeutralPromptTests(unittest.TestCase):
    def test_no_assertive_wording_and_contract_kept(self):                     # 5-2
        for item in ITEMS:
            for condition in ('R0', 'R1', 'R2', 'CTRL'):
                if condition == 'CTRL' and item.group != 'control' or condition != 'CTRL' and item.group == 'control':
                    continue
                case, _ = F.build_case(item, condition)
                for phrase in F.ASSERTIVE_PHRASES:
                    self.assertNotIn(phrase, case['prompt'])
                    self.assertNotIn(phrase, case['neutral_prompt'])
                self.assertIn('ONE REPAIR ONLY', case['operational_prompt'])     # operational B5 unchanged
                for kept in ('Return the ENTIRE response', 'Do not search, read more evidence', 'Contract (annotations',
                             'Keep the existing operand kinds, operator arities', '{"kind":"insufficient_evidence"}',
                             'Preserve the plan if it is correct'):
                    self.assertIn(kept, case['prompt'])
                restored = case['neutral_prompt']
                for old, new in F.NEUTRAL_REPLACEMENTS:
                    restored = restored.replace(new, old)
                self.assertEqual(restored, case['operational_prompt'])          # only the listed phrases changed

    def test_control_and_r0_prompts_have_the_same_shape(self):
        ctrl = F.build_case(next(i for i in ITEMS if i.group == 'control'), 'CTRL')[0]
        r0 = F.build_case(next(i for i in ITEMS if i.group != 'control'), 'R0')[0]
        self.assertEqual(ctrl['diagnostic'], '')
        self.assertEqual(r0['diagnostic'], '')
        self.assertEqual(ctrl['prompt'], ctrl['neutral_prompt'])
        self.assertEqual(r0['prompt'], r0['neutral_prompt'])

    def test_definition_enters_fingerprint(self):
        definition = F.definition()
        self.assertEqual(definition['repair_format'], REPAIR_FORMAT)
        self.assertEqual(definition['initial_format'], 'plan_response')
        self.assertEqual(len(definition['neutral_replacements']), len(F.NEUTRAL_REPLACEMENTS))


class RunnerTests(TempRoot):
    @classmethod
    def setUpClass(cls):
        cls.class_root = Path(tempfile.mkdtemp())
        cls.engine = Engine()
        opened = []
        real_open = builtins.open
        real_read = Path.read_bytes

        def spy(path, *args, **kwargs):
            opened.append(str(path))
            return real_open(path, *args, **kwargs)

        def spy_read(self):
            opened.append(str(self))
            return real_read(self)
        with patch('builtins.open', spy), patch.object(Path, 'read_bytes', spy_read):
            cls.result = run(cls.class_root, cls.engine)
        cls.opened = opened
        cls.records = records(cls.class_root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.class_root, True)

    def test_all_260_runs_with_exactly_one_constrained_call(self):            # 13: one call per run
        self.assertEqual(self.result['executed'], 260)
        self.assertEqual(len(self.records), 260)
        self.assertEqual(len(self.engine.calls), 260)
        for (qid, condition, _), record in self.records.items():
            integrity = record['diagnostic']['integrity']
            self.assertTrue(integrity['one_call'] and integrity['constrained_format_ok'], (qid, condition))
            self.assertTrue(integrity['callbacks_match'] and integrity['calls_complete'], (qid, condition))
            self.assertEqual(record['run']['metrics']['repair_count'], 0 if condition == 'C0' else 1)
            self.assertEqual(record['git_commit'], 'c' * 40)
            self.assertEqual(record['data_sha256'], D.DATASET_SHA256)
        formats = {(q, f) for q, f, _ in self.engine.calls}
        self.assertEqual({f for _, f in formats}, {'plan_response', REPAIR_FORMAT})
        status = R.status(self.class_root)
        self.assertEqual((status['completed'], status['missing'], status['integrity_failures']), (260, [], []))

    def test_random_order_is_fixed_and_mixes_conditions(self):
        order = [(q, 'C0' if f == 'plan_response' else None) for q, f, _ in self.engine.calls]
        self.assertGreater(sum(a[1] != b[1] for a, b in zip(order, order[1:])), 50)
        engine = Engine()
        run(self.root, engine)
        self.assertEqual([c[:2] for c in engine.calls], [c[:2] for c in self.engine.calls])

    def test_inputs_are_independent_across_conditions(self):                   # C0 never seeds R inputs
        calls = {}
        for qid, fmt, messages in self.engine.calls:
            calls.setdefault(qid, []).append(messages)
        for item in ITEMS:
            sent = calls[item.qid]
            c0 = next(m for m in sent if len(m) == 3)
            self.assertEqual([m['role'] for m in c0], ['system', 'user', 'user'])
            self.assertNotIn(F.raw_response(item.initial_response), json.dumps(c0) if item.group != 'control' else '')
            repairs = [m for m in sent if len(m) == 7]
            self.assertEqual(len(repairs), 3 if item.group != 'control' else 1)
            for m in repairs:
                self.assertEqual(m[:3], c0)                                     # same A1 messages + evidence
                self.assertEqual(m[3], {'role': 'assistant', 'content': F.raw_response(item.initial_response)})
                self.assertEqual(m[4:6], repairs[0][4:6])                        # same execute/check observations
            if item.group != 'control':
                prompts = sorted((m[-1]['content'] for m in repairs), key=len)
                blocks = [F.diagnostic_block(item, c) for c in ('R0', 'R1', 'R2')]
                self.assertEqual([p.replace('\n\n' + b, '', 1) if b else p for p, b in zip(prompts, blocks)],
                                 [prompts[0]] * 3)

    def test_runner_never_opens_evaluation_data(self):                         # leakage
        self.assertFalse([p for p in self.opened if 'evaluation' in p or 'data_processed' in p])
        for _, _, messages in self.engine.calls:
            text = json.dumps(messages, ensure_ascii=False)
            for word in S.GROUPS + ('expected answer', 'injected', 'reference plan'):
                self.assertNotIn(word, text)

    def test_resume_without_duplicates(self):                                  # save / resume
        keys = R.design_keys(MANIFEST)
        first = run(self.root, select=keys[:7])
        self.assertEqual(first['executed'], 7)
        with self.assertRaises(FileExistsError):
            run(self.root, shard='shard-b')
        again = run(self.root, select=keys[:10], resume=True)                 # same shard
        self.assertEqual((again['executed'], again['skipped']), (3, 7))
        engine = Engine()
        rest = run(self.root, engine, resume=True, shard='shard-b')           # new runtime -> new shard
        self.assertEqual(rest['executed'], 250)
        self.assertEqual(len(records(self.root)), 260)
        self.assertEqual(run(self.root, resume=True, shard='shard-c')['executed'], 0)

    def test_duplicate_corrupt_and_mismatch_are_rejected(self):
        keys = R.design_keys(MANIFEST)
        run(self.root, select=keys[:2])
        run(self.root, select=keys[2:4], resume=True, shard='shard-b')
        a, b = self.root / 'shard-a', self.root / 'shard-b'
        dup = a / 'runs' / f'{digest(list(keys[0]))}.json'
        other = load(next((b / 'runs').glob('*.json')))
        copied = dict(load(dup), session_id=other['session_id'], fingerprint=other['fingerprint'])
        save(b / 'runs' / dup.name, copied)                     # a valid record of the same key in shard-b
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            records(self.root)
        (b / 'runs' / dup.name).unlink()
        target = b / 'runs' / f'{digest(list(keys[2]))}.json'
        text = target.read_text(encoding='utf-8')
        self.assertIn('"repetition":1', text)
        target.write_text(text.replace('"repetition":1', '"repetition":2', 1), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            records(self.root)

    def test_code_and_model_mismatch_are_rejected(self):
        keys = R.design_keys(MANIFEST)
        run(self.root, select=keys[:1])
        with self.assertRaisesRegex(ValueError, 'different code'):
            run(self.root, select=keys[1:2], resume=True, shard='shard-b', provenance_factory=provenance('d' * 40))
        with self.assertRaisesRegex(ValueError, 'revision'):
            run(self.root, Engine(revision='e' * 40), select=keys[1:2], resume=True, shard='shard-b')
        with self.assertRaisesRegex(ValueError, 'pinned revision'):
            run(self.root, select=keys[1:2], resume=True, shard='shard-b', revision='f' * 40)
        lacking = Engine()
        lacking.metadata = lambda: dict(Engine().metadata(), constrained_decoding_info=dict(schemas=['plan_response']))
        with self.assertRaisesRegex(ValueError, 'grammar'):
            run(self.root, lacking, select=keys[1:2], resume=True, shard='shard-b')

    def test_key_outside_design_is_rejected(self):
        keys = R.design_keys(MANIFEST)
        run(self.root, select=keys[:1])
        control = MANIFEST['design']['CTRL'][0]
        with self.assertRaisesRegex(ValueError, 'outside the design'):
            run(self.root, select=[(control, 'R1', 1)], resume=True)
        path = self.root / 'shard-a' / 'runs' / f'{digest(list(keys[0]))}.json'
        record = load(path)
        foreign = (control, 'R1', 1)
        record.update(qid=foreign[0], condition='R1')
        record['run']['qid'] = foreign[0]
        save(self.root / 'shard-a' / 'runs' / f'{digest(list(foreign))}.json', record)
        with self.assertRaisesRegex(ValueError, 'outside the 260-run design'):
            records(self.root)

    def test_engine_error_is_recorded_once_without_retry(self):                # callback integrity on failure
        error = EngineError('model_inference_failure', 'boom')
        engine = Engine(policy=lambda item, m, f: error)
        keys = [k for k in R.design_keys(MANIFEST) if k[1] in ('C0', 'R2')][:4]
        run(self.root, engine, select=keys)
        for record in records(self.root).values():
            self.assertEqual(record['run']['result']['status'], 'failed')
            self.assertEqual(record['run']['termination_reason'], 'model_inference_failure')
            self.assertTrue(record['diagnostic']['integrity']['one_call'])
            self.assertTrue(record['diagnostic']['integrity']['callbacks_match'])
        self.assertEqual(len(engine.calls), 4)

    def test_analysis_csvs(self):
        out = A.analyze(self.class_root, self.root / 'analysis')
        self.assertEqual(out['detection'], A.EXPECTED_DETECTION)
        self.assertEqual(out['runs'], 260)
        for name in out['files']:
            self.assertTrue((self.root / 'analysis' / f'{name}.csv').exists())
        with self.assertRaises(FileExistsError):
            A.analyze(self.class_root, self.root / 'analysis')
        def table(name):
            with (self.root / 'analysis' / f'{name}.csv').open(encoding='utf-8') as stream:
                return list(csv.DictReader(stream))
        rows = table('transitions')
        self.assertEqual([(r['first'], r['second']) for r in rows[:4]], list(A.PAIRS))
        self.assertTrue(all(r['paired_items'] == '60' for r in rows))
        detection = table('by_detection')
        r0 = {r['detection']: int(r['n']) for r in detection if r['condition'] == 'R0'}
        self.assertEqual(r0, dict(detected=13, undetected=47))


def repaired(item, raw, condition=None):
    """Record shape the Runner stores, built on CPU with the same functions (no engine)."""
    condition = condition or ('CTRL' if item.group == 'control' else 'R0')
    case, state = F.build_case(item, condition)
    outcome = F.apply_repair(state, raw)
    result = F.accept(state, outcome)
    return dict(diagnostic=dict(outcome=outcome, initial_answer=case['initial_answer']),
                run=dict(result=result.model_dump()))


def first(group, test=lambda i: True):
    return next(i for i in ITEMS if i.group == group and test(i))


class ScoringTests(unittest.TestCase):
    def test_wrong_value_replaced_by_another_wrong_value_is_not_a_fix(self):
        item = first('year_selection')
        e = item.error
        injected = item.initial_response['plan']['steps'][e['step_index']]['operands'][e['operand_index']]
        right = item.reference_response['plan']['steps'][e['step_index']]['operands'][e['operand_index']]
        row = next(r for r in item.question['table'] + item.question['text'] if r['id'] == injected['evidence_id'])
        from agents.tools.numbers import extract_numbers, same_number
        numbers = [n.value for n in extract_numbers(' '.join(row.get('cells', [])) or row.get('sent', ''))]
        other = next(v for v in numbers if not same_number(v, injected['value']) and not same_number(v, right['value'])
                     and not 1900 <= v <= 2100)
        response = copy.deepcopy(item.initial_response)
        response['plan']['steps'][e['step_index']]['operands'][e['operand_index']]['value'] = other
        scored = SC.score_repair(item, repaired(item, F.raw_response(response)))
        self.assertTrue(scored['error_form_removed'])
        self.assertEqual(scored['injected_error_fixed'], 'no')
        self.assertTrue(scored['form_removed_but_not_fixed'])
        self.assertFalse(scored['candidate_answer_correct'])

    def test_document_operand_turned_into_constant_is_not_a_fix(self):
        item = first('value_not_in_evidence')
        e = item.error
        response = copy.deepcopy(item.initial_response)
        right = item.reference_response['plan']['steps'][e['step_index']]['operands'][e['operand_index']]
        response['plan']['steps'][e['step_index']]['operands'][e['operand_index']] = {'kind': 'constant',
                                                                                        'value': right['value']}
        scored = SC.score_repair(item, repaired(item, F.raw_response(response)))
        self.assertTrue(scored['document_to_constant'])
        self.assertEqual(scored['injected_error_fixed'], 'no')
        self.assertTrue(scored['candidate_answer_correct'])           # right number, wrong provenance
        self.assertTrue(scored['manual_review'])

    def test_real_fix_and_repeated_initial(self):
        for item in ITEMS:
            fixed = SC.score_repair(item, repaired(item, F.raw_response(item.reference_response)))
            self.assertTrue(fixed['candidate_answer_correct'], item.qid)
            self.assertEqual(fixed['unit_status'], 'match', item.qid)
            same = SC.score_repair(item, repaired(item, F.raw_response(item.initial_response)))
            self.assertTrue(same['repeated_initial'])
            if item.group == 'control':
                self.assertTrue(same['control_preserved'])
                self.assertFalse(same['control_damaged'])
                self.assertIsNone(fixed['injected_error_fixed'])
            else:
                self.assertEqual(fixed['injected_error_fixed'], 'yes', item.qid)
                self.assertFalse(fixed['new_error_introduced'])
                self.assertEqual(same['injected_error_fixed'], 'no', item.qid)
                self.assertFalse(same['error_form_removed'])
                self.assertFalse(same['candidate_answer_correct'], item.qid)

    def test_correct_candidate_rejected_by_recheck(self):                     # 6-2
        item = first('item_selection', lambda i: i.expected['kind'] == 'amount')
        response = copy.deepcopy(item.reference_response)
        response['unit'] = '$ billion'
        record = repaired(item, F.raw_response(response))
        scored = SC.score_repair(item, record)
        self.assertEqual(scored['revalidation'], 'failed')
        self.assertTrue(scored['candidate_answer_correct'])
        self.assertFalse(scored['accepted_answer_correct'])
        self.assertTrue(scored['correct_candidate_rejected'])
        self.assertEqual(scored['unit_status'], 'mismatch')
        self.assertEqual(record['run']['result']['status'], 'failed')

    def test_control_damaged(self):
        item = first('control', lambda i: i.expected['kind'] == 'amount')
        response = copy.deepcopy(item.reference_response)
        step = response['plan']['steps'][0]
        step['operator'] = 'add' if step['operator'] != 'add' else 'subtract'
        scored = SC.score_repair(item, repaired(item, F.raw_response(response)))
        self.assertFalse(scored['repeated_initial'])
        self.assertTrue(scored['control_damaged'])
        self.assertTrue(scored['new_error_introduced'])

    def test_equivalent_plan_is_a_fix(self):
        item = first('operand_order', lambda i: i.template == 'change')
        a, b = item.reference_response['plan']['steps'][0]['operands']
        alt = {'kind': 'plan', 'plan': {'steps': [
            {'step_id': 's1', 'operator': 'subtract', 'operands': [b, a]},
            {'step_id': 's2', 'operator': 'multiply', 'operands': [{'kind': 'result', 'step_id': 's1'},
                                                                   {'kind': 'constant', 'value': -1}]}]},
            'unit': item.reference_response['unit']}
        scored = SC.score_repair(item, repaired(item, F.raw_response(alt)))
        self.assertTrue(scored['candidate_answer_correct'])
        self.assertEqual(scored['injected_error_fixed'], 'yes')

    def test_insufficient_switch(self):
        item = first('formula')
        scored = SC.score_repair(item, repaired(item, '{"kind":"insufficient_evidence"}'))
        self.assertTrue(scored['insufficient_switch'])
        self.assertEqual(scored['injected_error_fixed'], 'no')
        self.assertFalse(scored['accepted_answer_correct'])
        self.assertIsNone(scored['unit_status'])

    def test_unit_status(self):                                                 # 6-3
        amount = dict(value=12.5, kind='amount', unit='million')
        ratio = dict(value=0.125, kind='ratio', unit=None)
        answer = lambda unit, value=12.5: dict(status='answered', answer=value, unit=unit)
        self.assertEqual(SC.unit_status(answer('million'), amount), 'match')
        self.assertEqual(SC.unit_status(answer('$ millions'), amount), 'match')
        self.assertEqual(SC.unit_status(answer('thousand'), amount), 'mismatch')
        self.assertEqual(SC.unit_status(answer('%'), amount), 'mismatch')
        self.assertEqual(SC.unit_status(answer(None), amount), 'missing')
        self.assertEqual(SC.unit_status(answer('$'), amount), 'missing')
        self.assertEqual(SC.unit_status(answer('shares'), amount), 'unverifiable')
        self.assertEqual(SC.unit_status(answer('%', 12.5), ratio), 'match')
        self.assertEqual(SC.unit_status(answer(None, 0.125), ratio), 'match')
        self.assertEqual(SC.unit_status(answer('million', 0.125), ratio), 'mismatch')
        self.assertIsNone(SC.unit_status(dict(status='failed', answer=None), ratio))
        self.assertTrue(SC.answer_correct(answer('%', 12.5), ratio))             # D07 equivalence kept
        self.assertTrue(SC.answer_correct(answer('million', 12.6), amount))      # D04 1% kept
        self.assertFalse(SC.answer_correct(answer('million', 12.7), amount))

    def test_c0_diagnostics_locate_year_and_item(self):
        for group, expected in (('year_selection', 'year_mismatch'), ('item_selection', 'item_mismatch')):
            for item in (i for i in ITEMS if i.group == group):
                self.assertEqual(SC.correspondence(item, item.initial_response), expected, item.qid)
                self.assertEqual(SC.correspondence(item, item.reference_response), 'match', item.qid)
        for item in (i for i in ITEMS if i.group == 'value_not_in_evidence'):
            self.assertEqual(SC.correspondence(item, item.initial_response), 'not_located', item.qid)


class NotebookTests(unittest.TestCase):
    def cells(self, name):
        path = Path(__file__).resolve().parents[1] / 'notebooks' / name
        return [''.join(c['source']) for c in json.loads(path.read_text(encoding='utf-8'))['cells']
                if c['cell_type'] == 'code']

    def test_notebooks_compile_and_keep_the_evaluation_file_out_of_the_runner(self):
        runner = self.cells('21_Repair_Diagnostic_Runner.ipynb')
        analysis = self.cells('22_Repair_Diagnostic_Analysis.ipynb')
        for n, source in enumerate(runner + analysis):
            compile(source.replace('!', '#!'), f'cell{n}', 'exec')
        text = '\n'.join(runner)
        self.assertIn(R.MODEL_REVISION, text)
        self.assertIn("'_smoke' if SMOKE", text)
        self.assertIn('D.verify_regeneration(names=(D.INPUTS, D.MANIFEST))', text)
        for forbidden in ('load_items', 'evaluation.jsonl', 'data_processed', 'answers'):
            self.assertNotIn(forbidden, text)
        self.assertIn('A.analyze(', '\n'.join(analysis))


if __name__ == '__main__':
    unittest.main()
