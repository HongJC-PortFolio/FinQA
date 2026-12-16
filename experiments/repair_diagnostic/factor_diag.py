"""Insufficient-evidence switch diagnosis on the value_not_in_evidence items (diagnostic only; not M).

In the repair diagnostic, R1/R2 switched 9 of 10 value_not_in_evidence items to insufficient_evidence
(R0: 0). Three conditions each change exactly ONE line of the R1 diagnostic note; everything else is R1
(same items, initial plans, evidence and order, A1 messages, execution and check report, neutral review
instruction, B5 contract and grammar, model and generation settings, one model call):

  DIAG_F1  error-type line: the explanation says a mismatch of the selected value alone does not establish
           that the question is unanswerable, and asks to recheck the supplied evidence (no answer, no
           evidence location, insufficient_evidence still allowed)
  DIAG_F2  location line: 1-based "operand k" -> "operand_index k-1 (zero-based)", the check report's indexing
  DIAG_F3  error-type line: the explanation repeating the check report is removed (type name kept)

Targets are selected from the model-facing file only: R1 items whose note names the value_not_in_evidence
type. The operational verifier, the R0/R1/R2 store and the diagnostic data are not changed.
Store: <root>/<shard>/ (runner_storage format), conditions DIAG_F1..3, repetition 1.
"""

import copy
import hashlib
import re
import time
from pathlib import Path

from experiments.agent_runner import provenance
from experiments.runner_storage import digest
from . import analysis as A
from . import data as D
from . import feedback as F
from . import runner as R
from . import synthetic as S
from .c0_repair import _write, completed, execute

CONDITIONS = ('DIAG_F1', 'DIAG_F2', 'DIAG_F3')
BASE = 'R1'
TYPE_LINE = 'Error type: ' + S.TYPE_TEXT['value_not_in_evidence']
F1_LINE = ('Error type: value not in evidence - The selected operand value does not match its cited evidence. '
           'This mismatch alone does not establish that the question is unanswerable. '
           'Recheck the supplied evidence before deciding.')
F3_LINE = 'Error type: value not in evidence.'
_LOCATION = re.compile(r'^Location: step (\S+), operand (\d+)$')
SETTINGS = dict(R.SETTINGS, conditions=list(CONDITIONS), experiment='repair_diagnostic_factor')


def _f2(line):
    match = _LOCATION.match(line)
    if not match:
        return line
    return f'Location: step {match.group(1)}, operand_index {int(match.group(2)) - 1} (zero-based)'


TRANSFORMS = {'DIAG_F1': lambda line: F1_LINE if line == TYPE_LINE else line,
              'DIAG_F2': _f2,
              'DIAG_F3': lambda line: F3_LINE if line == TYPE_LINE else line}


def note_lines(item, condition):
    """The R1 note with exactly one line changed for `condition`."""
    lines = [TRANSFORMS[condition](line) for line in item.oracle_r1]
    if sum(a != b for a, b in zip(lines, item.oracle_r1)) != 1:
        raise ValueError(f'{item.qid}: {condition} must change exactly one R1 line')
    return lines


def variant_item(item, condition):
    """A model-facing item whose R1 note is the condition's note (nothing else differs)."""
    values = {name: copy.deepcopy(getattr(item, name)) for name in D.MODEL_FIELDS}
    values['oracle_r1'] = note_lines(item, condition)
    return D.ModelItem(**values)


def targets(items, manifest):
    """R1 items whose note names the value_not_in_evidence type (model-facing data only)."""
    return [i for i in items if i.qid in manifest['design'][BASE] and TYPE_LINE in i.oracle_r1]


def message_diff(item, condition):
    """CPU check: the condition's model input vs R1's differs in exactly one line of the last message."""
    r1, _ = F.build_case(item, BASE)
    new, _ = F.build_case(variant_item(item, condition), BASE)
    same_prefix = r1['messages'][:-1] == new['messages'][:-1]
    old_lines, new_lines = r1['messages'][-1]['content'].split('\n'), new['messages'][-1]['content'].split('\n')
    changed = [(a, b) for a, b in zip(old_lines, new_lines) if a != b]
    ok = (same_prefix and len(old_lines) == len(new_lines) and len(changed) == 1
          and r1['response_format'] == new['response_format'] and r1['contract'] == new['contract'])
    return dict(qid=item.qid, condition=condition, single_line_change=ok,
                removed=changed[0][0] if changed else None, added=changed[0][1] if changed else None)


def definition():
    return dict(base=BASE, conditions=list(CONDITIONS), type_line=TYPE_LINE, f1_line=F1_LINE, f3_line=F3_LINE,
                f2_rule='Location: step <id>, operand <k> -> Location: step <id>, operand_index <k-1> (zero-based)',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest())


def design(items, manifest, conditions=CONDITIONS):
    return [(i.qid, c, 1) for c in conditions for i in targets(items, manifest)]


def static_setup(items, manifest, revision):
    chosen = targets(items, manifest)
    return dict(settings=dict(SETTINGS, revision=revision, repetitions=[1]),
                dataset=dict(sha256=manifest['dataset_sha256'], inputs_sha256=manifest['files'][D.INPUTS]['sha256'],
                             qids=[i.qid for i in chosen]),          # store universe = targets x conditions
                prompts=F.definition(), factors=definition(), formats={c: R.FORMATS[BASE] for c in CONDITIONS})


def check_base(base_root, items, manifest):
    """Stored R0/R1/R2 runs of the targets exist and R1 saw exactly the current R1 note (read only)."""
    records = R.completed(base_root, manifest)
    for item in targets(items, manifest):
        for condition in ('R0', 'R1', 'R2'):
            if (item.qid, condition, 1) not in records:
                raise ValueError(f'stored {condition} run of {item.qid} is missing')
        if records[(item.qid, BASE, 1)]['diagnostic']['diagnostic_block'] != F.diagnostic_block(item, BASE):
            raise ValueError(f'{item.qid}: stored R1 note differs from the current R1 note')
    return records


def run(root, *, engine_factory, revision=R.MODEL_REVISION, data_dir=D.DATA_DIR, base_root=None, select=None,
        resume=False, runtime=None, provenance_factory=provenance, shard=None, require_t4=True,
        clock=time.perf_counter):
    """Run the design keys (all 30, or `select`) not yet stored under root. One repair call each."""
    items, manifest = D.load_inputs(data_dir)
    lookup = {i.qid: i for i in items}
    allowed = design(items, manifest)
    wanted = allowed if select is None else [tuple(k) for k in select]
    if not set(wanted) <= set(allowed):
        raise ValueError(f'selected keys outside the design: {sorted(set(wanted) - set(allowed))[:5]}')
    bad = [d for d in (message_diff(lookup[q], c) for q, c, _ in wanted) if not d['single_line_change']]
    if bad:
        raise ValueError(f'condition inputs are not single-line changes of R1: {bad[:2]}')
    if base_root is not None:
        check_base(base_root, items, manifest)

    def job(identity, engine, monitor):
        qid, condition, _ = identity
        changed = variant_item(lookup[qid], condition)
        outcome, diagnostic = R.run_repair(changed, BASE, engine, monitor, clock)
        diagnostic.update(condition=condition, base_condition=BASE, r1_block=F.diagnostic_block(lookup[qid], BASE))
        return outcome, diagnostic

    return execute(root, static_setup(items, manifest, revision), wanted, job, run_settings=SETTINGS,
                   measurement=dict(scope='as runner.py repair runs; one repair call per run'),
                   engine_factory=engine_factory, revision=revision, resume=resume, runtime=runtime,
                   provenance_factory=provenance_factory, shard=shard, require_t4=require_t4,
                   data_sha256=manifest['dataset_sha256'])


def status(root, data_dir=D.DATA_DIR):
    items, manifest = D.load_inputs(data_dir)
    allowed = design(items, manifest)
    done = completed(root)
    bad = [list(k) for k, r in sorted(done.items())
           if not all(r['diagnostic']['integrity'][n] for n in ('one_call', 'constrained_format_ok', 'callbacks_match'))]
    return dict(expected=len(allowed), completed=sum(k in done for k in allowed),
                missing=[list(k) for k in allowed if k not in done],
                foreign=[list(k) for k in done if k not in allowed], integrity_failures=bad)


# ---------------------------------------------------------------- analysis (CPU; evaluation file)

FLAGS = A.REPAIR_FLAGS + ('plan_executed', 'value_mismatch_after')
COMPARE = tuple((base, c) for base in ('R0', 'R1') for c in CONDITIONS) + (('R1', 'R2'),)


def analyze(root, base_root, output, data_dir=D.DATA_DIR, require_complete=True):
    """R0/R1/R2 (stored, read only) and DIAG_F1..3 on the same items: per-run rows, summary, transitions."""
    items, manifest = D.load_items(data_dir)
    chosen = {i.qid for i in targets(items, manifest)}
    state = status(root, data_dir)
    if require_complete and (state['missing'] or state['foreign']):
        raise ValueError(f"incomplete DIAG store: missing {state['missing'][:3]}, foreign {state['foreign'][:3]}")
    base = {k: r for k, r in check_base(base_root, items, manifest).items()
            if k[0] in chosen and k[1] in ('R0', 'R1', 'R2')}
    records = {**base, **completed(root)}
    detected, _ = A.detection([i for i in items if i.qid in chosen])
    table = A.rows([i for i in items if i.qid in chosen], records, detected)
    for row in table:
        outcome = records[(row['qid'], row['condition'], 1)]['diagnostic']['outcome']
        codes = outcome.get('revalidation_issue_codes')
        row.update(plan_executed=row['response_kind'] == 'plan' and row['executed'],
                   value_mismatch_after=('value_mismatch' in codes) if codes is not None else None)
    summary = A.summarize(table, ['condition'], FLAGS, A.FIX_LABELS)
    by = {(r['qid'], r['condition']): r for r in table}
    transitions = []
    for first, second in COMPARE:
        for basis in ('accepted_answer_correct', 'insufficient_switch'):
            counts = {'C->C': 0, 'C->W': 0, 'W->C': 0, 'W->W': 0}
            for qid in sorted(chosen):
                if (qid, first) in by and (qid, second) in by:
                    x, y = by[(qid, first)][basis], by[(qid, second)][basis]
                    counts[('C' if x else 'W') + '->' + ('C' if y else 'W')] += 1
            transitions.append(dict(basis=basis, first=first, second=second, paired=sum(counts.values()), **counts,
                                    mcnemar_exact_p=A.mcnemar_exact(counts['C->W'], counts['W->C'])))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _write(output, {'per_run': table, 'summary': summary, 'transitions': transitions,
                    'message_diff': [message_diff(i, c) for c in CONDITIONS for i in targets(*D.load_inputs(data_dir))]})
    return dict(output=str(output), runs=len(table), summary=summary, transitions=transitions, status=state)
