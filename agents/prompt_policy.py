"""Shared D05/precision guidance. No grading rules or answer metadata."""

ANSWER_POLICY = '''If the necessary values can be found in document evidence identified by ID,
calculate and answer; otherwise report insufficient_evidence (P0: INSUFFICIENT_INFORMATION).
Do not estimate missing values from other items or fill them with outside knowledge.
Normal multi-step arithmetic and reverse calculations from explicitly documented numbers are allowed.
An approximate number explicitly written in the document may be used as that documented value.
Keep execution failure (failed) distinct from insufficient evidence. Preserve sufficient precision;
do not unnecessarily round intermediate calculations. No separate approximate-answer mode exists.'''
import json


# Format-only examples: invented IDs/values, never question-specific demonstrations.
_SINGLE = {'steps': [{'step_id': 's1', 'operator': 'divide', 'operands': [
    {'kind': 'document', 'value': 24, 'evidence_id': 'example_row'},
    {'kind': 'constant', 'value': 2}]}]}
_MULTI = {'steps': [
    {'step_id': 's1', 'operator': 'add', 'operands': [
        {'kind': 'document', 'value': 24, 'evidence_id': 'example_row'},
        {'kind': 'document', 'value': 6, 'evidence_id': 'example_text'}]},
    {'step_id': 's2', 'operator': 'divide', 'operands': [
        {'kind': 'result', 'step_id': 's1'}, {'kind': 'constant', 'value': 2}]}]}

REACT_EXAMPLES = [
    {'action': 'tool', 'tool': 'search_evidence', 'arguments': {'query': 'revenue'}},
    {'action': 'tool', 'tool': 'execute_plan', 'arguments': {'plan': _SINGLE}},
    {'action': 'final', 'result': {'status': 'answered', 'answer': 12, 'unit': None,
                                 'evidence_ids': ['example_row'], 'calculation_summary': None}},
    {'action': 'final', 'result': {'status': 'insufficient_evidence', 'answer': None}},
]
PLAN_EXAMPLES = [
    {'kind': 'plan', 'plan': _SINGLE, 'unit': None},
    {'kind': 'plan', 'plan': _MULTI, 'unit': None},
    {'kind': 'direct', 'operand': {'kind': 'document', 'value': 24, 'evidence_id': 'example_row'}, 'unit': None},
    {'kind': 'insufficient_evidence'},
]


def _examples(values):
    return '\n'.join(json.dumps(v, separators=(',', ':')) for v in values)


REACT_OUTPUT_RULES = '''Output contract: the top-level action is exactly "tool" or "final".
A tool name belongs in tool, never in action. Do not add Action/toolAction wrappers.
Final answers require {"action":"final","result":{...}}, including insufficient_evidence.
Each line below is a SEPARATE format example, not a sequence to follow. Return only ONE object.
IDs and numbers are invented placeholders; use only the current document's IDs and values.
''' + _examples(REACT_EXAMPLES)

PLAN_OUTPUT_RULES = '''Output contract: top-level kind is "plan", "direct", or "insufficient_evidence".
A calculation plan uses top-level kind "plan", never "planned_response".
For kind=plan put steps inside plan. Do not use a CalculationPlan wrapper or JSON Schema $ref.
Every operand has kind=document/value/evidence_id, kind=constant/value, or kind=result/step_id.
A value taken from a table is still kind=document, never kind=table.
unit is allowed only as a top-level field of a plan or direct response; never put unit
inside plan, steps, or any operand (including constant).
document is an operand kind, never an operator. A result may refer only to an EARLIER step.
Never reorder steps or create forward references. Return a plan, not the computed final answer.
Each line below is a SEPARATE format example. Return only ONE object.
IDs and numbers are invented placeholders; use only the current document's IDs and values.
''' + _examples(PLAN_EXAMPLES)
