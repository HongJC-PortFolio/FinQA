"""Exploratory initial-plan prompt variants for M (A0-A3). Experiment-only.

The team prompt (planning_messages, PLAN_OUTPUT_RULES) is never modified. A variant is
built from the unchanged A0 messages and differs from A0 in exactly one element:

- A0: existing planning_messages(), unchanged.
- A1: A0 + calculator-interface instruction appended to the system message.
- A2: A0 with the existing single/multi PLAN_EXAMPLES shown as synthetic question,
      evidence and expected-response pairs (no new values, IDs or JSON examples).
- A3: A0 + step-by-step planning instruction appended to the system message.

Only the initial planning call uses the variant; M's repair prompt is untouched. The
question appears only in the user message, so the system message is a static,
per-variant prompt that can be hashed.
"""

import hashlib

from .plan_once import planning_messages
from .prompt_policy import PLAN_EXAMPLES, PLAN_OUTPUT_RULES, _MULTI, _SINGLE, _examples
from .schemas import QuestionInput

PROMPT_VARIANTS = ('A0', 'A1', 'A2', 'A3')
VARIANT_NAMES = {'A0': 'Baseline', 'A1': 'Instruction', 'A2': 'Few-shot (2)', 'A3': 'Step-by-step Planning'}

A1_INSTRUCTION = '''Strictly follow the calculation interface:
- Each binary operator requires exactly two operands.
- Each unary operator requires exactly one operand.
- Decompose complex expressions into sequential operations supported by the calculator.
- Reference intermediate results using earlier step IDs.
- Use document operands for evidence values and constant operands only for mathematical constants or required calculation factors.'''

A3_INSTRUCTION = '''Before generating the final response, consider the following steps in order:
1. Identify the quantity requested by the question.
2. Identify the necessary evidence and values.
3. Determine the mathematical relationships.
4. Determine the required calculation sequence.
5. Check that the planned operations are executable.
Return only the required JSON response.
Do not include additional explanations.'''

# A2 reuses the existing format examples; only their presentation changes.
_LINE_HEADER = 'Each line below is a SEPARATE format example. Return only ONE object.\n'
_PLACEHOLDERS = "IDs and numbers are invented placeholders; use only the current document's IDs and values.\n"
_CONTRACT, _EXAMPLE_PART = PLAN_OUTPUT_RULES.split(_LINE_HEADER)
if _EXAMPLE_PART != _PLACEHOLDERS + _examples(PLAN_EXAMPLES):
    raise RuntimeError('PLAN_OUTPUT_RULES changed; review the A2 few-shot construction')
if PLAN_EXAMPLES[0]['plan'] is not _SINGLE or PLAN_EXAMPLES[1]['plan'] is not _MULTI:
    raise RuntimeError('PLAN_EXAMPLES order changed; review the A2 few-shot construction')

A2_EXAMPLES = (
    dict(question='What is half of the reported value?',
         evidence=('example_row: Reported value = 24',), response=PLAN_EXAMPLES[0]),
    dict(question='What is the average of the two reported values?',
         evidence=('example_row: First value = 24', 'example_text: Second value = 6'), response=PLAN_EXAMPLES[1]),
)


def _a2_output_rules():
    blocks = []
    for number, example in enumerate(A2_EXAMPLES, 1):
        blocks.append(f'Example {number}\nQuestion: {example["question"]}\nEvidence:\n'
                      + '\n'.join(example['evidence']) + '\nExpected response:\n' + _examples([example['response']]))
    # Minimal wording change: examples are now multi-line blocks, not one per line.
    return (_CONTRACT + 'Each example below is a SEPARATE format example. Return only ONE object.\n' + _PLACEHOLDERS
            + '\n'.join(blocks) + '\nOther format examples (one per line):\n' + _examples(PLAN_EXAMPLES[2:]))


A2_OUTPUT_RULES = _a2_output_rules()


def variant_messages(question, variant):
    """Initial planning messages for one variant; A0 is exactly planning_messages()."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f'unknown prompt variant: {variant!r}')
    messages = planning_messages(question)
    if variant == 'A0':
        return messages
    system = messages[0]['content']
    if variant == 'A2':
        if system.count(PLAN_OUTPUT_RULES) != 1:
            raise RuntimeError('planning prompt does not contain PLAN_OUTPUT_RULES exactly once')
        system = system.replace(PLAN_OUTPUT_RULES, A2_OUTPUT_RULES)
    else:
        # Appended after the examples, separated by a blank line so it is not read as an example.
        system = system + '\n\n' + (A1_INSTRUCTION if variant == 'A1' else A3_INSTRUCTION)
    messages[0] = dict(messages[0], content=system)
    return messages


def prompt_definition(variant):
    """Static, question-independent definition of the applied initial prompt."""
    probe = QuestionInput(qid='prompt-definition', question='<question>', table=[], text=[])
    messages = variant_messages(probe, variant)
    if [m['role'] for m in messages] != ['system', 'user'] or messages[1]['content'] != probe.question:
        raise RuntimeError('unexpected planning message structure')
    system = messages[0]['content']
    return dict(prompt_variant=variant, name=VARIANT_NAMES[variant], agent='M', applies_to='initial plan call only',
                system_prompt=system, system_prompt_sha256=hashlib.sha256(system.encode('utf-8')).hexdigest(),
                user_message='question.question (verbatim)')
