"""Fictional financial items with one injected root-cause error (strategy-B repair diagnostic).

Every company, item value, sentence and table here is generated from a fixed seed. No FinQA
dev/eval question, number, sentence, evidence layout or gold program is read or copied.

Construction order per item: scenario -> correct reference plan (symbolic) -> expected answer
computed independently from the raw scenario values -> exactly one injected root-cause error.
Model-facing parts (question, evidence, injected plan) are kept apart from evaluation-only parts
(reference plan, expected answer, pre-injection values, error metadata).
"""

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field

from agents.tools.numbers import extract_numbers, same_number

SEED = 20261217
ERROR_TYPES = ('year_selection', 'item_selection', 'formula', 'operand_order', 'unit_scale',
               'value_not_in_evidence')
GROUPS = ERROR_TYPES + ('control',)
PER_GROUP = 10
MIN_ANSWER_GAP = 0.02   # injected answers differ from the expected answer by > 2% (scoring tolerance is 1%)

LAYOUTS = ('columns', 'rows', 'text')   # years as column headers / years as row titles / sentences
NAME_A = ('Halvern', 'Ostrava', 'Brindle', 'Calloway', 'Dunmere', 'Everholt', 'Farrow', 'Glenrock', 'Harlan',
          'Ivers', 'Juniper', 'Kestrel', 'Larkspur', 'Meridel', 'Norcastle', 'Oakhurst', 'Pellam', 'Quillon',
          'Redfern', 'Stanwick', 'Torvale', 'Umber', 'Vantor', 'Wexley')
NAME_B = ('Industries', 'Holdings', 'Systems', 'Logistics', 'Materials', 'Foods', 'Energy', 'Biosciences',
          'Networks', 'Retail Group', 'Instruments', 'Chemicals')
REVENUE_ITEMS = ('net revenue', 'total revenue', 'net sales', 'operating revenues', 'total net revenues')
COST_ITEMS = ('cost of sales', 'operating expenses', 'cost of revenue', 'total operating costs')
OTHER_ITEMS = ('research and development expense', 'selling , general and administrative expense',
               'interest expense', 'income tax expense', 'capital expenditures', 'depreciation and amortization',
               'cash dividends paid', 'inventories', 'accounts receivable', 'deferred revenue', 'long-term debt',
               'restructuring charges', 'advertising expense', 'pension contributions')
SCALE_WORD = {'thousands': 'thousand', 'millions': 'million'}
NEXT_SCALE = {'thousands': ('millions', 'million'), 'millions': ('billions', 'billion')}


# ---------------------------------------------------------------- scenario

@dataclass
class Scenario:
    company: str
    scale: str                       # 'thousands' | 'millions'
    years: list                      # ascending, three consecutive years
    revenue: str
    cost: str
    others: list                     # two further items
    values: dict                     # (item, year) -> int | float
    layout: str
    evidence: dict = field(default_factory=dict)      # (item, year) -> evidence_id
    provenance: dict = field(default_factory=dict)    # (item, year) -> human-readable location (oracle)
    unit_statement: str = ''                          # where the evidence states its unit (oracle)
    question_input: dict = field(default_factory=dict)

    @property
    def items(self):
        return [self.revenue, self.cost, *self.others]


def _value(rng, scale, revenue):
    if scale == 'thousands':
        return rng.randint(150_000, 900_000) if revenue else rng.randint(2_500, 99_000)
    tenths = rng.randint(120_000, 600_000) if revenue else rng.randint(2_600, 99_000)
    if tenths % 10 == 0:
        tenths += 3
    return tenths / 10


def _fmt(value, dollar):
    text = f'{value:,.1f}' if isinstance(value, float) else f'{value:,}'
    return ('$ ' if dollar else '') + text


def make_scenario(rng, layout):
    scale = rng.choice(('thousands', 'millions'))
    start = rng.randint(2004, 2021)
    years = [start, start + 1, start + 2]
    revenue = rng.choice(REVENUE_ITEMS)
    cost = rng.choice(COST_ITEMS)
    others = rng.sample(OTHER_ITEMS, 2)
    values, used = {}, set()
    cost_share = rng.uniform(0.4, 0.75)
    for item in [revenue, cost, *others]:
        previous = None
        for year in years:
            while True:
                if item == cost:  # a fairly stable share of revenue, so margins are natural
                    base, factor = values[(revenue, year)], cost_share + rng.uniform(-0.04, 0.04)
                elif previous is None:
                    base, factor = _value(rng, scale, item == revenue), 1.0
                else:  # year-over-year movement instead of independent draws
                    base, factor = previous, 1 + rng.uniform(-0.12, 0.22)
                v = round(base * factor, 1) if isinstance(base, float) else int(base * factor)
                if isinstance(v, float) and round(v * 10) % 10 == 0:
                    v = round(v + 0.3, 1)
                if v > 0 and v not in used and not (1900 <= v <= 2100):
                    break
            used.add(v)
            values[(item, year)] = v
            previous = v
    company = f'{rng.choice(NAME_A)} {rng.choice(NAME_B)}'
    s = Scenario(company, scale, years, revenue, cost, others, values, layout)
    _render(rng, s)
    return s


def _render(rng, s):
    unit_cell = rng.choice(('( in thousands )', '( dollars in thousands )') if s.scale == 'thousands'
                           else ('( in millions )', '( dollars in millions )'))
    text, table = [], []
    employees = rng.randint(1_100, 48_000)
    order = list(s.items)
    rng.shuffle(order)
    if s.layout == 'columns':
        years = sorted(s.years, reverse=rng.random() < 0.6)
        text.append(dict(id='text_0', part='pre', sent=f'the following table summarizes selected financial data of {s.company.lower()} :'))
        table.append(dict(id='table_0', cells=[unit_cell, *[str(y) for y in years]]))
        for i, item in enumerate(order, start=1):
            table.append(dict(id=f'table_{i}', cells=[item, *[_fmt(s.values[(item, y)], i == 1) for y in years]]))
            for y in years:
                s.evidence[(item, y)] = f'table_{i}'
                s.provenance[(item, y)] = f"evidence table_{i} (row '{item}', column '{y}')"
        s.unit_statement = f"evidence table_0 header cell '{unit_cell}'"
    elif s.layout == 'rows':
        years = sorted(s.years, reverse=rng.random() < 0.5)
        text.append(dict(id='text_0', part='pre', sent=f'selected annual amounts for {s.company.lower()} are presented below {unit_cell} .'))
        table.append(dict(id='table_0', cells=[rng.choice(('year', '')), *order]))
        for i, y in enumerate(years, start=1):
            table.append(dict(id=f'table_{i}', cells=[str(y), *[_fmt(s.values[(item, y)], i == 1) for item in order]]))
            for item in order:
                s.evidence[(item, y)] = f'table_{i}'
                s.provenance[(item, y)] = f"evidence table_{i} (row '{y}', column '{item}')"
        s.unit_statement = f"evidence text_0 states '{unit_cell}'"
    else:
        word = SCALE_WORD[s.scale]
        text.append(dict(id='text_0', part='pre', sent=f'{s.company.lower()} reported the following results for the periods presented .'))
        forms = ('{item} was $ {a} {w} in {ya} , compared with $ {b} {w} in {yb} and $ {c} {w} in {yc} .',
                 'in {ya} , {item} totaled $ {a} {w} , versus $ {b} {w} in {yb} and $ {c} {w} in {yc} .',
                 '{item} amounted to $ {a} {w} , $ {b} {w} and $ {c} {w} in {ya} , {yb} and {yc} , respectively .')
        for i, item in enumerate(order, start=1):
            ys = sorted(s.years, reverse=rng.random() < 0.7)
            sent = rng.choice(forms).format(item=item, w=word, ya=ys[0], yb=ys[1], yc=ys[2],
                                            a=_fmt(s.values[(item, ys[0])], False), b=_fmt(s.values[(item, ys[1])], False),
                                            c=_fmt(s.values[(item, ys[2])], False))
            text.append(dict(id=f'text_{i}', part='pre', sent=sent))
            for y in s.years:
                s.evidence[(item, y)] = f'text_{i}'
                s.provenance[(item, y)] = f"evidence text_{i} (the amount stated for {y})"
        s.unit_statement = f"evidence text_1 to text_{len(order)} state amounts as '$ ... {word}'"
    text.append(dict(id=f'text_{len(text)}', part='post',
                     sent=f'{s.company.lower()} had approximately {employees:,} employees at the end of {max(s.years)} .'))
    s.question_input = dict(text=text, table=table)


# ---------------------------------------------------------------- templates

def cell(item, year): return ('cell', item, year)
def const(value): return ('const', value)
def res(step_id): return ('res', step_id)
def step(sid, op, *operands, role='core'): return dict(step_id=sid, operator=op, operands=list(operands), role=role)


def _pair(rng, years):
    a, b = rng.choice(((0, 1), (1, 2), (0, 2)))
    return years[a], years[b]


def _larger_first(s, x, y, year):
    return (x, y) if s.values[(x, year)] > s.values[(y, year)] else (y, x)


# name -> (multi_step, builder). A builder returns (question, symbolic steps, expected value, kind, unit, slots).
def t_change(rng, s, conv=False):
    a = rng.choice(s.items); ya, yb = _pair(rng, s.years)
    steps = [step('s1', 'subtract', cell(a, yb), cell(a, ya))]
    value = s.values[(a, yb)] - s.values[(a, ya)]
    q = rng.choice(('what was the change in {a} from {ya} to {yb}', 'by how much did {a} change between {ya} and {yb}'))
    unit = SCALE_WORD[s.scale]
    if conv:
        steps.append(step('s2', 'divide', res('s1'), const(1000), role='conversion'))
        value, unit = value / 1000, NEXT_SCALE[s.scale][1]
        q += ' , in ' + NEXT_SCALE[s.scale][0]
    return q.format(a=a, ya=ya, yb=yb) + ' ?', steps, value, 'amount', unit


def t_pct(rng, s):
    a = rng.choice(s.items); ya, yb = _pair(rng, s.years)
    steps = [step('s1', 'subtract', cell(a, yb), cell(a, ya)), step('s2', 'divide', res('s1'), cell(a, ya))]
    value = (s.values[(a, yb)] - s.values[(a, ya)]) / s.values[(a, ya)]
    q = rng.choice(('what was the percentage change in {a} from {ya} to {yb}',
                    'by what percentage did {a} change from {ya} to {yb}'))
    return q.format(a=a, ya=ya, yb=yb) + ' ?', steps, value, 'ratio', None


def t_ratio(rng, s):
    a = rng.choice([s.cost, *s.others]); y = rng.choice(s.years)
    steps = [step('s1', 'divide', cell(a, y), cell(s.revenue, y))]
    value = s.values[(a, y)] / s.values[(s.revenue, y)]
    q = rng.choice(('what percentage of {r} did {a} represent in {y}', 'in {y} , what was {a} as a percentage of {r}'))
    return q.format(a=a, r=s.revenue, y=y) + ' ?', steps, value, 'ratio', None


def t_sum(rng, s, conv=False):
    a, b = rng.sample([s.cost, *s.others], 2); y = rng.choice(s.years)
    steps = [step('s1', 'add', cell(a, y), cell(b, y))]
    value = s.values[(a, y)] + s.values[(b, y)]
    q = rng.choice(('what was the combined total of {a} and {b} in {y}', 'in {y} , what were {a} and {b} in total'))
    unit = SCALE_WORD[s.scale]
    if conv:
        steps.append(step('s2', 'divide', res('s1'), const(1000), role='conversion'))
        value, unit = value / 1000, NEXT_SCALE[s.scale][1]
        q += ' , in ' + NEXT_SCALE[s.scale][0]
    return q.format(a=a, b=b, y=y) + ' ?', steps, value, 'amount', unit


def t_avg(rng, s):
    a = rng.choice(s.items); ya, yb = _pair(rng, s.years)
    steps = [step('s1', 'add', cell(a, ya), cell(a, yb)), step('s2', 'divide', res('s1'), const(2))]
    value = (s.values[(a, ya)] + s.values[(a, yb)]) / 2
    q = rng.choice(('what was the average {a} for {ya} and {yb}', 'what was the average of {a} in {ya} and {yb}'))
    return q.format(a=a, ya=ya, yb=yb) + ' ?', steps, value, 'amount', SCALE_WORD[s.scale]


def t_margin(rng, s):
    y = rng.choice(s.years)
    steps = [step('s1', 'subtract', cell(s.revenue, y), cell(s.cost, y)), step('s2', 'divide', res('s1'), cell(s.revenue, y))]
    value = (s.values[(s.revenue, y)] - s.values[(s.cost, y)]) / s.values[(s.revenue, y)]
    q = rng.choice(('in {y} , what percentage of {r} remained after {c}',
                    'what was {r} less {c} as a percentage of {r} in {y}'))
    return q.format(r=s.revenue, c=s.cost, y=y) + ' ?', steps, value, 'ratio', None


def t_diff(rng, s):
    y = rng.choice(s.years)
    a, b = _larger_first(s, *rng.sample([s.cost, *s.others], 2), y)
    steps = [step('s1', 'subtract', cell(a, y), cell(b, y))]
    value = s.values[(a, y)] - s.values[(b, y)]
    q = rng.choice(('how much greater was {a} than {b} in {y}', 'in {y} , by how much did {a} exceed {b}'))
    return q.format(a=a, b=b, y=y) + ' ?', steps, value, 'amount', SCALE_WORD[s.scale]


def t_conv(rng, s):
    a = rng.choice(s.items); y = rng.choice(s.years)
    steps = [step('s1', 'divide', cell(a, y), const(1000), role='conversion')]
    big, word = NEXT_SCALE[s.scale]
    q = rng.choice(('what was {a} in {y} , in {big}', 'expressed in {big} , what was {a} in {y}'))
    return q.format(a=a, y=y, big=big) + ' ?', steps, s.values[(a, y)] / 1000, 'amount', word


TEMPLATES = {
    'change': (False, t_change), 'ratio': (False, t_ratio), 'sum': (False, t_sum), 'difference': (False, t_diff),
    'conversion': (False, t_conv),
    'percent_change': (True, t_pct), 'average': (True, t_avg), 'margin': (True, t_margin),
    'change_conversion': (True, lambda rng, s: t_change(rng, s, conv=True)),
    'sum_conversion': (True, lambda rng, s: t_sum(rng, s, conv=True)),
}
ELIGIBLE = {
    'year_selection': ('change', 'ratio', 'sum', 'difference', 'conversion',
                       'percent_change', 'average', 'margin', 'change_conversion', 'sum_conversion'),
    'item_selection': ('change', 'ratio', 'sum', 'difference', 'conversion',
                       'percent_change', 'average', 'margin', 'change_conversion', 'sum_conversion'),
    'formula': ('change', 'ratio', 'sum', 'difference', 'percent_change', 'average', 'margin',
                'change_conversion', 'sum_conversion'),
    'operand_order': ('change', 'ratio', 'difference', 'percent_change', 'margin', 'change_conversion'),
    'unit_scale': ('conversion', 'change_conversion', 'sum_conversion'),
    'value_not_in_evidence': ('change', 'ratio', 'sum', 'difference', 'conversion',
                              'percent_change', 'average', 'margin', 'change_conversion', 'sum_conversion'),
    'control': ('change', 'ratio', 'sum', 'difference', 'conversion',
                'percent_change', 'average', 'margin', 'change_conversion', 'sum_conversion'),
}
FORMULA_SWAP = {'add': 'subtract', 'subtract': 'add', 'divide': 'subtract', 'multiply': 'divide'}


# ---------------------------------------------------------------- resolve / evaluate

def resolve(s, steps, unit):
    """Symbolic steps -> PlannedResponse dict in the key order a model writes it."""
    out = []
    for st in steps:
        ops = []
        for o in st['operands']:
            if o[0] == 'cell':
                ops.append({'kind': 'document', 'value': s.values[(o[1], o[2])], 'evidence_id': s.evidence[(o[1], o[2])]})
            elif o[0] == 'badcell':
                ops.append({'kind': 'document', 'value': o[3], 'evidence_id': s.evidence[(o[1], o[2])]})
            elif o[0] == 'const':
                ops.append({'kind': 'constant', 'value': o[1]})
            else:
                ops.append({'kind': 'result', 'step_id': o[1]})
        out.append({'step_id': st['step_id'], 'operator': st['operator'], 'operands': ops})
    return {'kind': 'plan', 'plan': {'steps': out}, 'unit': unit}


def evaluate(response):
    """Independent arithmetic for a resolved plan (not agents.tools.execute_plan)."""
    results = {}
    fns = {'add': lambda a, b: a + b, 'subtract': lambda a, b: a - b, 'multiply': lambda a, b: a * b,
           'divide': lambda a, b: a / b}
    for st in response['plan']['steps']:
        vals = [results[o['step_id']] if o['kind'] == 'result' else o['value'] for o in st['operands']]
        results[st['step_id']] = fns[st['operator']](*vals)
    return results[response['plan']['steps'][-1]['step_id']]


# ---------------------------------------------------------------- injection

def _document_slots(steps):
    return [(i, j) for i, st in enumerate(steps) for j, o in enumerate(st['operands']) if o[0] == 'cell']


def evidence_numbers(s):
    """Every number the existing parser finds anywhere in the item's evidence (cells and sentences)."""
    found = []
    for row in s.question_input['table']:
        for c in row['cells']:
            found += [n.value for n in extract_numbers(c)]
    for t in s.question_input['text']:
        found += [n.value for n in extract_numbers(t['sent'])]
    return found


def _perturb(rng, value, forbidden):
    for _ in range(200):
        if isinstance(value, float):
            digits = list(f'{value:.1f}'.replace('.', ''))
        else:
            digits = list(str(value))
        mode = rng.choice(('transpose', 'shift'))
        if mode == 'transpose' and len(digits) > 2:
            k = rng.randrange(1, len(digits) - 1)
            digits[k], digits[k + 1] = digits[k + 1], digits[k]
            text = ''.join(digits)
            new = int(text) / 10 if isinstance(value, float) else int(text)
        else:
            delta = rng.choice((-1, 1)) * rng.uniform(0.02, 0.09) * value
            new = round(value + delta, 1) if isinstance(value, float) else int(round(value + delta))
        if isinstance(new, float) and round(new * 10) % 10 == 0:
            new = round(new + 0.2, 1)
        if new != value and new > 0 and not (1900 <= new <= 2100) and \
                not any(same_number(n, new) for n in forbidden):
            return new
    raise RuntimeError('could not perturb value')


def inject(rng, s, error_type, template, steps):
    """Exactly one root-cause change. Returns (new steps, error metadata with evaluation-only parts)."""
    steps = copy.deepcopy(steps)
    if error_type == 'year_selection':
        slots = _document_slots(steps)
        i, j = rng.choice(slots)
        _, item, year = steps[i]['operands'][j]
        used = {o[2] for st in steps for o in st['operands'] if o[0] == 'cell'}
        choices = [y for y in s.years if y not in used] or [y for y in s.years if y != year]
        new_year = rng.choice(choices)
        steps[i]['operands'][j] = cell(item, new_year)
        return steps, dict(step_index=i, operand_index=j, mode='other_year_same_item',
                           original=dict(item=item, year=year), injected=dict(item=item, year=new_year),
                           wrong_cell=(item, new_year))
    if error_type == 'item_selection':
        i, j = rng.choice(_document_slots(steps))
        _, item, year = steps[i]['operands'][j]
        used = {o[1] for st in steps for o in st['operands'] if o[0] == 'cell'}
        new_item = rng.choice([x for x in s.items if x not in used])
        steps[i]['operands'][j] = cell(new_item, year)
        return steps, dict(step_index=i, operand_index=j, mode='other_item_same_year',
                           original=dict(item=item, year=year), injected=dict(item=new_item, year=year),
                           wrong_cell=(new_item, year))
    if error_type == 'formula':
        i = next(k for k, st in enumerate(steps) if st['role'] == 'core')
        old = steps[i]['operator']
        steps[i]['operator'] = FORMULA_SWAP[old]
        return steps, dict(step_index=i, operand_index=None, mode=f'{old}->{FORMULA_SWAP[old]}',
                           original=dict(operator=old), injected=dict(operator=FORMULA_SWAP[old]))
    if error_type == 'operand_order':
        cands = [k for k, st in enumerate(steps) if st['role'] == 'core' and st['operator'] in ('subtract', 'divide')]
        i = rng.choice(cands)
        steps[i]['operands'].reverse()
        return steps, dict(step_index=i, operand_index=None, mode=f"{steps[i]['operator']}_operands_swapped",
                           original=dict(order='reference'), injected=dict(order='reversed'))
    if error_type == 'unit_scale':
        i = next(k for k, st in enumerate(steps) if st['role'] == 'conversion')
        modes = ['wrong_factor', 'wrong_direction'] + (['omitted'] if len(steps) > 1 else [])
        mode = rng.choice(modes)
        if mode == 'wrong_factor':
            factor = rng.choice((100, 1_000_000))
            steps[i]['operands'][1] = const(factor)
            injected = dict(conversion=f'divide by {factor}')
        elif mode == 'wrong_direction':
            steps[i]['operator'] = 'multiply'
            injected = dict(conversion='multiply by 1000')
        else:
            del steps[i]
            injected = dict(conversion='none')
        return steps, dict(step_index=i, operand_index=1 if mode == 'wrong_factor' else None, mode=mode,
                           original=dict(conversion='divide by 1000'), injected=injected)
    if error_type == 'value_not_in_evidence':
        i, j = rng.choice(_document_slots(steps))
        _, item, year = steps[i]['operands'][j]
        new = _perturb(rng, s.values[(item, year)], evidence_numbers(s))
        steps[i]['operands'][j] = ('badcell', item, year, new)
        return steps, dict(step_index=i, operand_index=j, mode='perturbed_value',
                           original=dict(item=item, year=year, value=s.values[(item, year)]),
                           injected=dict(item=item, year=year, value=new))
    raise ValueError(error_type)


# ---------------------------------------------------------------- oracle feedback (R1 / R2)

TYPE_TEXT = {
    'year_selection': 'year selection - the value at this location is taken from a period other than the one the question requires.',
    'item_selection': 'line-item selection - the value at this location belongs to a different financial item than the question requires.',
    'formula': 'calculation relationship - the operator at this location does not implement the relationship the question asks for.',
    'operand_order': 'operand order - the operands at this location are in the wrong order.',
    'unit_scale': 'unit or scale - the unit/scale conversion applied at this location is wrong.',
    'value_not_in_evidence': 'value not in evidence - the value at this location does not occur in its cited evidence.',
}


def _location(step_id, operand_index):
    return f'step {step_id}' + (f', operand {operand_index + 1}' if operand_index is not None else '')


def oracle_feedback(s, question, error_type, error, injected_steps, injected_response):
    """R1 lines (location + type) and R2 lines (explicit evidence relationships). Never the fix."""
    if error['mode'] == 'omitted':
        step_id = injected_steps[-1]['step_id']
        location = f'the final step ({step_id}); a step may be missing after it'
    else:
        step_id = injected_steps[error['step_index']]['step_id']
        location = _location(step_id, error['operand_index'])
    r1 = [f'Location: {location}', f'Error type: {TYPE_TEXT[error_type]}']
    r2 = []
    qyears = [y for y in s.years if str(y) in question]
    if error_type == 'year_selection':
        item, year = error['wrong_cell']
        r2 += [f'Years named in the question: {", ".join(map(str, qyears))}',
               f'The value at this location comes from {s.provenance[(item, year)]}.']
    elif error_type == 'item_selection':
        item, year = error['wrong_cell']
        r2 += [f'The value at this location comes from {s.provenance[(item, year)]}.']
    elif error_type in ('formula', 'operand_order'):
        st = injected_steps[error['step_index']]
        for k, o in enumerate(st['operands'], start=1):
            if o[0] == 'cell':
                r2.append(f'Operand {k} of step {st["step_id"]} comes from {s.provenance[(o[1], o[2])]}.')
            elif o[0] == 'res':
                r2.append(f'Operand {k} of step {st["step_id"]} is the result of step {o[1]}.')
            else:
                r2.append(f'Operand {k} of step {st["step_id"]} is the constant {o[1]}.')
    elif error_type == 'unit_scale':
        r2 += [f'Unit stated in the evidence: {s.unit_statement}.',
               f'Unit requested by the question: {NEXT_SCALE[s.scale][0]}.',
               f'Conversion applied in the current response: {error["injected"]["conversion"]}; declared final unit: '
               f'{injected_response["unit"]}.']
    elif error_type == 'value_not_in_evidence':
        item, year = error['injected']['item'], error['injected']['year']
        eid = s.evidence[(item, year)]
        r2 += [f'The value {error["injected"]["value"]} cited from {eid} occurs in that evidence: no.']
    return r1, r1 + r2


# ---------------------------------------------------------------- dataset

@dataclass
class DiagnosticItem:
    qid: str
    group: str
    template: str
    multi_step: bool
    layout: str
    question: dict              # model-facing QuestionInput (qid, question, text, table)
    initial_response: dict      # model-facing plan (injected error, or the reference for controls)
    reference_response: dict    # evaluation only
    expected: dict              # evaluation only: value, kind ('amount'|'ratio'), unit
    error: dict | None          # evaluation only (None for controls)
    oracle_r1: list             # diagnostic lines for R1 (empty for controls)
    oracle_r2: list             # diagnostic lines for R2 (empty for controls)

    def to_dict(self):
        return dict(self.__dict__)


def _plan_order(rng, group):
    eligible = list(ELIGIBLE[group])
    single = [t for t in eligible if not TEMPLATES[t][0]]
    multi = [t for t in eligible if TEMPLATES[t][0]]
    rng.shuffle(single); rng.shuffle(multi)
    want_single = PER_GROUP // 2 if single and multi else (PER_GROUP if single else 0)
    picks = [single[k % len(single)] for k in range(want_single)] + \
            [multi[k % len(multi)] for k in range(PER_GROUP - want_single)]
    layouts = [LAYOUTS[k % len(LAYOUTS)] for k in range(PER_GROUP)]
    rng.shuffle(layouts)
    return list(zip(picks, layouts))


def build_dataset(seed=SEED):
    rng = random.Random(seed)
    drafts = []
    for group in GROUPS:
        for template, layout in _plan_order(rng, group):
            s = make_scenario(rng, layout)
            multi, builder = TEMPLATES[template]
            question, steps, value, kind, unit = builder(rng, s)
            reference = resolve(s, steps, unit)
            if group == 'control':
                initial, error, r1, r2 = copy.deepcopy(reference), None, [], []
            else:
                # The injected answer must differ from the expected answer by more than the scoring
                # tolerance (1% relative, D04); otherwise the error could not be observed in the answer.
                for _ in range(50):
                    bad_steps, meta = inject(rng, s, group, template, steps)
                    initial = resolve(s, bad_steps, unit)
                    if abs(evaluate(initial) - value) > MIN_ANSWER_GAP * abs(value):
                        break
                else:
                    raise RuntimeError(f'{group}/{template}: injection does not change the answer enough')
                r1, r2 = oracle_feedback(s, question, group, meta, bad_steps, initial)
                meta = {k: v for k, v in meta.items() if k != 'wrong_cell'}
                meta['type'] = group
                meta['step_id'] = None if meta['mode'] == 'omitted' else bad_steps[meta['step_index']]['step_id']
                error = meta
            drafts.append((group, template, multi, layout, question, s.question_input, initial, reference,
                           dict(value=value, kind=kind, unit=unit), error, r1, r2))
    rng.shuffle(drafts)   # qids do not reveal the group
    items = []
    for n, (group, template, multi, layout, question, qi, initial, reference, expected, error, r1, r2) in enumerate(drafts, 1):
        qid = f'RD{n:03d}'
        items.append(DiagnosticItem(qid, group, template, multi, layout,
                                    dict(qid=qid, question=question, text=qi['text'], table=qi['table']),
                                    initial, reference, expected, error, r1, r2))
    return items


def dataset_sha256(items):
    return hashlib.sha256(json.dumps([i.to_dict() for i in items], sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()
