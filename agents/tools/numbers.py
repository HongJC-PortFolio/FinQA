"""Conservative literal parsing; percent values remain percentage points.

No scale conversion, inferred currency, or contextual unit assignment.
Only whole numeric tokens are extracted. Malformed grouping is not split.
"""

from decimal import Decimal, InvalidOperation
import math
import re

from .models import ParsedNumber


_NUMBER = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+'
_UNITS = r'(?:%|percent|USD|EUR|GBP|JPY|dollars?|euros?|pounds?|yen|thousands?|millions?|billions?|shares?)'
_LITERAL = re.compile(
    rf'(?P<open>\()?\s*(?P<sign>[+\-−])?\s*(?P<currency>[$€£¥])?\s*'
    rf'(?P<after_sign>[+\-−])?\s*(?P<number>{_NUMBER})\s*'
    rf'(?P<unit>{_UNITS})?(?:\s+(?P<scale>thousands?|millions?|billions?))?\s*(?P<close>\))?',
    re.IGNORECASE,
)
# Capture the complete numeric-looking token first, including malformed commas.
_CANDIDATE = re.compile(
    rf'(?<![\w.,/%+\-−$€£¥(])(?:\(\s*)?[+\-−]?\s*[$€£¥]?\s*[+\-−]?'
    rf'(?:\d[\d,.]*|\.\d[\d,.]*)(?:\s*{_UNITS}(?!\w))?'
    rf'(?:\s+(?:thousands?|millions?|billions?)(?!\w))?\s*\)?'
    rf'(?:\s+{_UNITS}(?!\w))?(?:\.(?=\s|$))?'
    rf'(?![\w.,/%+\-−])', re.IGNORECASE)
_ALIASES = {'percent': '%', 'dollar': '$', 'dollars': '$', 'usd': '$', 'euros': 'euro', 'pounds': 'pound',
            'thousands': 'thousand', 'millions': 'million', 'billions': 'billion', 'shares': 'share'}


def canonical_unit(text: str) -> str:
    return ' '.join(_ALIASES.get(word.lower(), word.lower()) for word in text.split())


def explicit_unit_label(text: str) -> str | None:
    """Only a unit-only label; never infer scope from financial row names."""
    label = text.strip()
    if label.startswith('(') and label.endswith(')'):
        label = label[1:-1].strip()
    label = re.sub(r'\bin\b', ' ', label, flags=re.I).strip()
    if re.fullmatch(rf'(?:[$€£¥]|{_UNITS})(?:\s+(?:thousands?|millions?|billions?))?', label, re.I):
        return canonical_unit(label)
    return None


def parse_number(raw: str) -> ParsedNumber:
    if not isinstance(raw, str):
        raise ValueError('numeric literal must be a string')
    text = raw.strip()
    external = re.fullmatch(rf'\(([^()]*)\)\s+({_UNITS})', text, re.IGNORECASE)
    if external:
        text = f'({external[1]} {external[2]})'
    match = _LITERAL.fullmatch(text)
    if not match:
        raise ValueError('not a complete supported numeric literal')
    g = match.groupdict()
    if bool(g['open']) != bool(g['close']) or (g['sign'] and g['after_sign']):
        raise ValueError('unbalanced parentheses or multiple signs')
    sign = g['sign'] or g['after_sign']
    if g['open'] and sign:
        raise ValueError('accounting parentheses cannot also carry a sign')
    number = Decimal(g['number'].replace(',', ''))
    if g['open'] or sign in ('-', '−'):
        number = number.copy_negate()  # Unary Decimal '-' can round to context precision.
    value = int(number) if number == number.to_integral_value() else float(number)
    if isinstance(value, float) and (not math.isfinite(value) or (value == 0 and number != 0)):
        raise ValueError('numeric literal overflows or underflows the numeric schema')
    if Decimal(str(value)) != number:
        raise ValueError('literal precision cannot be preserved by the numeric schema')
    parts = [g[k] for k in ('currency', 'unit', 'scale') if g[k]]
    return ParsedNumber(raw=raw, value=value, unit=canonical_unit(' '.join(parts)) if parts else None)


def _explanatory_parenthesis_literal(text: str, start: int, raw: str) -> str | None:
    """Literal ending an explanatory parenthesis, e.g. '(approximately $100)' -> '$100'.

    Only for a candidate that failed strict parsing solely because it ends with ')'. The ')'
    must close an earlier '(' in the same text, with no other parenthesis in between, and the
    text between them must be a non-numeric explanation (letters, no digits), not a unit-only
    label such as '(USD 100)'. Accounting '(100)' never reaches here: it parses strictly.
    No word list; nested, numeric or unit-only prefixes keep the previous strict rejection.
    """
    if not raw.endswith(')') or '(' in raw:
        return None
    opening = text.rfind('(', 0, start)
    if opening < 0 or text.count('(', 0, opening) != text.count(')', 0, opening):
        return None  # No opening parenthesis, or it sits inside another (nested/unbalanced).
    prefix = text[opening + 1:start]
    if ')' in prefix or not re.search(r'[A-Za-z]', prefix) or re.search(r'\d', prefix):
        return None
    if explicit_unit_label(prefix) is not None:
        return None
    literal = raw[:-1].rstrip()
    return literal if literal and '(' not in literal and ')' not in literal else None


def extract_numbers(text: str) -> list[ParsedNumber]:
    result = []
    for match in _CANDIDATE.finditer(text):
        raw = match.group().strip()
        # A terminal sentence period is punctuation, not part of the number.
        if raw.endswith('.') and not raw.endswith('..'):
            raw = raw[:-1]
        try:
            result.append(parse_number(raw))
        except (ValueError, InvalidOperation, OverflowError):
            literal = _explanatory_parenthesis_literal(text, match.start() + len(match.group()) - len(match.group().lstrip()), raw)
            if literal is None:
                continue
            try:
                # Same strict single-literal contract; only the closing parenthesis is excluded.
                result.append(parse_number(literal))
            except (ValueError, InvalidOperation, OverflowError):
                continue
    return result


def same_number(left, right) -> bool:
    for value in (left, right):
        if type(value) not in (int, float):
            return False
        if isinstance(value, float) and not math.isfinite(value):
            return False
        if isinstance(value, int) and value.bit_length() > 4096:
            return False
    return Decimal(str(left)) == Decimal(str(right))


RESULT_REL_TOL = 1e-12
RESULT_ABS_CAP = 1e-12


def same_calculated_number(left, right) -> bool:
    """Final arithmetic consistency only; source literals still use same_number.

    Require BOTH relative closeness and a small absolute difference. No absolute
    floor around zero; no conversion to float for integers. Integral-valued floats
    also retain exact comparison, so large integer differences cannot disappear.
    This deliberately does not certify arbitrary accumulated numerical error.
    """
    if same_number(left, right):
        return True
    if type(left) is not float or type(right) is not float:
        return False
    if not math.isfinite(left) or not math.isfinite(right):
        return False
    if left.is_integer() or right.is_integer():
        return False
    if (math.isclose(left, right, rel_tol=RESULT_REL_TOL, abs_tol=0.0)
            and math.isclose(left, right, rel_tol=0.0, abs_tol=RESULT_ABS_CAP)):
        return True
    return math.nextafter(left, right) == right
