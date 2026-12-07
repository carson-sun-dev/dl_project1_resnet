"""Optional TRAIN-only partial-product reward; never import at inference.

The caller supplies metadata from validated original TRAIN rows. This module
only checks the model's own numerical claims and returns scalar rewards or
Boolean flags. It emits no solutions, corrected working, or new examples.
"""
import re

from .reward import INVALID, arithmetic_reward, parse_answer

_MIXED = re.compile(r"([0-9]{2})\s*\*\s*([0-9]{1,2})\s*-\s*([0-9]{1,2})")
_MARKER = re.compile(r"(?<![\w.])([dupqmr])\s*(:=|=|:)", re.I)
_INTEGER = re.compile(r"\s*([+-]?[0-9]{1,6})(?=$|[\s,;])")
_KEYS = "dupqmr"


def column_claims(text):
    """Parse unique lowercase integer assignments, wherever they occur.

    A duplicate, case-varied, colon, or malformed assignment invalidates that
    variable. Integer literals can be followed by whitespace, commas, semicolons
    or end-of-text; decimal/scientific notation, arithmetic RHSs, and grouped or
    overlong numbers are rejected rather than partially parsed.
    """
    if not isinstance(text, str):
        raise ValueError("Column reward requires text completions")
    # Remove only cosmetic math-mode wrappers, retaining every digit/operator.
    # In particular, a wrapped arithmetic RHS still fails the literal checks.
    text = re.sub(r"\\[()\[\]]|\${1,2}", " ", text)
    markers = {key: [] for key in _KEYS}
    for marker in _MARKER.finditer(text):
        markers[marker[1].lower()].append(marker)
    claims = {}
    for key, found in markers.items():
        if len(found) != 1:
            continue
        marker = found[0]
        if marker[1] != key or marker[2] != "=":
            continue
        suffix = text[marker.end():]
        integer = _INTEGER.match(suffix)
        if integer is None:
            continue
        remainder = suffix[integer.end():].lstrip()
        # Reject a literal that is merely the first token of an expression or
        # grouped number. A later independent assignment remains permissible.
        if (remainder and remainder[0] in "+-*/%^=.:<>0123456789"
                or re.match(r",\s*[0-9]", remainder)):
            continue
        claims[key] = (integer[1], int(integer[1]))
    return claims


def column_progress_flags(text, expression):
    """Return five gated accept/reject flags and no expected numeric values."""
    if not isinstance(expression, str):
        raise ValueError("Column reward requires original TRAIN expression strings")
    match = _MIXED.fullmatch(expression.strip())
    if match is None:
        raise ValueError("Column progress applies only to two-digit a*b-c expressions")
    a, b_text, c_text = match.groups()
    claims = column_claims(text)
    lexical = ("d" in claims and "u" in claims
               and claims["d"][0] == a[0] and claims["u"][0] == a[1])
    p_valid = lexical and "p" in claims and claims["p"][1] == claims["d"][1] * int(b_text)
    q_valid = lexical and "q" in claims and claims["q"][1] == claims["u"][1] * int(b_text)
    m_valid = (p_valid and q_valid and "m" in claims
               and claims["m"][1] == 10 * claims["p"][1] + claims["q"][1])
    r_valid = m_valid and "r" in claims and claims["r"][1] == claims["m"][1] - int(c_text)
    return lexical, p_valid, q_valid, m_valid, r_valid


def column_progress_reward(completions, answers, expressions, difficulties):
    """Half exact FINAL credit plus five 0.1 gated original-TRAIN checks.

    The exact-final component uses the unchanged official parser and supplied
    TRAIN label. Other original expression forms retain the official reward.
    Full progress requires every upstream numerical claim to be correct;
    copying the endpoint cannot validate missing or wrong intermediate claims.
    """
    if not (len(completions) == len(answers) == len(expressions) == len(difficulties)):
        raise ValueError("Column reward batch alignment differs")
    rewards = arithmetic_reward(completions, answers)
    for index, (completion, answer, expression, difficulty) in enumerate(
            zip(completions, answers, expressions, difficulties, strict=True)):
        if not isinstance(expression, str):
            raise ValueError("Column reward requires original TRAIN expression strings")
        if difficulty != "hard" or _MIXED.fullmatch(expression.strip()) is None:
            continue
        text = completion[0]["content"] if isinstance(completion, list) else completion
        final = parse_answer(text)
        exact = final != INVALID and final == int(answer)
        flags = column_progress_flags(text, expression)
        rewards[index] = 0.5 * exact + 0.1 * sum(flags)
    return rewards
