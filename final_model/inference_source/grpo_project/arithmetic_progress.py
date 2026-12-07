"""Optional TRAIN-only checks of model-written arithmetic proofs.

Only scalar rewards and Boolean proof flags are public outputs. Expected or
corrected intermediate values are never emitted as training targets. The caller
supplies validated original TRAIN metadata; inference must not use this module.
"""
import re

from .reward import INVALID, arithmetic_reward, parse_answer

_INTEGER = r"[+-]?[0-9]{1,6}"
_EQUALITY = re.compile(rf"({_INTEGER})\s*([+*\-])\s*({_INTEGER})\s*=\s*(.*)")
_FORMS = (
    ("mixed", "hard", re.compile(r"([0-9]{2})\s*\*\s*([0-9]{1,2})\s*-\s*([0-9]{1,2})")),
    ("precedence", "medium", re.compile(r"([0-9]{1,2})\s*\+\s*([0-9]{1,2})\s*\*\s*([0-9]{1,2})")),
    ("parenthesized", "hard", re.compile(r"\(\s*([0-9]{1,2})\s*-\s*([0-9]{1,2})\s*\)\s*\*\s*([0-9]{1,2})")),
)


def _form(expression):
    if not isinstance(expression, str):
        raise ValueError("Scaffold progress requires original TRAIN expression strings")
    for name, difficulty, pattern in _FORMS:
        match = pattern.fullmatch(expression.strip())
        if match:
            return name, difficulty, match.groups()
    return None


def _key(left, operator, right):
    if operator in {"+", "*"} and left > right:
        left, right = right, left
    return operator, left, right


def _claims(text):
    if not isinstance(text, str):
        raise ValueError("Scaffold progress requires text completions")
    text = re.sub(r"\\(?:times|cdot)(?![A-Za-z])|×", "*", text)
    text = re.sub(r"\\[()\[\]]|\${1,2}", " ", text)
    claims, conflicts = {}, set()
    for line in text.splitlines():
        match = _EQUALITY.fullmatch(line.strip())
        if match is None:
            continue
        left, operator, right, result = match.groups()
        key = _key(int(left), operator, int(right))
        if re.fullmatch(_INTEGER, result.strip()) is None:
            conflicts.add(key)
            continue
        result = int(result)
        if key in claims and claims[key] != result:
            conflicts.add(key)
        claims[key] = result
    return {key: value for key, value in claims.items() if key not in conflicts}


def _verified(claims, left, operator, right):
    """Return only a verified own-claim RHS, or None; never a computed correction."""
    value = claims.get(_key(left, operator, right))
    if value is None:
        return None
    correct = (value == left * right if operator == "*" else
               value == left + right if operator == "+" else value == left - right)
    return value if correct else None


def scaffold_progress_flags(text, expression):
    """Check required bound steps, gating every dependency on correct own claims."""
    form = _form(expression)
    if form is None:
        raise ValueError("Scaffold progress requires an original composite TRAIN form")
    name, _, operands = form
    claims = _claims(text)
    a, b, c = map(int, operands)
    if name == "mixed":
        p = _verified(claims, b, "*", int(operands[0][0]))
        q = _verified(claims, b, "*", int(operands[0][1]))
        s = _verified(claims, 10, "*", p) if p is not None else None
        m = _verified(claims, s, "+", q) if s is not None and q is not None else None
        r = _verified(claims, m, "-", c) if m is not None else None
        return tuple(value is not None for value in (p, q, s, m, r))
    if name == "precedence":
        p = _verified(claims, b, "*", c)
        r = _verified(claims, a, "+", p) if p is not None else None
        return p is not None, r is not None
    d = _verified(claims, a, "-", b)
    r = _verified(claims, d, "*", c) if d is not None else None
    return d is not None, r is not None


def scaffold_progress_reward(completions, answers, expressions, difficulties):
    """0.7 exact provided FINAL + 0.3 times the verified gated-step fraction.

    Other forms retain the official reward exactly. Copying the complete original
    composite expression and label supplies none of the required binary proofs.
    """
    if not (len(completions) == len(answers) == len(expressions) == len(difficulties)):
        raise ValueError("Scaffold progress reward batch alignment differs")
    rewards = arithmetic_reward(completions, answers)
    for index, (completion, answer, expression, difficulty) in enumerate(
            zip(completions, answers, expressions, difficulties, strict=True)):
        form = _form(expression)
        if form is None:
            continue
        if difficulty != form[1]:
            raise ValueError("Scaffold progress form/difficulty alignment differs")
        text = completion[0]["content"] if isinstance(completion, list) else completion
        final = parse_answer(text)
        exact = final != INVALID and final == int(answer)
        flags = scaffold_progress_flags(text, expression)
        rewards[index] = .7 * exact + .3 * sum(flags) / len(flags)
    return rewards
