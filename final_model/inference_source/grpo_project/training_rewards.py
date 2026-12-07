"""Optional TRAIN reward shaping using provided final labels, never expressions."""
import re

from .reward import INVALID, arithmetic_reward, parse_answer


def working_bonus_reward(completions, answers, difficulties):
    """Prefer expanded hard-question working ONLY when the provided final matches.

    Equation count is a style proxy, not verification of intermediate arithmetic.
    Wrong/invalid answers and all easy/medium rewards stay exactly official.
    """
    rewards = arithmetic_reward(completions, answers)
    texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    for i, (score, text, difficulty) in enumerate(zip(rewards, texts, difficulties, strict=True)):
        if score == 1.0 and difficulty == "hard":
            rewards[i] = 1.0 if text.count("=") >= 3 and len(text.strip().splitlines()) >= 2 else 0.9
    return rewards


def label_distance_reward(completions, answers):
    rewards = []
    for completion, answer in zip(completions, answers):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        prediction, target = parse_answer(text), int(answer)
        if prediction == INVALID:
            rewards.append(0.0)
        elif prediction == target:
            rewards.append(1.0)
        else:
            # Every wrong answer scores below0.3; exact correctness remains1.
            # Only prediction-vs-provided-label distance is used. No expression
            # is parsed, calculated, transformed or supplied to another model.
            rewards.append(0.1 + 0.2 / (1 + abs(prediction-target)/10))
    return rewards


def units_first_reward(completions, answers):
    """Score the original label and its signed, reversed-digit representation.

    Reversing the supplied answer's characters is label formatting, not an
    arithmetic trace. No question expression or intermediate answer is used.
    """
    if len(completions) != len(answers):
        raise ValueError("Reward batch alignment differs")
    rewards = []
    for completion, answer in zip(completions, answers, strict=True):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        target = str(int(answer))
        expected = (["-"] if target.startswith("-") else []) + list(target.lstrip("-")[::-1])
        # Count malformed/case-varied duplicate markers too; exactly one line
        # must carry the canonical prefix and single-space token separation.
        lines = [line.strip() for line in text.splitlines()
                 if re.match(r"\s*UNITS_FIRST\b", line, re.I)]
        match = re.fullmatch(r"UNITS_FIRST: ((?:- )?[0-9](?: [0-9])*)", lines[0]) if len(lines) == 1 else None
        partial = 0.0
        if match:
            predicted = match.group(1).split(" ")
            partial = sum(a == b for a, b in zip(predicted, expected)) / max(len(predicted), len(expected))
        final = parse_answer(text)
        correct = final != INVALID and final == int(answer)
        rewards.append(0.7 * correct + 0.3 * partial)
    return rewards
