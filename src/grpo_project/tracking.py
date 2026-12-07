"""Local metrics and rollout coverage. Missing measurements remain null."""
import copy
import json
import os
import time
from pathlib import Path

from .reward import INVALID, arithmetic_reward, parse_answer
from .utils import finite_tree, utc_now, write_json


def append_jsonl(path, value):
    finite_tree(value, "log")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")
        # Closing flushes the small log record. Recovery truth lives in the native
        # trainer checkpoint; forcing a disk sync per metric adds no training value.


def reconcile_jsonl(path, step):
    """Discard rolled-back events and incomplete final lines, preserving a backup."""
    path = Path(path)
    if not path.exists():
        return
    content = path.read_bytes()
    kept = []
    for line in content.splitlines():
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            break
        if row["step"] <= step:
            kept.append(row)
    data = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in kept).encode()
    if data != content:
        backup = path.with_name(path.name + ".rollback-" + str(time.time_ns()))
        backup.write_bytes(content)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)


class Tracker:
    def __init__(self, run_dir, group_size, training_count=1800, prefix_tokenizer=None):
        self.root = Path(run_dir)
        self.group_size = group_size
        self.training_count = training_count
        self.prefix_tokenizer = prefix_tokenizer
        self.state = {"seen_ids": [], "reward_history": [], "completion_count": 0,
                      "invalid_count": 0, "group_count": 0, "zero_variance_groups": 0,
                      "length_sum": 0, "length_min": None, "length_max": None,
                      "truncated_count": 0, "training_wall_seconds": 0.0, "skipped_amp_updates": 0}
        if prefix_tokenizer is not None:
            self.state.update(prefix_token_sum=0, full_text_token_sum=0, prefilled_completions=0)
        self._seen = set()
        self._start = None
        self._prior_seconds = 0.0
        self.step = lambda: 0

    def start(self):
        self._prior_seconds = self.state["training_wall_seconds"]
        self._start = time.monotonic()

    def snapshot(self):
        result = copy.deepcopy(self.state)
        result["seen_ids"] = sorted(self._seen)
        if self._start is not None:
            result["training_wall_seconds"] = self._prior_seconds + time.monotonic() - self._start
        return result

    def stop(self):
        self.state["training_wall_seconds"] = self.snapshot()["training_wall_seconds"]
        self._start = None

    def restore(self, state):
        finite_tree(state)
        if (self.prefix_tokenizer is not None) != ('prefix_token_sum' in state):
            raise ValueError('Tracker prefix logging mode differs on resume')
        self.state = copy.deepcopy(state)
        self._seen = set(state["seen_ids"])
        self._prior_seconds = state["training_wall_seconds"]
        self._start = None

    def reward_function(self, token_cap, variant="official"):
        # Preserve the official reward name and exact returned values.
        def tracked_reward(completions, answer, question_id, difficulty, completion_ids, **kwargs):
            rewards = arithmetic_reward(completions, answer, **kwargs)
            if variant == "label_distance":
                from .training_rewards import label_distance_reward
                rewards = label_distance_reward(completions, answer)
            elif variant == "working_bonus":
                from .training_rewards import working_bonus_reward
                rewards = working_bonus_reward(completions, answer, difficulty)
            elif variant == "units_first":
                from .training_rewards import units_first_reward
                rewards = units_first_reward(completions, answer)
            elif variant == "column_progress":
                from .process_rewards import column_progress_reward
                expressions = kwargs.get("expression")
                if not isinstance(expressions, list) or len(expressions) != len(completions):
                    raise ValueError("Column reward requires an aligned original TRAIN expression list")
                rewards = column_progress_reward(completions, answer, expressions, difficulty)
            elif variant == "scaffold_progress":
                from .arithmetic_progress import scaffold_progress_reward
                expressions = kwargs.get("expression")
                if not isinstance(expressions, list) or len(expressions) != len(completions):
                    raise ValueError("Scaffold reward requires an aligned original TRAIN expression list")
                rewards = scaffold_progress_reward(completions, answer, expressions, difficulty)
            elif variant != "official":
                raise ValueError("Unsupported training reward")
            texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
            n = len(texts)
            if not (n == len(answer) == len(question_id) == len(difficulty) == len(completion_ids)):
                raise ValueError("Reward batch alignment differs")
            if variant in {"units_first", "column_progress", "scaffold_progress"} and not n:
                raise ValueError("Reward batch alignment differs: empty batch")
            if n % self.group_size:
                raise ValueError("Incomplete reward group")
            prefixes = kwargs.get('training_prefix')
            if self.prefix_tokenizer is not None:
                if (not isinstance(prefixes, list) or len(prefixes) != n
                        or any(not isinstance(prefix, str) or not text.startswith(prefix)
                               for text, prefix in zip(texts, prefixes, strict=True))):
                    raise ValueError('Native full completion must start with its aligned training prefix')
            elif prefixes is not None:
                raise ValueError('Prefix metadata requires explicit suffix-aware tracker logging')
            finite_tree(rewards, "reward")
            groups = [rewards[i:i+self.group_size] for i in range(0, n, self.group_size)]
            for i in range(0, n, self.group_size):
                if len(set(question_id[i:i+self.group_size])) != 1:
                    raise ValueError("GRPO reward group contains different questions")
                if prefixes is not None and len(set(prefixes[i:i+self.group_size])) != 1:
                    raise ValueError('GRPO reward group contains different training prefix contexts')
                if variant in {"units_first", "column_progress", "scaffold_progress"} and (len({int(a) for a in answer[i:i+self.group_size]}) != 1
                        or len(set(difficulty[i:i+self.group_size])) != 1):
                    raise ValueError("GRPO reward group label/difficulty alignment differs")
                if variant in {"column_progress", "scaffold_progress"} and len(set(expressions[i:i+self.group_size])) != 1:
                    raise ValueError("GRPO reward group expression alignment differs")
            lengths = [len(ids) for ids in completion_ids]
            invalid = sum(parse_answer(t) == INVALID for t in texts)
            zero = sum(len(set(g)) == 1 for g in groups)
            self._seen.update(question_id)
            self.state["completion_count"] += n
            self.state["invalid_count"] += invalid
            self.state["group_count"] += len(groups)
            self.state["zero_variance_groups"] += zero
            self.state["length_sum"] += sum(lengths)
            self.state["truncated_count"] += sum(length >= token_cap for length in lengths)
            self.state["length_min"] = min(lengths + ([self.state["length_min"]]
                                                       if self.state["length_min"] is not None else []))
            self.state["length_max"] = max(lengths + ([self.state["length_max"]]
                                                       if self.state["length_max"] is not None else []))
            if prefixes is not None:
                prefix_lengths = [len(self.prefix_tokenizer.encode(prefix, add_special_tokens=False)) for prefix in prefixes]
                full_lengths = [len(self.prefix_tokenizer.encode(text, add_special_tokens=False)) for text in texts]
                self.state['prefix_token_sum'] += sum(prefix_lengths)
                self.state['full_text_token_sum'] += sum(full_lengths)
                self.state['prefilled_completions'] += sum(bool(prefix) for prefix in prefixes)
            row = {"step": self.step(), "mean_reward": sum(rewards) / n,
                   "exact_answer_rate": sum(parse_answer(t) == int(a) and parse_answer(t) != INVALID
                                            for t, a in zip(texts, answer)) / n,
                   "zero_variance_group_fraction": zero / len(groups), "invalid_answer_rate": invalid / n,
                   "completion_length_mean": sum(lengths) / n,
                   "completion_length_min": min(lengths), "completion_length_max": max(lengths),
                   "unique_training_questions_seen": len(self._seen), "prompt_groups": len(groups),
                   "completions": n}
            if prefixes is not None:
                row.update(generated_suffix_length_mean=sum(lengths) / n,
                           retokenized_prefix_length_mean=sum(prefix_lengths) / n,
                           retokenized_full_text_length_mean=sum(full_lengths) / n)
            self.state["reward_history"].append(row)
            append_jsonl(self.root / "rewards.jsonl", row)
            rollout = {"step": row["step"], "question_ids": question_id,
                       "rewards": rewards, "lengths": lengths, "completions": texts}
            if prefixes is not None:
                rollout.update(training_prefixes=prefixes, generated_suffixes=[text[len(prefix):] for text, prefix in zip(texts, prefixes, strict=True)],
                               generated_suffix_lengths=lengths, retokenized_prefix_lengths=prefix_lengths,
                               retokenized_full_text_lengths=full_lengths,
                               length_semantics='lengths are native generated suffix tokens; retokenized text lengths exclude EOS')
            append_jsonl(self.root / "rollouts.jsonl", rollout)
            return rewards
        tracked_reward.__name__ = "arithmetic_reward" if variant == "official" else f"{variant}_reward"
        return tracked_reward

    def summary(self):
        s = self.snapshot()
        n, g = s["completion_count"], s["group_count"]
        result = {"training_wall_seconds": s["training_wall_seconds"],
                "reward_history": s["reward_history"], "training_completions": n,
                "sampled_prompt_groups": g, "unique_training_questions_seen": len(self._seen),
                "training_data_coverage": len(self._seen) / self.training_count,
                "zero_variance_group_fraction": s["zero_variance_groups"] / g if g else None,
                "training_invalid_answer_rate": s["invalid_count"] / n if n else None,
                "completion_length": {"mean": s["length_sum"] / n if n else None,
                                      "min": s["length_min"], "max": s["length_max"]},
                "at_completion_cap_fraction": s["truncated_count"] / n if n else None,
                "skipped_amp_updates": s["skipped_amp_updates"]}
        if self.prefix_tokenizer is not None:
            result.update(generated_suffix_length=result['completion_length'],
                          retokenized_prefix_length_mean=s['prefix_token_sum'] / n if n else None,
                          retokenized_full_text_length_mean=s['full_text_token_sum'] / n if n else None,
                          prefilled_completions=s['prefilled_completions'],
                          completion_length_semantics='native generated suffix tokens; retokenized text lengths exclude EOS')
        return result


def event(run_dir, kind, **kwargs):
    append_jsonl(Path(run_dir) / "events.jsonl", {"time_utc": utc_now(), "event": kind, **kwargs})


def register_run(project_root, run_dir, summary):
    # Each run is its own registry row: no global append contention or lost updates.
    from .utils import json_hash
    name = json_hash(str(Path(run_dir).resolve()))[:16]
    write_json(Path(project_root) / "experiments" / "registry" / f"{name}.json",
               {"run_dir": str(Path(run_dir).resolve()), **summary})
