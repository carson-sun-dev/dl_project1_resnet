"""One TRAIN-only block100 acquisition pilot with the frozen own E155 teacher.

All computed results and the borrow bit are sampled. Lexical digit copies in
forced TRAIN LHS context do not provide a model-computed LOW claim. Future
inference must generate all copies, borrow decisions and results itself.
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, budget, config_hash, load
from grpo_project.data import CSV_HASHES, read_official, training_rows
from grpo_project.reward import INVALID, parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, json_hash, read_json, run_lock

if __package__:
    from . import mine_unsigned_tail_pilot as old
else:
    import mine_unsigned_tail_pilot as old

PROTOCOL = "experiments/block100_pilot.json"
PROTOCOL_SHA256 = "3cc4e381b88117e933063fcc4ecdd43ee68b796e2a5632ca0efc68c5dd3003f2"
CONFIG = "configs/E155_ARITHMETIC_TAIL_SFT.json"
CONFIG_SHA256 = "236b48ee6f2a24774f498a69b80cbe14b984bc28316b584cb83af106baf625e2"
ADAPTER_SHA256 = "7dddaa3a0e0dd05a6700b58e184ed09d98c897564629bcf14d32330e62f77888"
D19_SOURCE_SHA256 = "819c3c5d0b3c511dba2ef54d22a8befd683255310bae75ccab6766e831c53eb6"
FORMS = old.FORMS
WIDTHS = {
    "hard_mixed": (2, 2, 2, 2, 3, 3, 2, 1, 2, 2, 4, 4, 4),
    "medium_multiply": (2, 2, 2, 2, 3, 3, 2, 4, 2, 2, 4, 4),
}
LIMITS = {"hard_mixed": 113, "medium_multiply": 106}
STEPS = {
    "hard_mixed": ("x", "y", "z", "w", "h", "j", "k", "beta", "d", "high", "q", "r"),
    "medium_multiply": ("x", "y", "z", "w", "h", "j", "k", "q", "d", "l", "m"),
}
earlier = old.earlier
_LOADED = {**old._LOADED, Path(old.__file__).name: file_hash(old.__file__)}


def protocol(root):
    if (
        file_hash(Path(root) / PROTOCOL) != PROTOCOL_SHA256
        or file_hash(Path(root) / "scripts/mine_unsigned_tail_pilot.py") != D19_SOURCE_SHA256
    ):
        raise ValueError("Frozen D23 preregistration or reused D19 source differs")
    return read_json(Path(root) / PROTOCOL)


def copied_parts(field, values, form, a, b, c):
    """Only decimal-string selection/joining and literal algorithm constants."""
    if field < 4:
        return old.copied_parts(field, values, form, a, b, c)
    padded_w = values[3].zfill(2)
    if field == 4:
        return values[1], "+", values[2], "="
    if field == 5:
        return values[4], "+", padded_w[0], "="
    if field == 6:
        return values[0], "+", (values[5][:-1] or "0"), "="
    if form == "hard_mixed":
        if field == 7:
            low = (values[5][-1] + padded_w[-1]).lstrip("0") or "0"
            return low, "-", c, "+", "100", "*"
        if field == 8:
            return ("=",)
        if field == 9:
            return values[6], "-", values[7], "="
        if field == 10:
            return "100", "*", values[9], "="
        if field == 11:
            return values[10], "+", values[8], "="
    else:
        if field == 7:
            return "100", "*", values[6], "="
        if field == 8:
            return "10", "*", values[5][-1], "="
        if field == 9:
            return values[8], "+", padded_w[-1], "="
        if field == 10:
            return values[7], "+", values[9], "="
    raise ValueError("Unknown block100 working field")


class Block100Scaffold(old.UnsignedTailScaffold):
    """Free integer results plus one free binary field inside the mixed LHS."""

    def __init__(self, tokenizer, expression):
        baseline = old.UnsignedTailScaffold(tokenizer, expression)
        self.__dict__.update(baseline.__dict__)
        self.syntax = {
            key: value for key, value in self.syntax.items() if key in ("*", "+", "-", "=", "\n", "\nFINAL: ")
        }
        self.widths = WIDTHS[self.form]
        self.borrow_field = 7 if self.form == "hard_mixed" else None
        longest = ["9" * width for width in self.widths]
        if self.borrow_field is not None:
            longest[self.borrow_field] = "1"
        self.maximum_tokens = (
            sum(len(self.literal(field, longest[:field])) for field in range(len(self.widths)))
            + sum(self.widths)
            + 1
        )
        if self.maximum_tokens > LIMITS[self.form] or self.maximum_tokens > 128:
            raise ValueError("D23 block100 cached-tokenizer bound exceeds its cap")

    def literal(self, field, values):
        if field == len(self.widths) - 1:
            return self.syntax["\nFINAL: "]
        # beta and d share one line; '=' immediately follows the sampled bit.
        result = () if field == 0 or (self.form == "hard_mixed" and field == 8) else self.syntax["\n"]
        for part in copied_parts(field, values, self.form, self.a, self.b, self.c):
            result += self.number(part) if part.isdecimal() else self.syntax[part]
        return result

    def allowed(self, generated):
        tokens, position, values = list(generated), 0, []
        last = len(self.widths) - 1
        for field, width in enumerate(self.widths):
            for expected in self.literal(field, values):
                if position == len(tokens):
                    return [expected]
                if tokens[position] != expected:
                    raise ValueError("Prefix violates a copied original/prior-own literal")
                position += 1
            choices = (self.digits["0"], self.digits["1"]) if field == self.borrow_field else self.digit_ids
            digits = []
            while position < len(tokens) and tokens[position] in self.reverse_digits:
                if tokens[position] not in choices:
                    raise ValueError("Borrow is a model-chosen binary digit only")
                if len(digits) >= width or digits and digits[0] == self.zero:
                    raise ValueError("Result width or canonical leading-zero syntax differs")
                digits.append(tokens[position])
                position += 1
            if not digits:
                if position == len(tokens):
                    return list(choices)
                raise ValueError("Every free field requires a model-chosen unsigned digit")
            values.append("".join(self.reverse_digits[token] for token in digits))
            delimiter = self.literal(field + 1, values)[0] if field < last else self.eos
            if position == len(tokens):
                return (
                    [delimiter] if digits[0] == self.zero or len(digits) == width else [*choices, delimiter]
                )
            if field == last:
                if tokens[position] != self.eos or any(
                    token not in (self.eos, self.pad) for token in tokens[position + 1 :]
                ):
                    raise ValueError("Only EOS and finished padding may follow FINAL")
                return [self.eos]
        raise ValueError("Unreachable block100 FSM state")

    def identity(self):
        return {
            **super().identity(),
            "model_chosen_binary_borrow_field": self.borrow_field,
            "forced_context_policy": "Lexical own J prefix and Junit+Wunit join only; no LOW result claim.",
            "future_inference": "All copies, borrow and numerical results must be generated by the LLM.",
        }


def prompt_for(row):
    old.operands(row["expression"])
    return [
        {
            "role": "user",
            "content": (
                "Calculate "
                + row["expression"]
                + ". Use compact unsigned arithmetic equations without spaces around operators, one equation per line. "
                "Read a one-digit multiplier with a leading zero. Compute four single-digit products in order: tens times tens, tens times units, units times tens, units times units. "
                "Add the middle two products. Read the fourth product with two digits and add its tens digit to that sum. "
                "Separate this new sum into its last digit and its entire preceding digit prefix, using zero for an empty prefix. "
                "Add that prefix to the first small product to get the high block. The low block consists of the sum last digit followed by the fourth product units digit; omit leading zeros. "
                "If trailing subtraction is present, write low-subtrahend+100*borrow=remainder, choosing borrow as zero or one so the remainder lies from zero through ninety-nine. "
                "Subtract this borrow from the high block, multiply that result by 100, and add the remainder. "
                "If subtraction is absent, multiply the high block by 100; separately multiply the sum last digit by 10, add the fourth product units digit, then add this to the high part. "
                "Choose every result and the borrow yourself. End with a separate FINAL: integer line. No prose."
            ),
        }
    ]


def verify_trace(row, text):
    """TRAIN-only flags. No expected value, correction or target is returned."""
    form, a, b, c = old.operands(row["expression"])
    if old.shape_of(row) != form:
        raise ValueError("Original TRAIN metadata disagrees with D23 form")
    flags = tuple("step_" + key + "_correct" for key in STEPS[form])
    final = parse_answer(text)
    result = {
        "grammar_valid": False,
        "bindings_valid": False,
        **dict.fromkeys(flags, False),
        "all_claimed_steps_valid": False,
        "final_correct": final != INVALID and final == int(row["answer"]),
        "final_matches_result": False,
        "independently_verified": False,
    }
    # Token fields beta,d occupy one physical line, unlike all other fields.
    remaining, values = text.strip(), []
    for field, width in enumerate(WIDTHS[form]):
        prefix = (
            "\nFINAL: "
            if field == len(WIDTHS[form]) - 1
            else ("" if field == 0 or (form == "hard_mixed" and field == 8) else "\n")
            + "".join(copied_parts(field, values, form, a, b, c))
        )
        number = "[01]" if form == "hard_mixed" and field == 7 else rf"(?:0|[1-9][0-9]{{0,{width - 1}}})"
        match = re.match(re.escape(prefix) + "(" + number + r")(?=\n|=|$)", remaining)
        if match is None:
            return result
        values.append(match[1])
        remaining = remaining[match.end() :]
    if remaining:
        return result
    result["grammar_valid"] = result["bindings_valid"] = True
    x, y, z, w, h, j, k = map(int, values[:7])
    padded_b, padded_w = b.zfill(2), values[3].zfill(2)
    jprefix, junit = values[5][:-1] or "0", values[5][-1]
    checks = [
        x == int(a[0]) * int(padded_b[0]),
        y == int(a[0]) * int(padded_b[1]),
        z == int(a[1]) * int(padded_b[0]),
        w == int(a[1]) * int(padded_b[1]),
        h == y + z,
        j == h + int(padded_w[0]),
        k == x + int(jprefix),
    ]
    if form == "hard_mixed":
        beta, d, high, q, r = map(int, values[7:12])
        low = int((junit + padded_w[-1]).lstrip("0") or "0")
        checks.extend(
            [
                beta == (1 if low < int(c) else 0),
                d == low - int(c) + 100 * beta,
                high == k - beta,
                q == 100 * high,
                r == q + d,
            ]
        )
        endpoint = r
    else:
        q, d, low_part, m = map(int, values[7:11])
        checks.extend(
            [q == 100 * k, d == 10 * int(junit), low_part == d + int(padded_w[-1]), m == q + low_part]
        )
        endpoint = m
    result.update(zip(flags, checks, strict=True))
    result["all_claimed_steps_valid"] = all(checks)
    result["final_matches_result"] = int(values[-1]) == endpoint and final == endpoint
    result["independently_verified"] = (
        all(checks) and result["final_correct"] and result["final_matches_result"]
    )
    return result


def candidate(row, text, tokens, grammar):
    tokens = list(tokens)
    if grammar.eos in tokens:
        tokens = tokens[: tokens.index(grammar.eos) + 1]
    verification, complete = verify_trace(row, text), grammar.complete(tokens)
    return {
        "completion": text,
        "token_ids": tokens,
        "new_tokens": len(tokens),
        "grammar_complete": complete,
        "at_training_cap": len(tokens) >= 128,
        "verification": verification,
        "eligible_for_student": complete
        and verification["independently_verified"]
        and len(tokens) <= grammar.maximum_tokens,
    }


def condition_counts(candidates, form):
    flags = (
        "grammar_valid",
        "bindings_valid",
        *("step_" + key + "_correct" for key in STEPS[form]),
        "all_claimed_steps_valid",
        "final_correct",
        "final_matches_result",
        "independently_verified",
    )
    return {
        "candidates": len(candidates),
        **{key: sum(item["verification"][key] for item in candidates) for key in flags},
        "grammar_complete": sum(item["grammar_complete"] for item in candidates),
        "eligible_at_program_cap": sum(item["eligible_for_student"] for item in candidates),
    }


def cpu_preflight(root, groups):
    tokenizer, _, _ = old.cpu_preflight(root, groups)
    grammars = {
        row["id"]: Block100Scaffold(tokenizer, row["expression"])
        for group in groups.values()
        for row in group
    }
    bounds = {form: max(grammars[row["id"]].maximum_tokens for row in groups[form]) for form in FORMS}
    if bounds != LIMITS or any(len(groups[form]) != 240 for form in FORMS):
        raise ValueError("D23 full-population exact token bounds differ")
    return (
        tokenizer,
        grammars,
        {
            "cached_tokenizer_only": True,
            "completed_before_gpu_model_loading": True,
            "eligible_questions_checked": 480,
            "maximum_tokens_including_eos_by_form": bounds,
        },
    )


def reference_config(root):
    root = Path(root)
    path = root / CONFIG
    if not path.is_file():
        path = root / "artifacts/remote_research" / CONFIG
    if file_hash(path) != CONFIG_SHA256:
        raise ValueError("Exact E155 config or its verified preserved copy is required")
    return path


def teacher_config(root, config):
    if (
        config != load(reference_config(root))
        or config_hash(config) != protocol(root)["teacher"]["config_hash"]
    ):
        raise ValueError("D23 requires the unchanged frozen E155 SFT recipe")
    return config


def populations(root, config):
    root = Path(root)
    teacher_config(root, config)
    holdout = protocol(root)["data"]["train_holdout"]
    if config.get("train_holdout") != holdout or file_hash(root / holdout["path"]) != holdout["sha256"]:
        raise ValueError("D23 requires the exact v3 TRAIN partition")
    original = read_official(root, "train")
    held = old.verify_manifest(original, read_json(root / holdout["path"]))
    fit = training_rows(root, config)
    if len(fit) != 1440 or {row["id"] for row in fit} != {row["id"] for row in original} - held:
        raise ValueError("D23 requires all1440 unchanged original v3 FIT rows before selection")
    result = {}
    for form in FORMS:
        group = [row for row in fit if old.shape_of(row) == form]
        if len(group) != 240 or any(old.operands(row["expression"])[0] != form for row in group):
            raise ValueError("Expected all240 original eligible rows per D23 form")
        result[form] = sorted(
            group, key=lambda row: hashlib.sha256(f"842\n{row['expression']}".encode()).hexdigest()
        )
    return result


def teacher_artifact(root, config, adapter):
    from safetensors import safe_open

    teacher_config(root, config)
    root, adapter = Path(root).resolve(), Path(adapter).resolve()
    if not adapter.is_relative_to(root):
        raise ValueError("Frozen E155 adapter must stay inside Project2")
    artifact = read_json(adapter / "artifact.json")
    identity = artifact.get("identity", {})
    summary = read_json(adapter.parent / "summary.json")
    if (
        not artifact.get("complete")
        or artifact.get("kind") != "sft"
        or artifact.get("step") != 540
        or artifact.get("config") != config
        or artifact.get("config_hash") != config_hash(config)
        or identity.get("config") != config
        or identity.get("config_hash") != config_hash(config)
        or identity.get("data", {}).get("train.csv") != CSV_HASHES["train.csv"]
        or "warm_start_sha256" in identity
        or "warm_start" in config
        or not identity.get("frozen_base_sha256")
        or read_json(adapter.parent / "identity.json") != identity
        or summary.get("status") != "complete"
        or summary.get("kind") != "sft"
        or summary.get("unique_training_questions_seen") != 1440
        or artifact.get("adapter_sha256") != ADAPTER_SHA256
        or file_hash(adapter / "adapter_model.safetensors") != ADAPTER_SHA256
    ):
        raise ValueError("D23 requires the complete byte-frozen fresh E155 teacher")
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
        actual = sum(tensors.get_tensor(name).numel() for name in tensors.keys())
    if actual != 955392 or actual != budget(config["lora"]):
        raise ValueError("Frozen E155 actual LoRA count differs")
    return artifact


def mine(root, config, adapter, output, preflight_only=False):
    root = Path(root).resolve()
    prereg = protocol(root)
    config = teacher_config(root, config)
    groups = populations(root, config)
    rows = [row for form in FORMS for row in groups[form][:16]]
    if {form: [row["id"] for row in groups[form][:16]] for form in FORMS} != prereg["data"]["ids_by_form"]:
        raise ValueError("D23 fixed original32 FIT membership differs")
    _, grammars, preflight = cpu_preflight(root, groups)
    if preflight_only:
        return {
            "status": "cpu_preflight_only",
            "questions_by_form": dict.fromkeys(FORMS, 16),
            "cpu_preflight": preflight,
            "preregistration_sha256": PROTOCOL_SHA256,
            "generation_seed": 841,
            "sample_seed": 842,
        }
    adapter, output = (root / adapter).resolve(), (root / output).resolve()
    if not output.is_relative_to(root) or output.relative_to(root).as_posix() != prereg["output"]:
        raise ValueError("Use the locked fresh D23 output path")
    with run_lock(output.with_suffix(".run.lock")):
        return _mine_locked(root, config, adapter, output, rows, grammars, preflight)


def _mine_locked(root, config, adapter, output, rows, preflight_grammars, preflight):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    artifact = teacher_artifact(root, config, adapter)
    raw_path, manifest_path, snapshots = (
        output.with_suffix(".candidates.jsonl"),
        output.with_suffix(".manifest.json"),
        output.with_suffix(".sources"),
    )
    if any(path.exists() for path in (output, raw_path, manifest_path, snapshots)):
        raise FileExistsError("D23 already exists; never repeat/overwrite this pilot")
    source_names = [
        "scripts/mine_block100_pilot.py",
        "scripts/mine_unsigned_tail_pilot.py",
        "scripts/mine_four_fact_horner.py",
        "scripts/mine_subtract_first.py",
        "scripts/assay_conditional_signal.py",
        "scripts/mine_scaffolded_arithmetic.py",
        "scripts/mine_fresh_columns.py",
        "scripts/mine_column_scratchpad.py",
        "scripts/build_fresh_research_split.py",
        "scripts/collect_v4_confirmation.py",
        "scripts/confirmation_inputs.py",
        reference_config(root).relative_to(root).as_posix(),
        config["train_holdout"]["path"],
        PROTOCOL,
        *("src/grpo_project/" + path.name for path in (root / "src/grpo_project").glob("*.py")),
    ]
    sources = {name: file_hash(root / name) for name in source_names}
    if any(sources["scripts/" + name] != sha for name, sha in _LOADED.items()):
        raise ValueError("Loaded frozen helper source differs")
    adapter_files = {
        name: file_hash(adapter / name)
        for name in ("artifact.json", "adapter_model.safetensors", "adapter_config.json")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, raw_path):
        with path.open("x", encoding="utf-8"):
            pass
    for name in source_names:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    (snapshots / "teacher_artifact.json").write_bytes((adapter / "artifact.json").read_bytes())
    report = {
        "model": MODEL,
        "revision": REVISION,
        "teacher": "frozen fresh E155 SFT",
        "config": config,
        "config_hash": config_hash(config),
        "adapter": adapter.relative_to(root).as_posix(),
        "adapter_sha256": artifact["adapter_sha256"],
        "adapter_files": adapter_files,
        "teacher_identity_sha256": json_hash(artifact["identity"]),
        "sources": sources,
        "data": {"train.csv": CSV_HASHES["train.csv"]},
        "train_holdout": config["train_holdout"],
        "scope": "pilot",
        "ids": [row["id"] for row in rows],
        "forms": FORMS,
        "sample_seed": 842,
        "generation_seed": 841,
        "preregistration_sha256": PROTOCOL_SHA256,
        "cpu_preflight": preflight,
        "condition": "unhinted",
        "group_size": 16,
        "temperature": 0.8,
        "batch_questions": 4,
        "max_new_tokens": 128,
        "teacher_native_inference_prompt": config["inference"]["prompt"],
        "collection_prompt_id": "block100_unified_collection_v1",
        "collection_prompt_override": True,
        "fixed_collection_prompt_across_forms": True,
        "constraint_scope": "Only original/prior own digit strings copied; EVERY RHS,FINAL and binaryborrow sampled; LOW is lexical copied TRAIN LHS context, not a modelcomputedclaim.",
        "verifier_scope": "TRAIN-only Boolean checks; no corrected targets/new questions or heldout data/reward.",
        "minimum_fully_verified_questions_each_form": 12,
        "questions_each_form": 16,
        "subtraction_caution": "Future inference must generate all digitcopies,borrow andresults itself; acquisition alone is not a studentaccuracy result.",
        "inference": "No native package/candidate changes; future inference remains one fixed-prompt greedy<=128completion.",
    }
    model, before, after, status = None, None, None, "failed"
    started = time.monotonic()
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config["lora"], training=False)
        if inventory["adapter_parameters"] != 955392:
            raise ValueError("Loaded frozen E155 LoRA count differs")
        report.update(
            trainable_parameters=inventory["trainable_parameters"],
            adapter_parameters=inventory["adapter_parameters"],
        )
        before = earlier.fresh.teacher_hashes(model)
        if before["base_sha256"] != artifact["identity"]["frozen_base_sha256"]:
            raise ValueError("Loaded original base differs from E155 identity")
        grammars = {row["id"]: Block100Scaffold(tokenizer, row["expression"]) for row in rows}
        if any(grammar.identity() != preflight_grammars[key].identity() for key, grammar in grammars.items()):
            raise ValueError("Loaded tokenizer differs from cached preflight")
        report["scaffolds"] = {key: grammar.identity() for key, grammar in grammars.items()}
        report["gpu"], report["torch"] = torch.cuda.get_device_name(0), str(torch.__version__)
        torch.cuda.reset_peak_memory_stats()
        set_seed(841)
        all_candidates = {form: [] for form in FORMS}
        accepted = dict.fromkeys(FORMS, 0)
        for start in range(0, len(rows), 4):
            batch = rows[start : start + 4]
            messages = [prompt_for(row) for row in batch]
            prompts = [
                tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
                for message in messages
            ]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
                model.device
            )
            length = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=0.8,
                    top_p=1.0,
                    top_k=None,
                    num_beams=1,
                    num_return_sequences=16,
                    max_new_tokens=128,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    prefix_allowed_tokens_fn=earlier.arithmetic.scaffold_callback(
                        [grammars[row["id"]] for row in batch], length, group_size=16
                    ),
                )
            tails = generated[:, length:].tolist()
            texts = tokenizer.batch_decode(
                tails, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if len(tails) != 16 * len(batch) or len(texts) != len(tails):
                raise ValueError("Unexpected native G16 output grouping")
            for index, row in enumerate(batch):
                form = old.operands(row["expression"])[0]
                part = slice(index * 16, (index + 1) * 16)
                candidates = [
                    candidate(row, text, tokens, grammars[row["id"]])
                    for text, tokens in zip(texts[part], tails[part], strict=True)
                ]
                eligible = [item for item in candidates if item["eligible_for_student"]]
                selected = min(eligible, key=lambda item: item["new_tokens"]) if eligible else None
                accepted[form] += selected is not None
                all_candidates[form].extend(candidates)
                append_jsonl(
                    raw_path,
                    {
                        "id": row["id"],
                        "expression": row["expression"],
                        "answer": row["answer"],
                        "form": form,
                        "condition": "unhinted",
                        "prompt_messages": messages[index],
                        "prompt": prompts[index],
                        "candidates": candidates,
                    },
                )
                append_jsonl(
                    output,
                    {
                        "id": row["id"],
                        "expression": row["expression"],
                        "answer": row["answer"],
                        "completions": [item["completion"] for item in candidates],
                        "selected": selected["completion"] if selected else None,
                        "selected_condition": "unhinted" if selected else None,
                        "selected_independently_verified": selected is not None,
                    },
                )
            print(f"unhinted: {min(start + 4, len(rows))}/{len(rows)} original FIT questions", flush=True)
        after = earlier.fresh.teacher_hashes(model)
        if (
            before != after
            or sources != {name: file_hash(root / name) for name in source_names}
            or adapter_files != {name: file_hash(adapter / name) for name in adapter_files}
        ):
            raise ValueError("Frozen E155/source changed during D23 acquisition")
        parameter_inventory(model, config["lora"], training=False)
        report.update(
            accepted_working_questions=sum(accepted.values()),
            accepted_questions_by_form=accepted,
            conditions={
                form: {
                    **condition_counts(all_candidates[form], form),
                    "questions": 16,
                    "questions_with_eligible_trace": accepted[form],
                }
                for form in FORMS
            },
            passes_predeclared_per_form_gates={form: accepted[form] >= 12 for form in FORMS},
            passes_predeclared_full_collection_gate=all(accepted[form] >= 12 for form in FORMS),
        )
        status = "complete"
    except BaseException as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if model is not None:
            torch.cuda.synchronize()
            if after is None:
                try:
                    after = earlier.fresh.teacher_hashes(model)
                except Exception as exc:
                    report["tensor_verification_error"] = type(exc).__name__ + ": " + str(exc)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report.update(
            status=status,
            seconds=time.monotonic() - started,
            frozen_teacher_before=before,
            frozen_teacher_after=after,
            all_base_and_lora_tensors_unchanged=before is not None and before == after,
            traces_sha256=file_hash(output),
            candidates_sha256=file_hash(raw_path),
        )
        with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            mine(
                Path(__file__).resolve().parents[1],
                load(args.config),
                args.adapter,
                args.output,
                args.preflight_only,
            ),
            indent=2,
        )
    )
