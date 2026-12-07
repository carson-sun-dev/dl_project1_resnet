"""One fixed TRAIN-only unsigned-tail pilot with the frozen own E142 teacher.

The decoder copies original/prior-model decimal strings only. All numerical
RHSs, concat output and FINAL are sampled; arithmetic exists only in the
separate Boolean TRAIN checker. No native package or candidate is changed.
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
    from . import mine_four_fact_horner as earlier
    from .build_fresh_research_split import shape_of, verify_manifest
else:
    import mine_four_fact_horner as earlier
    from build_fresh_research_split import shape_of, verify_manifest

PROTOCOL = "experiments/unsigned_tail_pilot.json"
PROTOCOL_SHA256 = "547cc37c0cff66dd722a4246c085852526c1e9ccddafa04625a748a6cab217c1"
CONFIG = "configs/E142_FOUR_FACT_HORNER_SFT.json"
CONFIG_SHA256 = "10d80c7c1e7e80c528a3c01a7e04ffff485c9a756c339748ca4901c7cacc1082"
ADAPTER_SHA256 = "76b4fda167365f743d482324a77e4f57771eae197cd3910f09d1e8cca60ef732"
FORMS = ("hard_mixed", "medium_multiply")
WIDTHS = {
    "hard_mixed": (2, 2, 2, 2, 3, 3, 3, 3, 4, 2, 4, 4, 4),
    "medium_multiply": (2, 2, 2, 2, 3, 3, 3, 3, 4, 4),
}
LIMITS = {"hard_mixed": 124, "medium_multiply": 91}
STEPS = {"hard_mixed": "xyzwhstumcvr", "medium_multiply": "xyzwhstum"}
_LOADED = {
    Path(module.__file__).name: file_hash(module.__file__)
    for module in (
        earlier,
        earlier.template,
        earlier.certified,
        earlier.arithmetic,
        earlier.fresh,
        earlier.column,
    )
}


def protocol(root):
    path = Path(root) / PROTOCOL
    if file_hash(path) != PROTOCOL_SHA256:
        raise ValueError("Frozen D19 unsigned-tail preregistration differs")
    return read_json(path)


def reference_config(root):
    root = Path(root)
    path = root / CONFIG
    if not path.is_file():
        path = root / "artifacts/remote_research" / CONFIG
    if file_hash(path) != CONFIG_SHA256:
        raise ValueError("Exact E142 config or its verified preserved copy is required")
    return path


def teacher_config(root, config):
    if (
        config != load(reference_config(root))
        or config_hash(config) != protocol(root)["teacher"]["config_hash"]
    ):
        raise ValueError("D19 requires the unchanged frozen E142 SFT recipe")
    return config


def operands(expression):
    if not isinstance(expression, str):
        raise ValueError("Unsigned-tail scaffold requires an original expression string")
    mixed = re.fullmatch(r"([1-9][0-9])\s*\*\s*([1-9][0-9])\s*-\s*(0|[1-9][0-9]?)", expression.strip())
    if mixed:
        return "hard_mixed", *mixed.groups()
    pure = re.fullmatch(r"([1-9][0-9])\s*\*\s*([0-9])", expression.strip())
    if pure:
        return "medium_multiply", *pure.groups(), None
    raise ValueError("D19 accepts only original two-by-two mixed or two-by-one pure multiplication")


def populations(root, config):
    root = Path(root)
    teacher_config(root, config)
    holdout = protocol(root)["data"]["train_holdout"]
    if config.get("train_holdout") != holdout or file_hash(root / holdout["path"]) != holdout["sha256"]:
        raise ValueError("D19 requires the exact v3 TRAIN partition")
    original = read_official(root, "train")
    held = verify_manifest(original, read_json(root / holdout["path"]))
    fit = training_rows(root, config)
    if len(fit) != 1440 or {row["id"] for row in fit} != {row["id"] for row in original} - held:
        raise ValueError("D19 requires all1440 unchanged original v3 FIT rows before selection")
    result = {}
    for form in FORMS:
        group = [row for row in fit if shape_of(row) == form]
        if len(group) != 240 or any(operands(row["expression"])[0] != form for row in group):
            raise ValueError("Expected all240 original eligible rows per D19 form")
        result[form] = sorted(
            group, key=lambda row: hashlib.sha256(f"842\n{row['expression']}".encode()).hexdigest()
        )
    return result


def copied_parts(field, values, form, a, b, c):
    """Only original digits, earlier own strings and static syntax/constants."""
    padded_b = b.zfill(2)
    if field < 4:
        return a[field // 2], "*", padded_b[field % 2], "="
    if field == 4:
        return values[1], "+", values[2], "="
    if field == 5:
        return "10", "*", values[0], "="
    if field == 6:
        return values[5], "+", values[4], "="
    padded_w = values[3].zfill(2)
    if field == 7:
        return values[6], "+", padded_w[0], "="
    if field == 8:
        return "concat(", values[7], ",", padded_w[-1], ")="
    if form == "hard_mixed":
        padded_c = c.zfill(2)
        if field == 9:
            return "10", "*", padded_c[0], "="
        if field == 10:
            return values[8], "-", values[9], "="
        if field == 11:
            return values[10], "-", padded_c[-1], "="
    raise ValueError("Unknown unsigned-tail working field")


class UnsignedTailScaffold:
    """Stateless free-RHS FSM; concat never computes or forces its output."""

    def __init__(self, tokenizer, expression):
        self.form, self.a, self.b, self.c = operands(expression)
        self.widths = WIDTHS[self.form]
        self.digits = {}
        for digit in "0123456789":
            tokens = tokenizer.encode(digit, add_special_tokens=False)
            if (
                len(tokens) != 1
                or tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                != digit
            ):
                raise ValueError("Each result digit must have one exact tokenizer token")
            self.digits[digit] = tokens[0]
        if len(set(self.digits.values())) != 10:
            raise ValueError("Result digit tokens must be unique")
        self.reverse_digits = {token: digit for digit, token in self.digits.items()}
        self.digit_ids, self.zero = tuple(self.digits.values()), self.digits["0"]
        self.syntax = {}
        for text in ("*", "+", "-", "=", "\n", "concat(", ",", ")=", "\nFINAL: "):
            tokens = tuple(tokenizer.encode(text, add_special_tokens=False))
            if (
                not tokens
                or set(tokens) & set(self.digit_ids)
                or tokenizer.decode(
                    list(tokens), skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                != text
            ):
                raise ValueError("Every syntax chunk must roundtrip separately from digits")
            self.syntax[text] = tokens
        self.eos, self.pad = tokenizer.eos_token_id, tokenizer.pad_token_id
        content = {*self.digit_ids, *(token for chunk in self.syntax.values() for token in chunk)}
        if self.eos is None or self.eos in content or self.pad in content:
            raise ValueError("EOS/padding must be distinct from scaffold content")
        longest = ["9" * width for width in self.widths]
        self.maximum_tokens = (
            sum(len(self.literal(field, longest[:field])) for field in range(len(self.widths)))
            + sum(self.widths)
            + 1
        )
        if self.maximum_tokens != LIMITS[self.form] or self.maximum_tokens > 128:
            raise ValueError("D19 exact cached-tokenizer program bound differs")

    def number(self, raw):
        return tuple(self.digits[digit] for digit in raw)

    def literal(self, field, values):
        if field == len(self.widths) - 1:
            return self.syntax["\nFINAL: "]
        result = () if field == 0 else self.syntax["\n"]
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
            digits = []
            while position < len(tokens) and tokens[position] in self.reverse_digits:
                if len(digits) >= width or digits and digits[0] == self.zero:
                    raise ValueError("Result width or canonical leading-zero syntax differs")
                digits.append(tokens[position])
                position += 1
            if not digits:
                if position == len(tokens):
                    return list(self.digit_ids)
                raise ValueError("Every RHS requires a model-chosen unsigned digit")
            values.append("".join(self.reverse_digits[token] for token in digits))
            delimiter = self.literal(field + 1, values)[0] if field < last else self.eos
            if position == len(tokens):
                return (
                    [delimiter]
                    if digits[0] == self.zero or len(digits) == width
                    else [*self.digit_ids, delimiter]
                )
            if field == last:
                if tokens[position] != self.eos or any(
                    token not in (self.eos, self.pad) for token in tokens[position + 1 :]
                ):
                    raise ValueError("Only EOS and finished padding may follow FINAL")
                return [self.eos]
        raise ValueError("Unreachable unsigned-tail FSM state")

    def complete(self, generated):
        tokens = list(generated)
        return self.eos in tokens and self.allowed(tokens) == [self.eos]

    def identity(self):
        return {
            "form": self.form,
            "copied_original_operands": {"a": self.a, "b": self.b, "c": self.c},
            "lexically_padded_multiplier": self.b.zfill(2),
            "result_max_digits": self.widths,
            "digit_token_ids": self.digits,
            "syntax_token_ids": self.syntax,
            "maximum_tokens_including_eos": self.maximum_tokens,
            "eos_token_id": self.eos,
            "pad_token_id": self.pad,
            "computed_result_values_forced": False,
            "label_available_to_grammar": False,
        }


def prompt_for(row):
    operands(row["expression"])
    return [
        {
            "role": "user",
            "content": (
                "Calculate " + row["expression"] + ". Use compact unsigned arithmetic equations, "
                "without spaces around operators, one equation per line. Read a one-digit multiplier with a leading zero. "
                "Compute four single-digit products in order: tens times tens, tens times units, units times tens, units times units. "
                "Add the middle two products. Multiply the first product by 10, then add that middle sum. "
                "Read the fourth small product with two decimal digits. Add its tens digit to the preceding result. "
                "Next write concat(left,right)=integer, joining this new sum with the units digit of the fourth small product; "
                "choose and write the resulting ordinary integer yourself. If the original expression includes trailing subtraction, "
                "read that subtrahend with two decimal digits, multiply its tens digit by 10, subtract this from the product, "
                "then subtract the subtrahend units digit. If subtraction is absent, finish with the product. "
                "Use ordinary canonical integers for every result, and end with a separate FINAL: integer line. No prose."
            ),
        }
    ]


def verify_trace(row, text):
    """TRAIN-only flags; no computed value/correction leaves this function."""
    form, a, b, c = operands(row["expression"])
    if shape_of(row) != form:
        raise ValueError("Original TRAIN metadata disagrees with the D19 form")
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
    lines, values = text.strip().splitlines(), []
    if len(lines) != len(WIDTHS[form]):
        return result
    for field, width in enumerate(WIDTHS[form]):
        left = (
            "FINAL: "
            if field == len(WIDTHS[form]) - 1
            else "".join(copied_parts(field, values, form, a, b, c))
        )
        match = re.fullmatch(re.escape(left) + rf"(0|[1-9][0-9]{{0,{width - 1}}})", lines[field].strip())
        if match is None:
            return result
        values.append(match[1])
    result["grammar_valid"] = result["bindings_valid"] = True
    x, y, z, w, h, s, t, u, m = map(int, values[:9])
    padded_b, padded_w = b.zfill(2), values[3].zfill(2)
    checks = [
        x == int(a[0]) * int(padded_b[0]),
        y == int(a[0]) * int(padded_b[1]),
        z == int(a[1]) * int(padded_b[0]),
        w == int(a[1]) * int(padded_b[1]),
        h == y + z,
        s == 10 * x,
        t == s + h,
        u == t + int(padded_w[0]),
        values[8] == ((values[7] + padded_w[-1]).lstrip("0") or "0"),
    ]
    endpoint = m
    if form == "hard_mixed":
        tens, reduced, remainder = map(int, values[9:12])
        padded_c = c.zfill(2)
        checks.extend(
            [tens == 10 * int(padded_c[0]), reduced == m - tens, remainder == reduced - int(padded_c[-1])]
        )
        endpoint = remainder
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
        **{key: sum(candidate["verification"][key] for candidate in candidates) for key in flags},
        "grammar_complete": sum(candidate["grammar_complete"] for candidate in candidates),
        "eligible_at_program_cap": sum(candidate["eligible_for_student"] for candidate in candidates),
    }


def cpu_preflight(root, groups):
    from transformers import AutoTokenizer

    snapshot = Path(root) / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" / REVISION
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot) if (snapshot / "tokenizer.json").is_file() else MODEL,
        revision=REVISION,
        local_files_only=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    grammars = {
        row["id"]: UnsignedTailScaffold(tokenizer, row["expression"])
        for group in groups.values()
        for row in group
    }
    bounds = {form: max(grammars[row["id"]].maximum_tokens for row in groups[form]) for form in FORMS}
    if bounds != LIMITS or any(len(groups[form]) != 240 for form in FORMS):
        raise ValueError("D19 full-population exact token bounds differ")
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


def teacher_artifact(root, config, adapter):
    from safetensors import safe_open

    teacher_config(root, config)
    root, adapter = Path(root).resolve(), Path(adapter).resolve()
    if not adapter.is_relative_to(root):
        raise ValueError("Frozen E142 adapter must stay inside Project2")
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
        raise ValueError("D19 requires the complete byte-frozen fresh E142 teacher")
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
        actual = sum(tensors.get_tensor(name).numel() for name in tensors.keys())
    if actual != 955392 or actual != budget(config["lora"]):
        raise ValueError("Frozen E142 actual LoRA count differs")
    return artifact


def mine(root, config, adapter, output, preflight_only=False):
    root = Path(root).resolve()
    prereg = protocol(root)
    config = teacher_config(root, config)
    groups = populations(root, config)
    rows = [row for form in FORMS for row in groups[form][:16]]
    if {form: [row["id"] for row in groups[form][:16]] for form in FORMS} != prereg["data"]["ids_by_form"]:
        raise ValueError("D19 fixed original32 FIT membership differs")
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
        raise ValueError("Use the locked fresh D19 output path")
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
        raise FileExistsError("D19 already exists; never repeat/overwrite this pilot")
    source_names = [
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
        "teacher": "frozen fresh E142 SFT",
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
        "group_size": 8,
        "temperature": 0.8,
        "batch_questions": 4,
        "max_new_tokens": 128,
        "teacher_native_inference_prompt": config["inference"]["prompt"],
        "collection_prompt_id": "unsigned_tail_unified_collection_v1",
        "collection_prompt_override": True,
        "fixed_collection_prompt_across_forms": True,
        "constraint_scope": "Only original/prior own digit strings copied; EVERY arithmetic,concat and FINAL RHS sampled.",
        "verifier_scope": "TRAIN-only Boolean checks; no corrected targets/new questions or heldout data/reward.",
        "minimum_fully_verified_questions_each_form": 12,
        "questions_each_form": 16,
        "subtraction_caution": "Extra round-tens/units subtraction steps do not guarantee removing long borrows.",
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
            raise ValueError("Loaded frozen E142 LoRA count differs")
        report.update(
            trainable_parameters=inventory["trainable_parameters"],
            adapter_parameters=inventory["adapter_parameters"],
        )
        before = earlier.fresh.teacher_hashes(model)
        if before["base_sha256"] != artifact["identity"]["frozen_base_sha256"]:
            raise ValueError("Loaded original base differs from E142 identity")
        grammars = {row["id"]: UnsignedTailScaffold(tokenizer, row["expression"]) for row in rows}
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
                    num_return_sequences=8,
                    max_new_tokens=128,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    prefix_allowed_tokens_fn=earlier.arithmetic.scaffold_callback(
                        [grammars[row["id"]] for row in batch], length, group_size=8
                    ),
                )
            tails = generated[:, length:].tolist()
            texts = tokenizer.batch_decode(
                tails, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if len(tails) != 8 * len(batch) or len(texts) != len(tails):
                raise ValueError("Unexpected native G8 output grouping")
            for index, row in enumerate(batch):
                form = operands(row["expression"])[0]
                part = slice(index * 8, (index + 1) * 8)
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
            raise ValueError("Frozen E142/source changed during D19 acquisition")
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
