"""One TRAIN-only complement100 pilot using the frozen own E155 teacher.

All numeric RHSs and FINAL are sampled. Decimal substrings in forced TRAIN
LHS contexts are copied own strings, not new model-computed claims. Future
inference must generate all copies and numerical results itself.
"""

import argparse
import json
import re
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, config_hash, load
from grpo_project.data import CSV_HASHES
from grpo_project.reward import INVALID, parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, json_hash, read_json, run_lock

if __package__:
    from . import mine_block100_pilot as pilot
else:
    import mine_block100_pilot as pilot

PROTOCOL = "experiments/complement100_pilot.json"
PROTOCOL_SHA256 = "79d91566c5efe9fce923fccf6f84965a53e8780fcbd52751a810378e9bfba802"
D23_SOURCE_SHA256 = "20244d3f154ff09c9e133f9d881a11022cbbe425b29821f6ce00d1ad1834fd1f"
FORMS, old, earlier = pilot.FORMS, pilot.old, pilot.earlier
WIDTHS = {
    "hard_mixed": (2, 2, 2, 2, 3, 3, 2, 2, 3, 2, 2, 4, 4, 4),
    "medium_multiply": pilot.WIDTHS["medium_multiply"],
}
LIMITS = {"hard_mixed": 126, "medium_multiply": 106}
STEPS = {
    "hard_mixed": ("x", "y", "z", "w", "h", "j", "k", "c", "l", "g", "high", "q", "r"),
    "medium_multiply": pilot.STEPS["medium_multiply"],
}
reference_config, teacher_config = pilot.reference_config, pilot.teacher_config
populations, teacher_artifact = pilot.populations, pilot.teacher_artifact
_LOADED = {**pilot._LOADED, Path(pilot.__file__).name: file_hash(pilot.__file__)}


def protocol(root):
    if (
        file_hash(Path(root) / PROTOCOL) != PROTOCOL_SHA256
        or file_hash(Path(root) / "scripts/mine_block100_pilot.py") != D23_SOURCE_SHA256
    ):
        raise ValueError("Frozen D24 preregistration or reused D23 source differs")
    pilot.protocol(root)
    return read_json(Path(root) / PROTOCOL)


def copied_parts(field, values, form, a, b, c):
    if form == "medium_multiply" or field < 7:
        return pilot.copied_parts(field, values, form, a, b, c)
    if field == 7:
        return "100", "-", c, "="
    if field == 8:
        low = (values[5][-1] + values[3].zfill(2)[-1]).lstrip("0") or "0"
        return low, "+", values[7], "="
    if field == 9:
        return values[6], "-", "1", "="
    if field == 10:
        return values[9], "+", (values[8][:-2] or "0"), "="
    if field == 11:
        return "100", "*", values[10], "="
    if field == 12:
        return values[11], "+", (values[8][-2:].lstrip("0") or "0"), "="
    raise ValueError("Unknown complement100 working field")


class Complement100Scaffold(pilot.Block100Scaffold):
    def __init__(self, tokenizer, expression):
        baseline = pilot.Block100Scaffold(tokenizer, expression)
        self.__dict__.update(baseline.__dict__)
        self.widths = WIDTHS[self.form]
        self.borrow_field = None
        longest = ["9" * width for width in self.widths]
        self.maximum_tokens = (
            sum(len(self.literal(field, longest[:field])) for field in range(len(self.widths)))
            + sum(self.widths)
            + 1
        )
        if self.maximum_tokens > LIMITS[self.form] or self.maximum_tokens > 128:
            raise ValueError("D24 complement100 cached-tokenizer bound exceeds its cap")

    def literal(self, field, values):
        if field == len(self.widths) - 1:
            return self.syntax["\nFINAL: "]
        result = () if field == 0 else self.syntax["\n"]
        for part in copied_parts(field, values, self.form, self.a, self.b, self.c):
            result += self.number(part) if part.isdecimal() else self.syntax[part]
        return result

    def identity(self):
        return {
            **super().identity(),
            "model_chosen_binary_borrow_field": None,
            "forced_context_policy": "Lexical own Jprefix/Junit+Wunit and own L[:-2]/L[-2:] only; no extra computed claims.",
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
                "If trailing subtraction is present, subtract the original subtrahend from 100. Add this complement to the low block. "
                "Separately subtract one from the high block. Separate the low-plus-complement result into its last two digits and its entire preceding digit prefix, using zero for an empty prefix or all-zero chunk. "
                "Add that prefix to the reduced high block, multiply by 100, then add the last-two-digit chunk. "
                "If subtraction is absent, multiply the high block by 100; separately multiply the sum last digit by 10, add the fourth product units digit, then add this to the high part. "
                "Choose every result yourself. End with a separate FINAL: integer line. No prose."
            ),
        }
    ]


def verify_trace(row, text):
    form, a, b, c = old.operands(row["expression"])
    if form == "medium_multiply":
        return pilot.verify_trace(row, text)
    if old.shape_of(row) != form:
        raise ValueError("Original TRAIN metadata disagrees with D24 form")
    final = parse_answer(text)
    flags = tuple("step_" + key + "_correct" for key in STEPS[form])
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
    x, y, z, w, h, j, k = map(int, values[:7])
    complement, low_sum, reduced, high, q, r = map(int, values[7:13])
    padded_b, padded_w = b.zfill(2), values[3].zfill(2)
    jprefix, junit = values[5][:-1] or "0", values[5][-1]
    low = int((junit + padded_w[-1]).lstrip("0") or "0")
    leading = int(values[8][:-2] or "0")
    trailing = int(values[8][-2:].lstrip("0") or "0")
    checks = [
        x == int(a[0]) * int(padded_b[0]),
        y == int(a[0]) * int(padded_b[1]),
        z == int(a[1]) * int(padded_b[0]),
        w == int(a[1]) * int(padded_b[1]),
        h == y + z,
        j == h + int(padded_w[0]),
        k == x + int(jprefix),
        complement == 100 - int(c),
        low_sum == low + complement,
        reduced == k - 1,
        high == reduced + leading,
        q == 100 * high,
        r == q + trailing,
    ]
    result.update(zip(flags, checks, strict=True))
    result["all_claimed_steps_valid"] = all(checks)
    result["final_matches_result"] = int(values[-1]) == r and final == r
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
    tokenizer, _, _ = pilot.cpu_preflight(root, groups)
    grammars = {
        row["id"]: Complement100Scaffold(tokenizer, row["expression"])
        for group in groups.values()
        for row in group
    }
    bounds = {form: max(grammars[row["id"]].maximum_tokens for row in groups[form]) for form in FORMS}
    if bounds != LIMITS or any(len(groups[form]) != 240 for form in FORMS):
        raise ValueError("D24 full-population exact token bounds differ")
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


def mine(root, config, adapter, output, preflight_only=False):
    root = Path(root).resolve()
    prereg = protocol(root)
    config = teacher_config(root, config)
    groups = populations(root, config)
    rows = [row for form in FORMS for row in groups[form][:16]]
    if {form: [row["id"] for row in groups[form][:16]] for form in FORMS} != prereg["data"]["ids_by_form"]:
        raise ValueError("D24 fixed original32 FIT membership differs")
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
        raise ValueError("Use the locked fresh D24 output path")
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
        raise FileExistsError("D24 already exists; never repeat/overwrite this pilot")
    source_names = [
        "scripts/mine_complement100_pilot.py",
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
        pilot.PROTOCOL,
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
        "collection_prompt_id": "complement100_unified_collection_v1",
        "collection_prompt_override": True,
        "fixed_collection_prompt_across_forms": True,
        "constraint_scope": "Only original/prior own digit strings copied; EVERY RHS and FINAL sampled; LOW and L digit chunks are lexical copied TRAIN LHS context, not extra modelcomputedclaims.",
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
        grammars = {row["id"]: Complement100Scaffold(tokenizer, row["expression"]) for row in rows}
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
            raise ValueError("Frozen E155/source changed during D24 acquisition")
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
