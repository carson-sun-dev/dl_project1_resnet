"""TRAIN-only original-base scratchpad pilot; its verifier is never used at inference.

Every numerical trace is sampled from the permitted base. Integer checks only
accept/reject those traces; they never emit worked solutions or corrections.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from grpo_project.config import MODEL, REVISION, config_hash, load
from grpo_project.data import CSV_HASHES, read_official, training_rows
from grpo_project.reward import parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, read_json

if __package__:
    from .build_fresh_research_split import shape_of, verify_manifest
else:
    from build_fresh_research_split import shape_of, verify_manifest

HOLDOUT = {"path": "experiments/train_holdout_v3.json",
           "sha256": "0a5e1114d75e2d886fe9c0c2e792bfdeb1af1d43f4fc5e2441342a5af3607f3f"}
SAMPLE_SEED = 842
CONDITIONS = ("unhinted", "train_answer_hinted")
INSTRUCTION = (
    "Calculate {expression}. This original expression has the form a*b-c. "
    "Let d be the tens digit of a and u its units digit. Compute p=d*b, q=u*b, "
    "m=10*p+q, and r=m-c. Fill in integer values and output exactly these seven "
    "plain-text lines, with no other text:\n"
    "d=<integer>\nu=<integer>\np=<integer>\nq=<integer>\nm=<integer>\nr=<integer>\nFINAL: <integer>"
)


def pilot_rows(root, config):
    if config.get("model") != MODEL or config.get("revision") != REVISION:
        raise ValueError("Pilot requires the original permitted base/revision")
    if config.get("train_holdout") != HOLDOUT or "warm_start" in config or "warm_start_expand" in config:
        raise ValueError("Pilot requires the exact v3 split and no adapter or warm start")
    root = Path(root)
    manifest_path = root / HOLDOUT["path"]
    if file_hash(manifest_path) != HOLDOUT["sha256"]:
        raise ValueError("v3 TRAIN holdout hash differs")
    rows = read_official(root, "train")
    heldout = verify_manifest(rows, read_json(manifest_path))
    fit = training_rows(root, config)
    expected_fit = {row["id"] for row in rows} - heldout
    if {row["id"] for row in fit} != expected_fit or len(fit) != 1440:
        raise ValueError("Pilot requires all 1440 v3 fit rows before its fixed hash sample")
    mixed = [row for row in fit if shape_of(row) == "hard_mixed"]
    return sorted(mixed, key=lambda row: hashlib.sha256(
        f"{SAMPLE_SEED}\n{row['expression']}".encode()).hexdigest())[:16]


def prompt_for(row, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown fixed pilot condition")
    prompt = INSTRUCTION.format(expression=row["expression"])
    if condition == "train_answer_hinted":
        prompt += ("\nProvided original TRAIN answer, for training collection only: " + row["answer"]
                   + ". Derive every intermediate rather than copying the endpoint.")
    return [{"role": "user", "content": prompt}]


def verify_trace(row, text):
    """Check only a model's claimed TRAIN trace, returning flags and no computed answers."""
    match = re.fullmatch(r"([0-9]{2})\s*\*\s*([0-9]{1,2})\s*-\s*([0-9]{1,2})", row["expression"])
    if match is None or row["difficulty"] != "hard":
        raise ValueError("Verifier accepts only original hard-mixed TRAIN rows")
    final_correct = parse_answer(text) == int(row["answer"])
    result = {"grammar_valid": False, "lexical_place_values_valid": False,
              "claimed_operations_valid": False, "final_correct": final_correct,
              "independently_verified": False}
    lines = [line.strip() for line in text.strip().splitlines()]
    if len(lines) != 7:
        return result
    values = {}
    raw = {}
    for key, line in zip("dupqmr", lines[:6], strict=True):
        field = re.fullmatch(key + r"\s*=\s*([+-]?[0-9]{1,6})", line)
        if field is None:
            return result
        raw[key], values[key] = field[1], int(field[1])
    if re.fullmatch(r"FINAL:\s*([+-]?[0-9]{1,6})", lines[6], re.I) is None:
        return result
    result["grammar_valid"] = True
    a, b, c = match.groups()
    lexical = raw["d"] == a[0] and raw["u"] == a[1]
    result["lexical_place_values_valid"] = lexical
    # All operands originate in this unchanged TRAIN question or this model's
    # own claims. No expected intermediate is returned or used as a new target.
    operations = (values["p"] == values["d"] * int(b)
                  and values["q"] == values["u"] * int(b)
                  and values["m"] == 10 * values["p"] + values["q"]
                  and values["r"] == values["m"] - int(c)
                  and parse_answer(text) == values["r"])
    result["claimed_operations_valid"] = operations
    result["independently_verified"] = lexical and operations and final_correct
    return result


def condition_counts(candidates):
    return {"candidates": len(candidates),
            **{key: sum(candidate["verification"][key] for candidate in candidates)
               for key in ("grammar_valid", "lexical_place_values_valid", "claimed_operations_valid",
                           "final_correct", "independently_verified")},
            "eligible_at_128_tokens": sum(candidate["eligible_for_student"] for candidate in candidates)}


def mine(root, config, output):
    import torch
    from transformers import set_seed
    from grpo_project.compliance import frozen_base_hash
    from grpo_project.modeling import load_base

    root, output = Path(root).resolve(), Path(output).resolve()
    if not output.is_relative_to(root) or output.suffix != ".jsonl":
        raise ValueError("Use a new Project 2 .jsonl output")
    raw_path = output.with_suffix(".candidates.jsonl")
    manifest_path = output.with_suffix(".manifest.json")
    source_path = output.with_suffix(".source.py")
    if any(path.exists() for path in (output, raw_path, manifest_path, source_path)):
        raise FileExistsError("Pilot outputs already exist; never overwrite")
    rows = pilot_rows(root, config)
    source_names = ["scripts/mine_column_scratchpad.py", "scripts/build_fresh_research_split.py",
                    "src/grpo_project/config.py", "src/grpo_project/data.py", "src/grpo_project/modeling.py",
                    "src/grpo_project/compliance.py", "src/grpo_project/reward.py",
                    "src/grpo_project/tracking.py", "src/grpo_project/utils.py"]
    sources = {name: file_hash(root / name) for name in source_names}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8"):
        pass
    with raw_path.open("x", encoding="utf-8"):
        pass
    with source_path.open("xb") as stream:
        stream.write(Path(__file__).read_bytes())
    model, before, after, status = None, None, None, "failed"
    started = time.monotonic()
    by_row = {row["id"]: [] for row in rows}
    report = {"status": status, "config": config, "config_hash": config_hash(config),
              "model": MODEL, "revision": REVISION, "adapter": None, "trainable_parameters": 0,
              "data": {"train.csv": CSV_HASHES["train.csv"]}, "train_holdout": HOLDOUT,
              "sample_seed": SAMPLE_SEED, "sampling": "SHA256(seed + newline + unchanged expression)",
              "ids": [row["id"] for row in rows], "sources": sources,
              "group_size": 8, "temperature": 0.8, "max_new_tokens": 256, "batch_questions": 4,
              "student_eligibility_max_new_tokens": 128, "instruction": INSTRUCTION,
              "verifier_scope": "TRAIN-only accept/reject of own claims; no corrected traces or new problems",
              "conditions": {condition: {} for condition in CONDITIONS}}
    try:
        model, tokenizer, _ = load_base(config)
        if getattr(model, "peft_config", None) or any("lora_" in name for name, _ in model.named_parameters()):
            raise ValueError("Pilot must use the original base with no adapters")
        model.requires_grad_(False)
        model.eval()
        before = frozen_base_hash(model)
        torch.cuda.reset_peak_memory_stats()
        for condition_index, condition in enumerate(CONDITIONS):
            set_seed(config["seed"] + condition_index)
            all_candidates, verified_questions, eligible_questions = [], 0, 0
            for start in range(0, len(rows), 4):
                batch = rows[start:start + 4]
                prompts = [tokenizer.apply_chat_template(prompt_for(row, condition), tokenize=False,
                           add_generation_prompt=True) for row in batch]
                inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                                   return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=True, temperature=0.8, top_p=1.0,
                        top_k=None, num_beams=1, num_return_sequences=8, max_new_tokens=256,
                        pad_token_id=tokenizer.pad_token_id, use_cache=True)
                tails = generated[:, inputs["input_ids"].shape[1]:].tolist()
                texts = tokenizer.batch_decode(tails, skip_special_tokens=True)
                if len(tails) != 8 * len(batch):
                    raise ValueError("Unexpected generation group size")
                for index, row in enumerate(batch):
                    candidates = []
                    for text, tokens in zip(texts[index * 8:(index + 1) * 8],
                                            tails[index * 8:(index + 1) * 8], strict=True):
                        if tokenizer.eos_token_id in tokens:
                            tokens = tokens[:tokens.index(tokenizer.eos_token_id) + 1]
                        verification = verify_trace(row, text)
                        candidate = {"completion": text, "token_ids": tokens, "new_tokens": len(tokens),
                                     "at_training_cap": len(tokens) >= 256, "verification": verification,
                                     "eligible_for_student": verification["independently_verified"] and len(tokens) <= 128}
                        candidates.append(candidate)
                    verified_questions += any(c["verification"]["independently_verified"] for c in candidates)
                    eligible_questions += any(c["eligible_for_student"] for c in candidates)
                    all_candidates.extend(candidates)
                    record = {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                              "condition": condition, "prompt": prompts[index], "candidates": candidates}
                    append_jsonl(raw_path, record)
                    by_row[row["id"]].append(record)
                print(f"{condition}: {min(start + 4, len(rows))}/{len(rows)} original TRAIN questions", flush=True)
            report["conditions"][condition] = {**condition_counts(all_candidates), "questions": len(rows),
                "questions_with_verified_trace": verified_questions, "questions_with_eligible_trace": eligible_questions,
                "generation_seed": config["seed"] + condition_index}
        selected_questions = 0
        for row in rows:
            condition_records = by_row[row["id"]]
            candidates = [candidate for record in condition_records for candidate in record["candidates"]]
            eligible = [(condition_index, candidate) for condition_index, record in enumerate(condition_records)
                        for candidate in record["candidates"] if candidate["eligible_for_student"]]
            chosen = min(eligible, key=lambda item: (item[0], item[1]["new_tokens"])) if eligible else None
            selected_questions += chosen is not None
            append_jsonl(output, {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                "completions": [candidate["completion"] for candidate in candidates],
                "selected": chosen[1]["completion"] if chosen else None,
                "selected_condition": CONDITIONS[chosen[0]] if chosen else None,
                "selected_independently_verified": chosen is not None})
        after = frozen_base_hash(model)
        if before != after or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Original base weights changed or became trainable")
        if sources != {name: file_hash(root / name) for name in source_names}:
            raise ValueError("Pilot source changed during execution")
        report["accepted_working_questions"] = selected_questions
        status = "complete"
    except BaseException as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if model is not None:
            torch.cuda.synchronize()
            if after is None:
                try:
                    after = frozen_base_hash(model)
                except ValueError as exc:
                    report["frozen_base_verification_error"] = str(exc)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report.update(status=status, seconds=time.monotonic() - started,
                      frozen_base_sha256_before=before, frozen_base_sha256_after=after,
                      frozen_base_unchanged=before is not None and before == after,
                      traces_sha256=file_hash(output), candidates_sha256=file_hash(raw_path))
        with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(mine(Path(__file__).resolve().parents[1], load(args.config), args.output), indent=2))
