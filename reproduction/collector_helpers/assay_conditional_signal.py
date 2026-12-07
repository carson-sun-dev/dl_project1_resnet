"""Fixed E121 TRAIN-only signal assay; never candidate inference or training.

Compare full sampled answers against native continuation of three/four lines of
an existing verified OWN D03 trace. Only the original TRAIN question/label and
its own working are used. No label hint, arithmetic target, or decoder grammar.
"""
import argparse
import hashlib
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

from grpo_project.arithmetic_progress import scaffold_progress_flags, scaffold_progress_reward
from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, budget, config_hash, load
from grpo_project.data import CSV_HASHES, read_official, training_rows
from grpo_project.prompting import prompt_messages
from grpo_project.reward import INVALID, arithmetic_reward, parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import environment, file_hash, read_json, run_lock

if __package__:
    from . import mine_scaffolded_arithmetic as arithmetic
    from .build_fresh_research_split import shape_of, verify_manifest
    from .collect_v4_confirmation import owned, write_new_json
else:
    import mine_scaffolded_arithmetic as arithmetic
    from build_fresh_research_split import shape_of, verify_manifest
    from collect_v4_confirmation import owned, write_new_json

CONFIG = "configs/E121_FRESH_VERIFIED_SFT.json"
CONFIG_SHA256 = "33266bb514911a114f5d892767c0da2fd778ac5600db1263e550d83cac231b82"
ADAPTER_SHA256 = "7c4af467ad246d3fdbb9d0dd3a13d64edbf2aa630156a7619c1d96cfcedcff96"
TRACE_SHA256 = "ffd54cb0102fbc3c7604303a39dafd5ab17f50ca888ea537adfd3efa8b54e4fb"
REPLAY = "experiments/train_process_replay_v3.json"
REPLAY_SHA256 = "4ab9ee3ff8e6b455d7e6fadc39bfd47f971ecc0fe81b31b9b814b5829f50be0b"
SEED, GROUP, BATCH = 848, 16, 4
CONDITIONS = {"full": 0, "own_pqs_prefix": 3, "own_pqsm_prefix": 4}
_LOADED = {Path(module.__file__).name: file_hash(module.__file__)
           for module in (arithmetic, arithmetic.fresh, arithmetic.column)}


def assay_rows(root, config, trace_source):
    if file_hash(root / CONFIG) != CONFIG_SHA256 or config != load(root / CONFIG):
        raise ValueError("Assay requires the exact frozen E121 SFT configuration")
    if file_hash(trace_source) != TRACE_SHA256 or file_hash(root / REPLAY) != REPLAY_SHA256:
        raise ValueError("Frozen D03 own traces or 480-row TRAIN replay changed")
    holdout = config["train_holdout"]
    if holdout != arithmetic.column.HOLDOUT or file_hash(root / holdout["path"]) != holdout["sha256"]:
        raise ValueError("Assay requires the exact original v3 TRAIN partition")
    original = read_official(root, "train")
    held = verify_manifest(original, read_json(root / holdout["path"]))
    fit = {row["id"]: row for row in training_rows(root, config)}
    replay = read_json(root / REPLAY)["ids"]
    if len(replay) != len(set(replay)) or len(replay) != 480 or not set(replay) <= fit.keys():
        raise ValueError("Assay replay must contain exactly480 original v3 FIT rows")
    manifest = read_json(trace_source.with_suffix(".manifest.json"))
    if manifest.get("status") != "complete" or manifest.get("traces_sha256") != TRACE_SHA256:
        raise ValueError("D03 must be the complete frozen OWN trace corpus")
    traces, seen = {}, set()
    for line in trace_source.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        row = fit.get(record["id"])
        if (row is None or record["id"] in seen or record["id"] in held
                or any(record[key] != row[key] for key in ("expression", "answer"))):
            raise ValueError("D03 membership/labels must be unchanged original v3 FIT")
        seen.add(record["id"])
        if record["selected"] is not None and shape_of(row) == "hard_mixed":
            if (record["selected"] not in record["completions"]
                    or not arithmetic.verify_trace(row, record["selected"])["independently_verified"]):
                raise ValueError("Assay prefixes must be actual fully verified OWN completions")
            traces[row["id"]] = record["selected"]
    if len(seen) != 720 or seen != {key for key, row in fit.items()
                                   if shape_of(row) in ("hard_mixed", "hard_parenthesized", "medium_precedence")}:
        raise ValueError("D03 requires exactly720 original v3 FIT composites")
    rows = sorted((fit[key] for key in replay if key in traces), key=lambda row:
                  hashlib.sha256(f"{SEED}\n{row['expression']}".encode()).hexdigest())[:32]
    if len(rows) != 32:
        raise ValueError("Expected32 eligible original FIT mixed questions")
    return rows, {row["id"]: traces[row["id"]] for row in rows}


def teacher_artifact(root, config, adapter):
    from safetensors import safe_open
    artifact = read_json(adapter / "artifact.json")
    identity = artifact.get("identity", {})
    summary = read_json(adapter.parent / "summary.json")
    if (not artifact.get("complete") or artifact.get("kind") != "sft" or artifact.get("config") != config
            or artifact.get("config_hash") != config_hash(config) or identity.get("config") != config
            or identity.get("data", {}).get("train.csv") != CSV_HASHES["train.csv"]
            or identity.get("config_hash") != config_hash(config) or not identity.get("frozen_base_sha256")
            or "warm_start_sha256" in identity or read_json(adapter.parent / "identity.json") != identity
            or summary.get("status") != "complete" or summary.get("unique_training_questions_seen") != 1440
            or artifact.get("adapter_sha256") != ADAPTER_SHA256
            or file_hash(adapter / "adapter_model.safetensors") != ADAPTER_SHA256):
        raise ValueError("Assay requires the completed frozen original-base E121 adapter")
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
        actual = sum(math.prod(tensors.get_slice(key).get_shape()) for key in tensors.keys())
    if actual != 955392 or actual != budget(config["lora"]):
        raise ValueError("Actual frozen E121 adapter count differs")
    return artifact


def render_prompt(tokenizer, row, trace, config, condition):
    count = CONDITIONS[condition]
    messages = prompt_messages(row["expression"], config)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix = "\n".join(trace.splitlines()[:count]) + "\n" if count else ""
    if count:
        messages = [*messages, {"role": "assistant", "content": prefix}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                                  continue_final_message=True)
        if rendered != full + prefix:
            raise ValueError("Native chat continuation changed the exact own-model prefix")
    else:
        rendered = full
    return messages, rendered, prefix


def score_candidate(row, prefix, suffix, token_ids, eos):
    tokens = list(token_ids)
    if eos in tokens:
        tokens = tokens[:tokens.index(eos) + 1]
    text = prefix + suffix
    answer = parse_answer(text)
    flags = scaffold_progress_flags(text, row["expression"])
    return {"suffix": suffix, "completion": text, "suffix_token_ids": tokens,
            "generated_suffix_tokens": len(tokens), "at_suffix_cap": len(tokens) >= 128,
            "prediction": answer, "final_correct": answer != INVALID and answer == int(row["answer"]),
            "gated_proof_flags_pqsmr": list(flags), "verification": arithmetic.verify_trace(row, text),
            "official_reward": arithmetic_reward([text], [row["answer"]])[0],
            "proof_reward": scaffold_progress_reward([text], [row["answer"]],
                                [row["expression"]], [row["difficulty"]])[0]}


def condition_summary(records):
    counts, lengths = Counter(), []
    for record in records:
        candidates = record["candidates"]
        if len(candidates) != GROUP:
            raise ValueError("Assay requires exactly16 own sampled continuations per question")
        counts["groups"] += 1
        counts["identical_completion_groups"] += len({item["completion"] for item in candidates}) == 1
        for reward in ("official", "proof"):
            counts[reward + "_informative_groups"] += len({item[reward + "_reward"] for item in candidates}) > 1
        counts["all_wrong_groups"] += not any(item["final_correct"] for item in candidates)
        counts["groups_with_correct_FINAL"] += any(item["final_correct"] for item in candidates)
        for item in candidates:
            counts["completions"] += 1
            counts["correct_FINAL"] += item["final_correct"]
            counts["complete_correct_proofs"] += all(item["gated_proof_flags_pqsmr"])
            counts["invalid_FINAL"] += item["prediction"] == INVALID
            counts["at_suffix_cap"] += item["at_suffix_cap"]
            counts["binding_or_format_failures"] += not item["verification"]["bindings_valid"]
            for step, flag in zip("pqsmr", item["gated_proof_flags_pqsmr"], strict=True):
                counts["gated_step_" + step + "_failures"] += not flag
                if item["verification"]["bindings_valid"]:
                    counts["intrinsic_step_" + step + "_failures_with_valid_bindings"] += not item["verification"]["step_" + step + "_correct"]
            lengths.append(item["generated_suffix_tokens"])
    result = dict(counts)
    result.update({reward + "_zero_variance_fraction": 1 - counts[reward + "_informative_groups"] / counts["groups"]
                   for reward in ("official", "proof")})
    result["generated_suffix_tokens"] = {"min": min(lengths), "mean": sum(lengths) / len(lengths), "max": max(lengths)}
    return result


def run(root, config_path, adapter, trace_source, output, preflight_only=False):
    root = Path(root).resolve()
    config_path, adapter, trace_source, output = [owned(root, path) for path in (config_path, adapter, trace_source, output)]
    config = load(config_path)
    rows, traces = assay_rows(root, config, trace_source)
    if config_path != root / CONFIG or output.suffix != ".jsonl":
        raise ValueError("Use the exact E121 config and a new Project2 .jsonl assay output")
    artifact = teacher_artifact(root, config, adapter)
    if preflight_only:
        return {"status": "CPU_membership_preflight", "ids": [row["id"] for row in rows], "questions": len(rows),
                "conditions": CONDITIONS, "generation_seed_each_condition": SEED,
                "completed_teacher_adapter_sha256": artifact["adapter_sha256"], "GPU_action": False}
    with run_lock(output.with_suffix(".run.lock")):
        return _run_locked(root, config, adapter, trace_source, output, rows, traces, artifact)


def _run_locked(root, config, adapter, trace_source, output, rows, traces, artifact):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    manifest, snapshots = output.with_suffix(".manifest.json"), output.with_suffix(".sources")
    if any(path.exists() for path in (output, manifest, snapshots)):
        raise FileExistsError("Assay artifacts already exist; never overwrite")
    names = sorted({"scripts/assay_conditional_signal.py", "scripts/mine_scaffolded_arithmetic.py",
        "scripts/mine_fresh_columns.py", "scripts/mine_column_scratchpad.py", "scripts/build_fresh_research_split.py",
        "scripts/collect_v4_confirmation.py", "scripts/confirmation_inputs.py", CONFIG, REPLAY,
        config["train_holdout"]["path"], "data/official/train.csv", trace_source.relative_to(root).as_posix(),
        trace_source.with_suffix(".manifest.json").relative_to(root).as_posix(),
        *(path.relative_to(root).as_posix() for path in (root / "src/grpo_project").glob("*.py"))})
    sources = {name: file_hash(root / name) for name in names}
    if any(sources["scripts/" + name] != digest for name, digest in _LOADED.items()):
        raise ValueError("Loaded own-trace helper differs from saved source")
    adapter_files = {name: file_hash(adapter / name) for name in ("artifact.json", "adapter_model.safetensors", "adapter_config.json")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8"):
        pass
    for name in names:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    for name in adapter_files:
        target = snapshots / "teacher_adapter" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(adapter / name, target)
    report = {"model": MODEL, "revision": REVISION, "config": config, "config_hash": config_hash(config),
              "adapter_files": adapter_files, "sources": sources, "trace_sha256": TRACE_SHA256,
              "ids": [row["id"] for row in rows], "environment": environment(), "conditions": {},
              "sampling": {"group_size": GROUP, "temperature": .7, "max_new_tokens": 128, "batch_questions": BATCH,
                           "selection_hash_seed": SEED, "generation_seed_each_condition": SEED},
              "scope": "Original v3 FIT only; own D03 assistant prefixes; diagnostic, never candidate inference",
              "provided_label_hint": False, "decoder_grammar": False}
    model, before, after, status = None, None, None, "failed"
    started = time.monotonic()
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config["lora"], training=False)
        report.update(trainable_parameters=inventory["trainable_parameters"], adapter_parameters=inventory["adapter_parameters"])
        before = arithmetic.fresh.teacher_hashes(model)
        if before["base_sha256"] != artifact["identity"]["frozen_base_sha256"]:
            raise ValueError("Loaded original base differs from frozen E121 identity")
        torch.cuda.reset_peak_memory_stats()
        for condition, supplied_steps in CONDITIONS.items():
            set_seed(SEED)
            condition_started, records = time.monotonic(), []
            for start in range(0, len(rows), BATCH):
                batch = rows[start:start + BATCH]
                rendered = [render_prompt(tokenizer, row, traces[row["id"]], config, condition) for row in batch]
                inputs = tokenizer([item[1] for item in rendered], padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
                length = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=True, temperature=.7, top_p=1.0, top_k=None,
                        num_beams=1, num_return_sequences=GROUP, max_new_tokens=128, use_cache=True,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
                tails = generated[:, length:].tolist()
                texts = tokenizer.batch_decode(tails, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if len(tails) != GROUP * len(batch) or len(texts) != len(tails):
                    raise ValueError("Unexpected native assay generation grouping")
                for index, row in enumerate(batch):
                    part = slice(index * GROUP, (index + 1) * GROUP)
                    messages, prompt, prefix = rendered[index]
                    record = {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                              "condition": condition, "seed": SEED, "supplied_steps": supplied_steps,
                              "prompt_messages": messages, "prompt": prompt, "own_prefix": prefix,
                              "source_own_completion": traces[row["id"]],
                              "candidates": [score_candidate(row, prefix, suffix, tokens, tokenizer.eos_token_id)
                                  for suffix, tokens in zip(texts[part], tails[part], strict=True)]}
                    append_jsonl(output, record)
                    records.append(record)
                print(f"{condition}: {min(start + BATCH, len(rows))}/{len(rows)} original TRAIN FIT questions", flush=True)
            torch.cuda.synchronize()
            report["conditions"][condition] = {**condition_summary(records), "supplied_steps": supplied_steps,
                                               "generation_seed": SEED, "seconds": time.monotonic() - condition_started}
        after = arithmetic.fresh.teacher_hashes(model)
        parameter_inventory(model, config["lora"], training=False)
        if (before != after or sources != {name: file_hash(root / name) for name in names}
                or adapter_files != {name: file_hash(adapter / name) for name in adapter_files}):
            raise ValueError("Frozen E121/source/own-trace inputs changed during assay")
        status = "complete"
    except BaseException as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if model is not None:
            torch.cuda.synchronize()
            if after is None:
                try:
                    after = arithmetic.fresh.teacher_hashes(model)
                except Exception as exc:
                    report["tensor_verification_error"] = type(exc).__name__ + ": " + str(exc)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report.update(status=status, seconds=time.monotonic() - started, frozen_teacher_before=before,
                      frozen_teacher_after=after, all_base_and_lora_tensors_unchanged=before is not None and before == after,
                      raw_sha256=file_hash(output))
        write_new_json(manifest, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "adapter", "trace-source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(Path(__file__).resolve().parents[1], args.config, args.adapter,
                         args.trace_source, args.output, args.preflight_only), indent=2))
