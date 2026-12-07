"""Collect D09 from the completed, preregistered E130/v4 teacher only.

Reuses the unchanged copied-context grammars and Boolean TRAIN verifiers. Every
result digit remains sampled from E130. No training or inference entry point is
modified; a complete verified collection can materialize only the frozen E131.
"""
import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, budget, config_hash, load, validate
from grpo_project.data import CSV_HASHES, training_rows
from grpo_project.tracking import append_jsonl
from grpo_project.utils import environment, file_hash, read_json, run_lock

if __package__:
    from . import confirmation_inputs as confirmation
    from . import mine_fresh_columns as fresh
    from . import mine_scaffolded_arithmetic as arithmetic
    from . import mine_scaffolded_other_forms as other
    from .build_fresh_research_split import shape_of
else:
    import confirmation_inputs as confirmation
    import mine_fresh_columns as fresh
    import mine_scaffolded_arithmetic as arithmetic
    import mine_scaffolded_other_forms as other
    from build_fresh_research_split import shape_of

PROTOCOL = "experiments/V7_v4_replication.json"
PROTOCOL_SHA256 = "73fbd4a85cf0cb61aa587cffb0cc210828fc4f8e3352cb23350d6d168e421a97"
FORMS = ("hard_mixed", "medium_precedence", "hard_parenthesized")
SCRIPT_NAMES = ("collect_v4_confirmation.py", "confirmation_inputs.py", "mine_fresh_columns.py",
                "mine_scaffolded_arithmetic.py", "mine_scaffolded_other_forms.py",
                "mine_column_scratchpad.py", "build_fresh_research_split.py")
_LOADED = {name: file_hash(Path(__file__).with_name(name)) for name in SCRIPT_NAMES}


def owned(root, path):
    path = (Path(root) / path).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Confirmation paths must stay within Project 2")
    return path


def protocol(root):
    path = owned(root, PROTOCOL)
    if file_hash(path) != PROTOCOL_SHA256:
        raise ValueError("Frozen v4 replication preregistration hash differs")
    result = read_json(path)
    if result["teacher_config"] != confirmation.expected_teacher_config(root):
        raise ValueError("Preregistration does not name the exact fresh E130 teacher")
    template = result["student_config_template"]
    if (template["sft"]["trace_sha256"] != "0" * 64
            or template["sft"]["trace_file"] != result["output_trace"]
            or template["train_holdout"] != confirmation.HOLDOUT):
        raise ValueError("Frozen E131 template or confirmation partition differs")
    validate(template)
    for key in ("output_trace", "teacher_config_output", "student_config_output", "grpo_config_output"):
        owned(root, result[key])
    return result


def collection_rows(root, config):
    fit = confirmation.confirmation_fit_rows(root, config)
    result = []
    for form in FORMS:
        seed = 842 if form == "hard_mixed" else 843
        result.extend(sorted((row for row in fit if shape_of(row) == form), key=lambda row:
                             hashlib.sha256(f"{seed}\n{row['expression']}".encode()).hexdigest()))
    if len(result) != 720 or len({row["id"] for row in result}) != 720:
        raise ValueError("D09 requires exactly the 720 original v4 FIT composites")
    return result


def helper(row):
    return arithmetic if shape_of(row) == "hard_mixed" else other


def selected_record(row, stages):
    """Validate raw claims and select an actual candidate, shortest/stable tie."""
    candidates, conditions = [], []
    for record in stages:
        condition = record["condition"]
        if any(record.get(key) != row[key] for key in ("id", "expression", "answer")):
            raise ValueError("Raw candidate question/label differs from original TRAIN")
        if record.get("prompt_messages") != helper(row).prompt_for(row, condition):
            raise ValueError("Raw candidate prompt differs from the frozen TRAIN prompt")
        for candidate in record["candidates"]:
            verification = helper(row).verify_trace(row, candidate["completion"])
            tokens = candidate["token_ids"]
            if (candidate["verification"] != verification or not isinstance(tokens, list)
                    or not tokens or any(type(token) is not int or token < 0 for token in tokens)
                    or candidate["new_tokens"] != len(tokens) or len(tokens) > 128
                    or type(candidate["grammar_complete"]) is not bool
                    or candidate["at_training_cap"] != (len(tokens) >= 128)
                    or candidate["eligible_for_student"] !=
                    (candidate["grammar_complete"] and verification["independently_verified"])):
                raise ValueError("Candidate verifier, token count or eligibility differs")
            candidates.append(candidate)
            conditions.append(condition)
    eligible = [index for index, item in enumerate(candidates) if item["eligible_for_student"]]
    chosen = min(eligible, key=lambda index: candidates[index]["new_tokens"]) if eligible else None
    return {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
            "completions": [item["completion"] for item in candidates],
            "selected": candidates[chosen]["completion"] if chosen is not None else None,
            "selected_condition": conditions[chosen] if chosen is not None else None,
            "selected_independently_verified": chosen is not None}


def merge_records(rows, raw):
    """Require exactly one G8 first pass and one G32 unresolved-hard refinement."""
    first, refinement = raw[:len(rows)], raw[len(rows):]
    if len(first) != len(rows):
        raise ValueError("First pass is incomplete")
    merged, unresolved = [], []
    for row, record in zip(rows, first, strict=True):
        if (record.get("stage") != "first_pass" or record.get("condition") != "unhinted"
                or len(record.get("candidates", [])) != 8):
            raise ValueError("First pass requires exactly one unhinted G8 record per FIT row")
        selected = selected_record(row, [record])
        merged.append(selected)
        if shape_of(row) == "hard_mixed" and selected["selected"] is None:
            unresolved.append(row)
    if len(refinement) != len(unresolved):
        raise ValueError("Refinement must cover exactly the first-pass unresolved hard rows, once")
    by_id = {record["id"]: index for index, record in enumerate(merged)}
    for row, record in zip(unresolved, refinement, strict=True):
        if (record.get("stage") != "hard_refinement" or record.get("condition") != "train_answer_hinted"
                or len(record.get("candidates", [])) != 32):
            raise ValueError("Refinement requires one hinted G32 record per unresolved hard FIT row")
        index = by_id[row["id"]]
        merged[index] = selected_record(row, [first[index], record])
    return merged


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def source_names(root, config_path):
    return sorted({*("scripts/" + name for name in SCRIPT_NAMES),
                   *(path.relative_to(root).as_posix() for path in (root / "src/grpo_project").glob("*.py")),
                   PROTOCOL, confirmation.HOLDOUT["path"], confirmation.REFERENCE_CONFIG,
                   config_path.relative_to(root).as_posix(), "data/official/train.csv"})


def materialize_student(root):
    """CPU-only audit of complete raw provenance; substitute only the trace hash."""
    root, prereg = Path(root).resolve(), protocol(root)
    output = owned(root, prereg["output_trace"])
    report = read_json(output.with_suffix(".manifest.json"))
    if (report.get("status") != "complete" or report.get("preregistration_sha256") != PROTOCOL_SHA256
            or report.get("config") != prereg["teacher_config"]
            or report.get("trainable_parameters") != 0
            or report.get("adapter_parameters") != budget(prereg["teacher_config"]["lora"])
            or report.get("settings") != prereg["collection_settings"]
            or not report.get("all_base_and_lora_tensors_unchanged")
            or not report.get("frozen_teacher_before")
            or report.get("frozen_teacher_before") != report.get("frozen_teacher_after")):
        raise ValueError("E131 requires a complete collection with unchanged certified teacher")
    adapter = owned(root, report["adapter"])
    if adapter != owned(root, prereg["student_config_template"]["warm_start"]):
        raise ValueError("Collection adapter differs from the preregistered E130 path")
    artifact = confirmation.confirmation_teacher_artifact(root, prereg["teacher_config"], adapter)
    if (report["frozen_teacher_before"]["base_sha256"] != artifact["identity"]["frozen_base_sha256"]
            or report["adapter_sha256"] != artifact["adapter_sha256"]):
        raise ValueError("Collection teacher lineage differs from completed E130")
    snapshots = output.with_suffix(".sources")
    if (set(report["sources"]) != set(source_names(root, owned(root, prereg["teacher_config_output"])))
            or set(report["adapter_files"]) != {"artifact.json", "adapter_model.safetensors", "adapter_config.json"}):
        raise ValueError("Collection provenance inventory is incomplete")
    for name, digest in report["sources"].items():
        if file_hash(owned(root, name)) != digest or file_hash(owned(snapshots, name)) != digest:
            raise ValueError("Frozen collection source/input snapshot differs")
    for name, digest in report["adapter_files"].items():
        if file_hash(adapter / name) != digest or file_hash(snapshots / "teacher_adapter" / name) != digest:
            raise ValueError("Frozen E130 adapter snapshot differs")
    if (file_hash(output) != report["traces_sha256"]
            or file_hash(output.with_suffix(".candidates.jsonl")) != report["candidates_sha256"]):
        raise ValueError("Completed collection trace/raw byte hash differs")
    rows = collection_rows(root, prereg["teacher_config"])
    if report["ids"] != [row["id"] for row in rows]:
        raise ValueError("Collection membership/order differs from original v4 FIT")
    expected = merge_records(rows, read_jsonl(output.with_suffix(".candidates.jsonl")))
    if read_jsonl(output) != expected:
        raise ValueError("Student traces differ from their actual verified own candidates")
    config = copy.deepcopy(prereg["student_config_template"])
    config["sft"]["trace_sha256"] = file_hash(output)
    config = validate(config)
    if training_rows(root, config) != confirmation.confirmation_fit_rows(root, prereg["teacher_config"]):
        raise ValueError("E131 must fit exactly the same 1440 original TRAIN rows")
    destination = owned(root, prereg["student_config_output"])
    if destination.exists():
        if read_json(destination) != config:
            raise FileExistsError("E131 config exists with a different definition")
    else:
        write_new_json(destination, config)
    if protocol(root) != prereg:
        raise ValueError("Preregistration changed during E131 materialization")
    return config


def collect(root, config_path, adapter):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    root, prereg = Path(root).resolve(), protocol(root)
    config_path, adapter = owned(root, config_path), owned(root, adapter)
    config = load(config_path)
    if (config_path != owned(root, prereg["teacher_config_output"]) or config != prereg["teacher_config"]
            or adapter != owned(root, prereg["student_config_template"]["warm_start"])):
        raise ValueError("Collection requires the exact preregistered E130 config and adapter path")
    artifact = confirmation.confirmation_teacher_artifact(root, config, adapter)
    rows = collection_rows(root, config)
    output = owned(root, prereg["output_trace"])
    with run_lock(output.with_suffix(".run.lock")):
        return _collect_locked(root, prereg, config_path, config, adapter, artifact, rows,
                               torch, set_seed, load_base, load_adapter)


def _collect_locked(root, prereg, config_path, config, adapter, artifact, rows,
                    torch, set_seed, load_base, load_adapter):
    output = owned(root, prereg["output_trace"])
    raw_path, manifest = output.with_suffix(".candidates.jsonl"), output.with_suffix(".manifest.json")
    snapshots = output.with_suffix(".sources")
    if any(path.exists() for path in (output, raw_path, manifest, snapshots,
                                     owned(root, prereg["student_config_output"]))):
        raise FileExistsError("D09/E131 already exists; never overwrite collection outputs")
    names = source_names(root, config_path)
    sources = {name: file_hash(root / name) for name in names}
    if any(sources["scripts/" + name] != digest for name, digest in _LOADED.items()):
        raise ValueError("Imported confirmation/grammar helper source changed")
    adapter_files = {name: file_hash(adapter / name) for name in
                     ("artifact.json", "adapter_model.safetensors", "adapter_config.json")}
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, raw_path):
        with path.open("x", encoding="utf-8"):
            pass
    for name in names:
        destination = snapshots / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, destination)
    for name in adapter_files:
        destination = snapshots / "teacher_adapter" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(adapter / name, destination)
    report = {"model": MODEL, "revision": REVISION, "config": config, "config_hash": config_hash(config),
              "preregistration_sha256": PROTOCOL_SHA256, "train_holdout": confirmation.HOLDOUT,
              "data": {"train.csv": CSV_HASHES["train.csv"]}, "ids": [row["id"] for row in rows],
              "adapter": adapter.relative_to(root).as_posix(), "adapter_sha256": artifact["adapter_sha256"],
              "sources": sources, "adapter_files": adapter_files, "settings": prereg["collection_settings"],
              "constraint_scope": "Copied original/prior own operands only; every result/sign is model chosen",
              "verifier_scope": "Boolean TRAIN-only acceptance; no corrected targets or additional questions",
              "submission_inference": "Unchanged native single greedy completion", "environment": environment()}
    model, before, after, status = None, None, None, "failed"
    started, raw = time.monotonic(), []
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config["lora"], training=False)
        report.update(trainable_parameters=inventory["trainable_parameters"], adapter_parameters=inventory["adapter_parameters"])
        before = fresh.teacher_hashes(model)
        if before["base_sha256"] != artifact["identity"]["frozen_base_sha256"]:
            raise ValueError("Loaded original base differs from E130's native training identity")
        grammars = {row["id"]: (arithmetic.ArithmeticScaffold if shape_of(row) == "hard_mixed"
                    else other.OtherFormsScaffold)(tokenizer, row["expression"]) for row in rows}
        report["scaffolds"] = {key: grammar.identity() for key, grammar in grammars.items()}
        report["gpu"], report["torch"] = torch.cuda.get_device_name(0), str(torch.__version__)
        torch.cuda.reset_peak_memory_stats()

        def generate(group_rows, stage, seed, group_size, temperature, batch_size, condition):
            set_seed(seed)
            for start in range(0, len(group_rows), batch_size):
                batch = group_rows[start:start + batch_size]
                messages = [helper(row).prompt_for(row, condition) for row in batch]
                prompts = [tokenizer.apply_chat_template(item, tokenize=False, add_generation_prompt=True) for item in messages]
                inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
                length = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=True, temperature=temperature, top_p=1.0, top_k=None,
                        num_beams=1, num_return_sequences=group_size, max_new_tokens=128, use_cache=True,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                        prefix_allowed_tokens_fn=arithmetic.scaffold_callback(
                            [grammars[row["id"]] for row in batch], length, group_size=group_size))
                tails = generated[:, length:].tolist()
                texts = tokenizer.batch_decode(tails, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if len(tails) != group_size * len(batch) or len(texts) != len(tails):
                    raise ValueError("Unexpected native generation group size")
                for index, row in enumerate(batch):
                    part = slice(index * group_size, (index + 1) * group_size)
                    candidates = [helper(row).candidate(row, text, tokens, grammars[row["id"]])
                                  for text, tokens in zip(texts[part], tails[part], strict=True)]
                    record = {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                              "stage": stage, "condition": condition, "prompt_messages": messages[index],
                              "prompt": prompts[index], "candidates": candidates}
                    selected_record(row, [record])
                    append_jsonl(raw_path, record)
                    raw.append(record)
                print(f"{stage}: {min(start + batch_size, len(group_rows))}/{len(group_rows)} TRAIN FIT rows", flush=True)

        generate(rows[:240], "first_pass", 942, 8, 0.8, 4, "unhinted")
        generate(rows[240:], "first_pass", 943, 8, 0.8, 4, "unhinted")
        unresolved = [row for row, record in zip(rows[:240], raw[:240], strict=True)
                      if selected_record(row, [record])["selected"] is None]
        generate(unresolved, "hard_refinement", 944, 32, 0.9, 2, "train_answer_hinted")
        merged = merge_records(rows, raw)
        for record in merged:
            append_jsonl(output, record)
        after = fresh.teacher_hashes(model)
        parameter_inventory(model, config["lora"], training=False)
        if (before != after or sources != {name: file_hash(root / name) for name in names}
                or adapter_files != {name: file_hash(adapter / name) for name in adapter_files}
                or protocol(root) != prereg):
            raise ValueError("Frozen teacher/source/input/preregistration changed during D09 collection")
        report.update(accepted_working_questions=sum(row["selected"] is not None for row in merged),
                      hard_refinement_questions=len(unresolved), raw_records=len(raw))
        status = "complete"
    except BaseException as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if model is not None:
            torch.cuda.synchronize()
            if after is None:
                try:
                    after = fresh.teacher_hashes(model)
                except Exception as exc:
                    report["tensor_verification_error"] = type(exc).__name__ + ": " + str(exc)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report.update(status=status, seconds=time.monotonic() - started, frozen_teacher_before=before,
                      frozen_teacher_after=after, all_base_and_lora_tensors_unchanged=before is not None and before == after,
                      traces_sha256=file_hash(output), candidates_sha256=file_hash(raw_path))
        write_new_json(manifest, report)
    materialize_student(root)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--materialize-only", action="store_true", help="CPU audit an already complete D09 and write exact E131")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.materialize_only:
        if args.config or args.adapter:
            parser.error("--materialize-only takes no teacher overrides")
        print(json.dumps(materialize_student(root), indent=2))
    else:
        if not args.config or not args.adapter:
            parser.error("Collection requires --config and --adapter")
        print(json.dumps(collect(root, args.config, args.adapter), indent=2))
