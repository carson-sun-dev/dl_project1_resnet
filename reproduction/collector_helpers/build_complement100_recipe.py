"""CPU-only D26 assembly and the locked fresh-base E157 SFT configuration."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from grpo_project.config import config_hash, load, validate
from grpo_project.data import grpo_dataset_rows, training_rows
from grpo_project.sft import sft_examples
from grpo_project.utils import file_hash, json_hash, read_json

if __package__:
    from . import build_verified_scaffold_recipe as original
    from . import mine_complement100_full as full
else:
    import build_verified_scaffold_recipe as original
    import mine_complement100_full as full

PROJECT = Path(__file__).resolve().parents[1]
D03_SHA256 = "ffd54cb0102fbc3c7604303a39dafd5ab17f50ca888ea537adfd3efa8b54e4fb"
DEFAULT_NEW = "artifacts/D25_COMPLEMENT100_FIT_V3.jsonl"
DEFAULT_ORIGINAL = "artifacts/D03_verified_composite_fit_v3.jsonl"
DEFAULT_OUTPUT = "artifacts/D26_COMPLEMENT100_COMPOSITE_FIT_V3.jsonl"


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def merge_sources(expected_new, expected_other, new_records, old_records):
    """Replace old hard, add pure multiplication, preserve the other480 rows."""
    official = {row["id"]: row for row in [*expected_new, *expected_other]}
    old_ids = {row["id"] for row in expected_other}
    old_ids.update(row["id"] for row in expected_new if full.pilot.old.shape_of(row) == "hard_mixed")
    ids = [record["id"] for record in old_records]
    if len(ids) != len(old_ids) or len(set(ids)) != len(ids) or set(ids) != old_ids:
        raise ValueError("D03 must contain exactly the original v3FIT composite membership")
    for record in old_records:
        row = official[record["id"]]
        if record["expression"] != row["expression"] or record["answer"] != row["answer"]:
            raise ValueError("D03 changed an original TRAIN question/label")
    other_ids = {row["id"] for row in expected_other}
    other_records = [record for record in old_records if record["id"] in other_ids]
    original.validate_records(expected_new, new_records, full.pilot.verify_trace, 8, "unhinted")
    original.validate_records(expected_other, other_records, original.other.verify_trace, 8, "unhinted")
    merged, _ = original.merge_records(new_records, other_records)
    return merged


def load_new(root, path, config, expected, adapter):
    artifact = full.pilot.teacher_artifact(root, config, adapter)
    manifest_path, raw_path, snapshots = (
        path.with_suffix(".manifest.json"),
        path.with_suffix(".candidates.jsonl"),
        path.with_suffix(".sources"),
    )
    manifest = read_json(manifest_path)
    identity = artifact["identity"]
    adapter_files = {
        name: file_hash(adapter / name)
        for name in ("artifact.json", "adapter_model.safetensors", "adapter_config.json")
    }
    if (
        manifest.get("status") != "complete"
        or manifest.get("config") != config
        or manifest.get("config_hash") != config_hash(config)
        or manifest.get("scope") != "full"
        or manifest.get("preregistration_sha256") != full.PROTOCOL_SHA256
        or manifest.get("frozen_D24_source_sha256") != full.PILOT_SOURCE_SHA256
        or manifest.get("pilot_raw_samples_reused") is not False
        or manifest.get("condition") != "unhinted"
        or manifest.get("group_size") != 8
        or manifest.get("generation_seed") != 841
        or manifest.get("sample_seed") != 842
        or manifest.get("temperature") != 0.8
        or manifest.get("max_new_tokens") != 128
        or manifest.get("batch_questions") != 4
        or manifest.get("adapter_files") != adapter_files
        or manifest.get("adapter_sha256") != artifact["adapter_sha256"]
        or manifest.get("teacher_identity_sha256") != json_hash(identity)
        or manifest.get("sources", {}).get("scripts/mine_complement100_full.py")
        != file_hash(Path(full.__file__))
        or manifest.get("sources", {}).get("scripts/mine_complement100_pilot.py") != full.PILOT_SOURCE_SHA256
        or manifest.get("ids") != [row["id"] for row in expected]
        or manifest.get("all_base_and_lora_tensors_unchanged") is not True
        or not manifest.get("frozen_teacher_before")
        or manifest.get("frozen_teacher_before") != manifest.get("frozen_teacher_after")
        or manifest["frozen_teacher_before"].get("base_sha256") != identity["frozen_base_sha256"]
    ):
        raise ValueError("D25 is not the complete fixed fresh E155 full acquisition")
    for key, source in [("traces_sha256", path), ("candidates_sha256", raw_path)]:
        if file_hash(source) != manifest[key]:
            raise ValueError("D25 trace/raw byte hash differs")
    for name, sha in manifest["sources"].items():
        if file_hash(original.project_path(snapshots, name)) != sha:
            raise ValueError("D25 saved runtime source/input snapshot differs")
    if (
        file_hash(snapshots / "teacher_artifact.json") != adapter_files["artifact.json"]
        or file_hash(snapshots / "D24_gate.manifest.json") != manifest["pilot_gate_manifest_sha256"]
    ):
        raise ValueError("D25 teacher/passed-pilot snapshot differs")
    selected, raw = records(path), records(raw_path)
    if len(selected) != 480 or len(raw) != 480:
        raise ValueError("D25 requires480 freshly sampled G8 question records")
    tokenizer, grammars, _ = full.pilot.cpu_preflight(root, full.pilot.populations(root, config))
    for row, record, acquisition in zip(expected, selected, raw, strict=True):
        if (
            any(acquisition.get(key) != row[key] for key in ("id", "expression", "answer"))
            or acquisition.get("condition") != "unhinted"
            or acquisition.get("form") != full.pilot.old.operands(row["expression"])[0]
            or acquisition.get("prompt_messages") != full.pilot.prompt_for(row)
            or acquisition.get("prompt")
            != tokenizer.apply_chat_template(
                full.pilot.prompt_for(row), tokenize=False, add_generation_prompt=True
            )
            or len(acquisition.get("candidates", [])) != 8
        ):
            raise ValueError("D25 raw membership,prompt or G8 definition differs")
        checked = []
        for candidate in acquisition["candidates"]:
            tokens = candidate["token_ids"]
            if (
                not isinstance(tokens, list)
                or not tokens
                or any(type(token) is not int or token < 0 for token in tokens)
                or tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                != candidate["completion"]
            ):
                raise ValueError("D25 own token/completion pairing differs")
            actual = full.pilot.candidate(row, candidate["completion"], tokens, grammars[row["id"]])
            if actual != candidate:
                raise ValueError("D25 claimed Boolean verification/token eligibility differs")
            checked.append(actual)
        eligible = [candidate for candidate in checked if candidate["eligible_for_student"]]
        chosen = min(eligible, key=lambda candidate: candidate["new_tokens"]) if eligible else None
        if (
            record["id"] != row["id"]
            or record["completions"] != [candidate["completion"] for candidate in checked]
            or record["selected"] != (chosen["completion"] if chosen else None)
        ):
            raise ValueError("D25 selected trace is not its actual shortest verified own candidate")
    if manifest["accepted_working_questions"] != sum(record["selected"] is not None for record in selected):
        raise ValueError("D25 accepted count differs")
    by_form = dict.fromkeys(full.FORMS, 0)
    for row, record in zip(expected, selected, strict=True):
        by_form[full.pilot.old.operands(row["expression"])[0]] += record["selected"] is not None
    if manifest.get("accepted_questions_by_form") != by_form:
        raise ValueError("D25 per-form accepted counts differ")
    return (
        selected,
        {
            "path": path.relative_to(root).as_posix(),
            "traces_sha256": file_hash(path),
            "manifest_sha256": file_hash(manifest_path),
            "candidates_sha256": file_hash(raw_path),
        },
        tokenizer,
    )


def audit_targets(rows, tokenizer, student, merged):
    """Native unhinted SFT rendering audit before any output is published."""
    traces = {record["id"]: record["selected"] for record in merged if record["selected"] is not None}
    examples = sft_examples(rows, tokenizer, student, traces)
    prompt_lengths = [
        len(tokenizer.encode(example["prompt"], add_special_tokens=False)) for example in examples
    ]
    completion_lengths = [
        len(tokenizer.encode(example["completion"], add_special_tokens=False)) for example in examples
    ]
    total_lengths = [
        len(tokenizer.encode(example["prompt"] + example["completion"], add_special_tokens=True))
        for example in examples
    ]
    if (
        len(examples) != len(rows)
        or max(prompt_lengths) > 256
        or max(completion_lengths) > 128
        or max(total_lengths) > student["sft"]["max_length"]
    ):
        raise ValueError("Native unhinted SFT prompt/target token cap exceeded")
    return {
        "examples": len(examples),
        "maximum_prompt_tokens": max(prompt_lengths),
        "maximum_completion_tokens_including_eos": max(completion_lengths),
        "maximum_prompt_plus_completion_tokens": max(total_lengths),
        "all_targets_fit": True,
    }


def build(
    root=PROJECT,
    new_path=DEFAULT_NEW,
    old_path=DEFAULT_ORIGINAL,
    output=DEFAULT_OUTPUT,
    teacher_adapter="runs/E155_remote/adapter",
):
    root = Path(root).resolve()
    if not root.is_relative_to(PROJECT):
        raise ValueError("Builder root must remain inside Project2")
    prereg = full.protocol(root)
    new_path, old_path, output, teacher_adapter = [
        original.project_path(root, path) for path in (new_path, old_path, output, teacher_adapter)
    ]
    if output.relative_to(root).as_posix() != prereg["data"]["output"]:
        raise ValueError("Use the locked D26 output path")
    config_path = root / prereg["sft_config_output"]
    manifest_path, snapshots = output.with_suffix(".manifest.json"), output.with_suffix(".sources")
    if any(path.exists() for path in (output, manifest_path, snapshots, config_path)):
        raise FileExistsError("D26/E157 outputs must be new; never overwrite")
    if file_hash(old_path) != D03_SHA256:
        raise ValueError("Frozen original D03 source hash differs")
    config = full.pilot.teacher_config(root, load(full.pilot.reference_config(root)))
    _, new_rows = full.collection_rows(root, config)
    other_rows = original.other.collection_rows(root, load(root / full.pilot.earlier.fresh.CONFIG), "full")
    new_records, new_info, tokenizer = load_new(root, new_path, config, new_rows, teacher_adapter)
    merged = merge_sources(new_rows, other_rows, new_records, records(old_path))
    if len(merged) != 960 or len(new_rows) != 480 or len(other_rows) != 480:
        raise ValueError("D26 requires480 new hard/pure plus480 unchanged other-form records")
    payload = "".join(json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in merged).encode(
        "utf-8"
    )
    digest = hashlib.sha256(payload).hexdigest()
    student = copy.deepcopy(prereg["sft_config_template"])
    student["sft"]["trace_sha256"] = digest
    student = validate(student)
    expected = copy.deepcopy(load(root / "configs/E155_ARITHMETIC_TAIL_SFT.json"))
    expected["experiment"] = "E157_COMPLEMENT100_SFT"
    expected["inference"]["prompt"] = "complement100_v1"
    expected["sft"].update(trace_file=output.relative_to(root).as_posix(), trace_sha256=digest)
    if student != expected or "warm_start" in student:
        raise ValueError("E157 changed fresh matched E155 recipe beyond name/data/fixed prompt")
    grpo = load(root / prereg["grpo_config_output"])
    if grpo != prereg["grpo_config"] or grpo["reward"] != "official":
        raise ValueError("Mandatory fixed E156 definition/reward differs")
    replay = grpo["train_selection"]
    if (
        file_hash(root / replay["path"]) != replay["sha256"]
        or len(training_rows(root, student)) != 1440
        or len(grpo_dataset_rows(root, grpo)) != 480
    ):
        raise ValueError("Recipes must preserve1440 original FIT rows and the fixed480 replay")
    target_audit = audit_targets(training_rows(root, student), tokenizer, student, merged)
    source_names = [
        "scripts/build_complement100_recipe.py",
        "scripts/build_verified_scaffold_recipe.py",
        "scripts/mine_complement100_full.py",
        "scripts/mine_complement100_pilot.py",
        "scripts/mine_block100_pilot.py",
        "scripts/mine_unsigned_tail_pilot.py",
        "scripts/mine_four_fact_horner.py",
        "scripts/mine_scaffolded_arithmetic.py",
        "scripts/mine_scaffolded_other_forms.py",
        "scripts/mine_fresh_columns.py",
        "scripts/mine_column_scratchpad.py",
        "scripts/build_fresh_research_split.py",
        full.PROTOCOL,
        full.pilot.PROTOCOL,
        full.pilot.pilot.PROTOCOL,
        full.pilot.old.PROTOCOL,
        full.pilot.reference_config(root).relative_to(root).as_posix(),
        "configs/E155_ARITHMETIC_TAIL_SFT.json",
        prereg["grpo_config_output"],
        student["train_holdout"]["path"],
        replay["path"],
        "src/grpo_project/prompting.py",
        "src/grpo_project/config.py",
        "src/grpo_project/sft.py",
        "src/grpo_project/data.py",
        "src/grpo_project/utils.py",
    ]
    sources = {name: file_hash(root / name) for name in source_names}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(student, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    for name in source_names:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    (snapshots / "D25.manifest.json").write_bytes(new_path.with_suffix(".manifest.json").read_bytes())
    shapes = {row["id"]: original.hard.column.shape_of(row) for row in [*new_rows, *other_rows]}
    report = {
        "status": "complete",
        "rows": len(merged),
        "traces_sha256": digest,
        "sources": sources,
        "preregistration_sha256": full.PROTOCOL_SHA256,
        "new_acquisition": new_info,
        "original_other_source": {
            "path": old_path.relative_to(root).as_posix(),
            "sha256": D03_SHA256,
            "records_copied": 480,
        },
        "selected_by_shape": dict(
            Counter(shapes[record["id"]] for record in merged if record["selected"] is not None)
        ),
        "unresolved_ids": [record["id"] for record in merged if record["selected"] is None],
        "accepted_working_questions": sum(record["selected"] is not None for record in merged),
        "old_hard_traces_reused": False,
        "pilot_raw_samples_reused": False,
        "numerical_trace_content_modified": False,
        "native_target_audit": target_audit,
        "control_note": "Same1440examples and3epochs asE155; changedowntraces/fixedprompt altertoken count/compute.",
        "config": config_path.relative_to(root).as_posix(),
        "config_byte_sha256": file_hash(config_path),
        "evaluation": "Fixed SFT and mandatory official-GRPO TRAIN-v3 endpoints; official gate requires separate fixed v4 confirmation.",
    }
    if (
        file_hash(output) != digest
        or file_hash(old_path) != D03_SHA256
        or file_hash(new_path) != new_info["traces_sha256"]
        or file_hash(new_path.with_suffix(".manifest.json")) != new_info["manifest_sha256"]
        or sources != {name: file_hash(root / name) for name in source_names}
    ):
        raise ValueError("An immutable input/source changed during D26 assembly")
    with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--acquisition", type=Path, default=Path(DEFAULT_NEW))
    parser.add_argument("--original", type=Path, default=Path(DEFAULT_ORIGINAL))
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--teacher-adapter", type=Path, default=Path("runs/E155_remote/adapter"))
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.root, args.acquisition, args.original, args.output, args.teacher_adapter), indent=2
        )
    )
