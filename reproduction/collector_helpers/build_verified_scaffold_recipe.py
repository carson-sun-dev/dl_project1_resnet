"""CPU-only assembly of unchanged, verified own-E106 TRAIN traces and new recipes."""
import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from grpo_project.config import MODEL, REVISION, budget, config_hash, load, validate
from grpo_project.data import CSV_HASHES, training_rows
from grpo_project.utils import file_hash, json_hash, read_json

if __package__:
    from . import mine_scaffolded_arithmetic as hard
    from . import mine_scaffolded_other_forms as other
else:
    import mine_scaffolded_arithmetic as hard
    import mine_scaffolded_other_forms as other

PROJECT = Path(__file__).resolve().parents[1]
REPLAY = {"path": "experiments/train_process_replay_v3.json",
          "sha256": "4ab9ee3ff8e6b455d7e6fadc39bfd47f971ecc0fe81b31b9b814b5829f50be0b"}
DEFAULT_HARD = "artifacts/D01_verified_hard_fit_v3.jsonl"
DEFAULT_REFINEMENT = "artifacts/D01_refined_hard_fit_v3.jsonl"
DEFAULT_OTHER = "artifacts/D02_other_forms_full_v3.jsonl"
DEFAULT_OUTPUT = "artifacts/D03_verified_composite_fit_v3.jsonl"
EXPERIMENTS = ("E118_VERIFIED_SCAFFOLD_SFT", "E119_VERIFIED_SCAFFOLD_GRPO")


def project_path(root, value):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("All source/output paths must remain inside the selected Project 2 root")
    return path


def validate_records(expected, records, verifier, group_size, condition):
    official = {row["id"]: row for row in expected}
    ids = [record["id"] for record in records]
    if len(ids) != len(official) or len(set(ids)) != len(ids) or set(ids) != set(official):
        raise ValueError("Acquisition membership must exactly match its eligible original TRAIN shape set")
    for record in records:
        row = official[record["id"]]
        if record["expression"] != row["expression"] or record["answer"] != row["answer"]:
            raise ValueError("Acquisition question/label differs from unchanged official TRAIN")
        completions = record.get("completions")
        if not isinstance(completions, list) or len(completions) != group_size or any(not isinstance(c, str) for c in completions):
            raise ValueError("Acquisition must preserve every actual own-model completion")
        selected = record.get("selected")
        if selected is None:
            if record.get("selected_independently_verified") is not False or record.get("selected_condition") is not None:
                raise ValueError("Unresolved acquisition row has contradictory selection metadata")
        elif (selected not in completions or record.get("selected_independently_verified") is not True
              or record.get("selected_condition") != condition or not verifier(row, selected)["independently_verified"]):
            raise ValueError("Selected trace must be an unchanged, fully verified own-model completion")


def load_acquisition(root, path, template, artifact, adapter_files, expected, phase):
    manifest_path, raw_path, snapshots = path.with_suffix(".manifest.json"), path.with_suffix(".candidates.jsonl"), path.with_suffix(".sources")
    manifest = read_json(manifest_path)
    identity = artifact["identity"]
    if (manifest.get("status") != "complete" or manifest.get("config") != template
            or manifest.get("config_hash") != config_hash(template) or manifest.get("model") != MODEL
            or manifest.get("revision") != REVISION or manifest.get("train_holdout") != hard.column.HOLDOUT
            or manifest.get("data", {}).get("train.csv") != CSV_HASHES["train.csv"]
            or manifest.get("adapter_files") != adapter_files
            or manifest.get("teacher_identity_sha256") != json_hash(identity)
            or manifest.get("all_base_and_lora_tensors_unchanged") is not True
            or not manifest.get("frozen_teacher_before")
            or manifest.get("frozen_teacher_before") != manifest.get("frozen_teacher_after")
            or manifest["frozen_teacher_before"].get("base_sha256") != identity["frozen_base_sha256"]):
        raise ValueError("Acquisition is not a complete matching fresh E106/v3 immutable source")
    condition, group_size = ("train_answer_hinted", 32) if phase == "refinement" else ("unhinted", 8)
    if (manifest.get("group_size") != group_size or manifest.get("max_new_tokens") != 128
            or phase != "refinement" and manifest.get("scope") != "full"
            or phase == "hard" and manifest.get("requested_conditions") != [condition]
            or phase != "hard" and manifest.get("condition") != condition):
        raise ValueError("Acquisition sampling definition differs from the requested source")
    if manifest.get("traces_sha256") != file_hash(path) or manifest.get("candidates_sha256") != file_hash(raw_path):
        raise ValueError("Acquisition trace/raw-candidate checksum mismatch")
    sources = manifest.get("sources", {})
    collector = {"hard": "mine_scaffolded_arithmetic.py", "other": "mine_scaffolded_other_forms.py",
                 "refinement": "refine_scaffolded_failures.py"}[phase]
    if "scripts/" + collector not in sources:
        raise ValueError("Acquisition lacks its collector source identity")
    for name, digest in sources.items():
        source = (snapshots / name).resolve()
        if not source.is_relative_to(snapshots.resolve()) or file_hash(source) != digest:
            raise ValueError("Acquisition source snapshot checksum mismatch")
    if file_hash(snapshots / "teacher_artifact.json") != adapter_files["artifact.json"]:
        raise ValueError("Acquisition teacher identity snapshot differs")
    if manifest.get("ids") != [row["id"] for row in expected]:
        raise ValueError("Acquisition ID definition differs from its fixed TRAIN selection")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    validate_records(expected, records, other.verify_trace if phase == "other" else hard.verify_trace, group_size, condition)
    if manifest.get("accepted_working_questions") != sum(record["selected"] is not None for record in records):
        raise ValueError("Acquisition selected count disagrees with its preserved rows")
    sampling = {key: manifest[key] for key in ("scope", "sample_seed", "group_size", "temperature", "max_new_tokens",
                "batch_questions", "generation_seed", "condition", "requested_conditions", "question_definition") if key in manifest}
    provenance = {"path": path.relative_to(root).as_posix(), "traces_sha256": file_hash(path),
                  "manifest_sha256": file_hash(manifest_path), "candidates_sha256": file_hash(raw_path),
                  "sources": sources, "sampling": sampling, "adapter_files": adapter_files,
                  "teacher_identity_sha256": manifest["teacher_identity_sha256"],
                  "frozen_teacher": manifest["frozen_teacher_before"], "ids": manifest["ids"]}
    return records, manifest, provenance


def merge_records(hard_records, other_records, refinement_records=None):
    merged = {record["id"]: copy.deepcopy(record) for record in hard_records}
    if len(merged) != len(hard_records):
        raise ValueError("Duplicate hard source ID")
    replaced = []
    if refinement_records is not None:
        expected = {key for key, record in merged.items() if record["selected"] is None}
        ids = [record["id"] for record in refinement_records]
        if len(ids) != len(set(ids)) or set(ids) != expected:
            raise ValueError("Refinement may cover only, and all of, the unresolved parent IDs")
        for record in refinement_records:
            original = merged[record["id"]]
            if original["expression"] != record["expression"] or original["answer"] != record["answer"]:
                raise ValueError("Refinement changed an original TRAIN question/label")
            original["completions"] += list(record["completions"])
            for key in ("selected", "selected_condition", "selected_independently_verified"):
                original[key] = record[key]
            if record["selected"] is not None:
                replaced.append(record["id"])
    for record in other_records:
        if record["id"] in merged:
            raise ValueError("Acquisition sources overlap outside the permitted refinement")
        merged[record["id"]] = copy.deepcopy(record)
    return [merged[key] for key in sorted(merged)], replaced


def make_recipes(root, template, trace_path, trace_sha):
    replay_path = project_path(root, REPLAY["path"])
    if file_hash(replay_path) != REPLAY["sha256"]:
        raise ValueError("Existing v3 process replay hash differs")
    sft = copy.deepcopy(template)
    sft.update(experiment=EXPERIMENTS[0], kind="sft", seed=845,
               warm_start="runs/E106_remote/adapter")
    sft.pop("train_selection", None)
    sft["inference"].update(prompt="scaffold_v1", max_new_tokens=128, batch_size=16)
    sft["sft"] = {"epochs": 1, "learning_rate": 1e-4, "batch_size": 8, "accumulation_steps": 1,
                  "max_length": 512, "answer_format": "equation", "trace_file": trace_path,
                  "trace_sha256": trace_sha}
    grpo = copy.deepcopy(sft)
    grpo.pop("sft")
    grpo.update(experiment=EXPERIMENTS[1], kind="train", seed=846, reward="official",
                warm_start="runs/E118_remote/adapter", train_selection=REPLAY.copy())
    grpo["training"].update(max_steps=150, num_generations=16, per_device_train_batch_size=8,
        gradient_accumulation_steps=8, learning_rate=1e-5, temperature=0.7, beta=0.0,
        max_prompt_length=256, max_completion_length=128)
    for recipe in (sft, grpo):
        validate(recipe)
    if len(training_rows(root, sft)) != 1440 or len(training_rows(root, grpo)) != 480:
        raise ValueError("Recipes must preserve v3-fit SFT1440 and original-TRAIN replay480")
    return sft, grpo


def build(root=PROJECT, output=DEFAULT_OUTPUT, hard_path=DEFAULT_HARD, other_path=DEFAULT_OTHER,
          refinement_path=DEFAULT_REFINEMENT):
    root = Path(root).resolve()
    if not root.is_relative_to(PROJECT):
        raise ValueError("Builder root must remain within this Project 2 workspace")
    output, hard_path, other_path = (project_path(root, path) for path in (output, hard_path, other_path))
    refinement_path = project_path(root, refinement_path) if refinement_path is not None else None
    config_paths = [project_path(root, "configs/" + name + ".json") for name in EXPERIMENTS]
    manifest_path, source_path, snapshots = output.with_suffix(".manifest.json"), output.with_suffix(".source.py"), output.with_suffix(".sources")
    if output.suffix != ".jsonl" or any(path.exists() for path in (output, manifest_path, source_path, snapshots, *config_paths)):
        raise FileExistsError("Dataset/manifest/source/config outputs must all be new; never overwrite")
    template = hard.fresh.fresh_config(root, load(root / hard.fresh.CONFIG))
    adapter = root / "runs/E106_remote/adapter"
    artifact = hard.fresh.teacher_artifact(root, template, adapter)
    identity = artifact.get("identity", {})
    if (identity.get("config") != template or identity.get("config_hash") != config_hash(template)
            or identity.get("data", {}).get("train.csv") != CSV_HASHES["train.csv"]
            or "warm_start_sha256" in identity or not identity.get("frozen_base_sha256")):
        raise ValueError("Builder requires the original fresh E106/v3 teacher identity")
    adapter_files = {name: file_hash(adapter / name) for name in ("artifact.json", "adapter_model.safetensors", "adapter_config.json")}
    expected_hard = hard.collection_rows(root, template, "full")
    hard_records, hard_manifest, hard_info = load_acquisition(root, hard_path, template, artifact, adapter_files, expected_hard, "hard")
    expected_other = other.collection_rows(root, template, "full")
    other_records, other_manifest, other_info = load_acquisition(root, other_path, template, artifact, adapter_files, expected_other, "other")
    if hard_manifest["frozen_teacher_before"] != other_manifest["frozen_teacher_before"]:
        raise ValueError("Acquisition sources used different actual teacher tensors")
    inputs, manifests, refinement_records = [hard_info, other_info], [(hard_path, hard_manifest), (other_path, other_manifest)], None
    if refinement_path is not None:
        sidecars = [refinement_path, refinement_path.with_suffix(".manifest.json"), refinement_path.with_suffix(".candidates.jsonl")]
        if any(path.exists() for path in sidecars):
            missing_ids = {record["id"] for record in hard_records if record["selected"] is None}
            expected_refinement = [row for row in expected_hard if row["id"] in missing_ids]
            refinement_records, refinement_manifest, refinement_info = load_acquisition(
                root, refinement_path, template, artifact, adapter_files, expected_refinement, "refinement")
            parent = refinement_manifest.get("parent", {})
            if (parent.get("traces_sha256") != hard_info["traces_sha256"]
                    or parent.get("manifest_sha256") != hard_info["manifest_sha256"]
                    or parent.get("source_hashes") != hard_info["sources"]
                    or refinement_manifest["frozen_teacher_before"] != hard_manifest["frozen_teacher_before"]):
                raise ValueError("Refinement is not tied to this exact D01 parent and teacher")
            inputs.append(refinement_info)
            manifests.append((refinement_path, refinement_manifest))
    merged, replaced = merge_records(hard_records, other_records, refinement_records)
    expected_ids = {row["id"] for row in [*expected_hard, *expected_other]}
    if len(merged) != 720 or {record["id"] for record in merged} != expected_ids:
        raise ValueError("Merged corpus must cover exactly 720 original v3-fit composite questions")
    payload = "".join(json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in merged).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    recipes = make_recipes(root, template, output.relative_to(root).as_posix(), digest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    with source_path.open("xb") as stream:
        stream.write(Path(__file__).read_bytes())
    helper_names = ["scripts/build_verified_scaffold_recipe.py", "scripts/mine_scaffolded_arithmetic.py",
                    "scripts/mine_scaffolded_other_forms.py", "scripts/mine_fresh_columns.py",
                    "scripts/mine_column_scratchpad.py", "scripts/build_fresh_research_split.py",
                    "src/grpo_project/config.py", "src/grpo_project/data.py", "src/grpo_project/utils.py"]
    helper_hashes = {name: file_hash(root / name) for name in helper_names}
    for name in [*helper_names, hard.column.HOLDOUT["path"], REPLAY["path"]]:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    for path, _ in manifests:
        (snapshots / path.with_suffix(".manifest.json").name).write_bytes(path.with_suffix(".manifest.json").read_bytes())
    (snapshots / "teacher_artifact.json").write_bytes((adapter / "artifact.json").read_bytes())
    for path, recipe in zip(config_paths, recipes, strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(recipe, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    shapes = {row["id"]: hard.column.shape_of(row) for row in [*expected_hard, *expected_other]}
    report = {"status": "complete", "role": "verified_own_original_train_composite_traces", "rows": len(merged),
              "data": {"train.csv": CSV_HASHES["train.csv"]}, "train_holdout": hard.column.HOLDOUT,
              "teacher_identity_sha256": json_hash(identity), "adapter_files": adapter_files, "inputs": inputs,
              "rows_by_shape": dict(Counter(shapes[record["id"]] for record in merged)),
              "selected_by_shape": dict(Counter(shapes[record["id"]] for record in merged if record["selected"] is not None)),
              "unresolved_ids": [record["id"] for record in merged if record["selected"] is None],
              "refinement_replaced_ids": replaced, "accepted_working_questions": sum(record["selected"] is not None for record in merged),
              "traces_sha256": digest, "builder_sha256": file_hash(source_path), "builder_sources": helper_hashes,
              "numerical_trace_content_modified": False, "unresolved_selection_repaired": False,
              "selection": "Preserve verified own selections; refinement can fill only previously unresolved rows",
              "configs": {path.relative_to(root).as_posix(): file_hash(path) for path in config_paths},
              "sft_fit_rows": 1440, "grpo_fit_replay_rows": 480,
              "expected_trainable_parameters": budget(recipes[0]["lora"]),
              "evaluation_scope": "v3 TRAIN-only development; no official validation/test content accessed"}
    if file_hash(output) != digest:
        raise ValueError("Published trace bytes differ from the validated payload")
    for source in inputs:
        path = root / source["path"]
        if file_hash(path) != source["traces_sha256"] or file_hash(path.with_suffix(".manifest.json")) != source["manifest_sha256"]:
            raise ValueError("An immutable input changed during assembly")
    with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--hard", type=Path, default=Path(DEFAULT_HARD))
    parser.add_argument("--other", type=Path, default=Path(DEFAULT_OTHER))
    parser.add_argument("--refinement", type=Path, default=Path(DEFAULT_REFINEMENT))
    parser.add_argument("--skip-refinement", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.output, args.hard, args.other,
                           None if args.skip_refinement else args.refinement), indent=2))
