"""Read-only guards for the explicitly named fresh E130/v4 confirmation teacher.

This module prepares no student, collection, training job or endpoint. Method
selection and the confirmation protocol must be frozen before launching work.
Old E106/v3 collector entry points and package defaults remain unchanged.
"""
import argparse
import copy
import json
import math
from pathlib import Path

from grpo_project.config import budget, config_hash, load, validate
from grpo_project.data import CSV_HASHES, read_official, training_rows
from grpo_project.utils import file_hash, read_json

if __package__:
    from .build_fresh_research_split import FORMS, shape_of, verify_manifest
else:
    from build_fresh_research_split import FORMS, shape_of, verify_manifest

HOLDOUT = {"path": "experiments/train_holdout_v4_confirmation.json",
           "sha256": "19f07db07a0d9442afad02071cd0209eaafab30abb7672d44592ea46f65237f2"}
REFERENCE_CONFIG = "configs/E106_FRESH_CANONICAL_SFT.json"
REFERENCE_SHA256 = "bd67ac330ffc81cbede742ae37cdab32b329655a78f679bf41bb1a9b980fae80"
REFERENCE_CONFIG_HASH = "770623c41ad31c55db89fe6f5278a5e38353d4f903fabd6ebc41034007931f8d"
TEACHER = "E130_CONFIRMATION_TEACHER"


def expected_teacher_config(root):
    """Define exactly E106's recipe with only name, seed and partition changed."""
    reference_path = Path(root) / REFERENCE_CONFIG
    reference = load(reference_path)
    if file_hash(reference_path) != REFERENCE_SHA256 or config_hash(reference) != REFERENCE_CONFIG_HASH:
        raise ValueError("Frozen E106 reference recipe changed")
    expected = copy.deepcopy(reference)
    expected.update(experiment=TEACHER, seed=945, train_holdout=copy.deepcopy(HOLDOUT))
    return validate(expected)


def confirmation_fit_rows(root, config):
    root = Path(root).resolve()
    if config != expected_teacher_config(root):
        raise ValueError("Confirmation teacher requires the exact fresh E130 recipe, not an arbitrary teacher")
    path = root / HOLDOUT["path"]
    if file_hash(path) != HOLDOUT["sha256"]:
        raise ValueError("Frozen v4 confirmation manifest hash differs")
    rows = read_official(root, "train")
    manifest = read_json(path)
    heldout = verify_manifest(rows, manifest)
    if manifest["seed"] != 945 or len(heldout) != 360:
        raise ValueError("Confirmation requires the fixed seed945/360-row partition")
    fit = training_rows(root, config)
    if len(fit) != 1440 or {r["id"] for r in fit} != {r["id"] for r in rows} - heldout:
        raise ValueError("Confirmation teacher must use exactly the 1440 original v4 FIT rows")
    if {name: sum(shape_of(row) == name for row in fit) for name in FORMS} != dict.fromkeys(FORMS, 240):
        raise ValueError("Confirmation FIT form counts differ")
    return fit


def confirmation_teacher_artifact(root, config, adapter):
    """Certify native fresh lineage and actual adapter bytes/count on CPU.

    Loaded-model placement and before/after frozen tensor hashes remain mandatory
    in the eventual collector, using the existing native inventory/hash helpers.
    """
    from safetensors import safe_open

    root, adapter = Path(root).resolve(), (Path(root) / adapter).resolve()
    confirmation_fit_rows(root, config)
    if not adapter.is_relative_to(root):
        raise ValueError("Confirmation teacher adapter must stay within Project 2")
    artifact = read_json(adapter / "artifact.json")
    identity = artifact.get("identity", {})
    run = adapter.parent
    summary = read_json(run / "summary.json")
    if (not artifact.get("complete") or artifact.get("kind") != "sft"
            or artifact.get("config") != config or artifact.get("config_hash") != config_hash(config)
            or identity.get("config") != config or identity.get("config_hash") != config_hash(config)
            or identity.get("data", {}).get("train.csv") != CSV_HASHES["train.csv"]
            or "warm_start_sha256" in identity or not identity.get("frozen_base_sha256")
            or read_json(run / "identity.json") != identity
            or summary.get("status") != "complete" or summary.get("kind") != "sft"
            or summary.get("config_hash") != config_hash(config)
            or summary.get("unique_training_questions_seen") != 1440):
        raise ValueError("Confirmation requires a complete native, fresh E130 teacher identity")
    weights = adapter / "adapter_model.safetensors"
    if file_hash(weights) != artifact.get("adapter_sha256"):
        raise ValueError("Confirmation teacher adapter byte hash differs")
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        actual = sum(math.prod(tensors.get_slice(key).get_shape()) for key in tensors.keys())
    if actual != budget(config["lora"]) or actual != summary.get("trainable_parameters") or actual > 1_000_000:
        raise ValueError("Confirmation teacher actual adapter parameter count differs")
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-config", type=Path, help="Audit a saved E130 recipe; otherwise audit its exact definition")
    parser.add_argument("--adapter", type=Path, help="Optionally audit an already completed native E130 teacher")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.teacher_config and not (root / args.teacher_config).resolve().is_relative_to(root):
        raise ValueError("Confirmation teacher configuration must stay within Project 2")
    config = load(root / args.teacher_config) if args.teacher_config else expected_teacher_config(root)
    fit = confirmation_fit_rows(root, config)
    result = {"status": "read_only_guard_audit", "teacher": TEACHER, "config_hash": config_hash(config),
              "holdout": HOLDOUT, "fit_count": len(fit), "withheld_count": 360,
              "student_or_collection_prepared": False, "GPU_action": False}
    if args.adapter:
        result["completed_teacher_adapter_sha256"] = confirmation_teacher_artifact(root, config, args.adapter)["adapter_sha256"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
