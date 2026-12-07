"""Prepare one full-TRAIN Complement100 recipe on CPU. Never launches a model.

Use the audited existing corpus, or a separately preserved refinement containing
only unchanged original TRAIN questions and model-generated completions. Output
is a new handoff directory; no existing experiment or source file is edited.
"""
import argparse
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path


NAME = "C100_FULL1800_20261205"
TRAIN_SHA = "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Use a fresh output directory: {path}")
    path.write_bytes(data)


def put_json(path, value):
    put(path, (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, corpus_path, out = args.audit_root.resolve(), args.corpus.resolve(), args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty; preserve prior drafts")

    # These frozen modules are standard-library-only. No tokenizer/model import.
    frozen_src = root / "backup49/runs/E161_remote/source/src"
    sys.path.insert(0, str(frozen_src))
    native = importlib.import_module("grpo_project.config")
    data = importlib.import_module("grpo_project.data")
    parse_answer = importlib.import_module("grpo_project.reward").parse_answer
    train_path = root / "official/train.csv"
    train_bytes = train_path.read_bytes()
    if digest(train_bytes) != TRAIN_SHA:
        raise ValueError("Only the unchanged official 1800-row TRAIN file is accepted")
    rows = list(csv.DictReader(train_bytes.decode("utf-8-sig").splitlines()))
    original = {row["id"]: row for row in rows}
    if len(rows) != 1800 or len(original) != 1800:
        raise ValueError("Expected 1800 unique original TRAIN rows")

    corpus_bytes = corpus_path.read_bytes()
    records = [json.loads(line) for line in corpus_bytes.decode("utf-8-sig").splitlines() if line.strip()]
    seen, selected = set(), 0
    for rec in records:
        row = original.get(rec["id"])
        if row is None or rec["id"] in seen or any(rec[k] != row[k] for k in ("expression", "answer")):
            raise ValueError("Corpus must preserve original TRAIN identities, expressions and labels")
        seen.add(rec["id"])
        target = rec.get("selected")
        if target is not None:
            if target not in rec["completions"] or parse_answer(target) != int(row["answer"]):
                raise ValueError("Selected target must be an existing model completion with the given TRAIN answer")
            selected += 1
    expected = {row["id"] for row in rows if row["difficulty"] != "easy"}
    if seen != expected or len(records) != 1200:
        raise ValueError("Full corpus must list all 1200 non-easy original TRAIN rows, including unresolved None")

    corpus_rel = f"artifacts/{NAME}/targets.jsonl"
    replay_rel = f"experiments/{NAME}_replay.json"
    # Reuse the existing, label-blind full-TRAIN replay population. No new ranking.
    replay_bytes = (root / "backup39/experiments/train_process_replay_full.json").read_bytes()
    replay = json.loads(replay_bytes)
    if len(replay["ids"]) != 600 or len(set(replay["ids"])) != 600 or not set(replay["ids"]) <= original.keys():
        raise ValueError("Expected the existing 600-row original-TRAIN replay population")

    bases = [
        ("SFT", "backup48/runs/E157_remote/config.json"),
        ("CONT", "backup49/runs/E159_remote/config.json"),
        ("GRPO", "backup49/runs/E161_remote/config.json"),
    ]
    configs, sources = {}, {}
    for stage, source_rel in bases:
        path = root / source_rel
        c = read_json(path)
        c["experiment"] = NAME + "_" + stage
        c.pop("train_holdout", None)
        c.pop("train_selection", None)
        if stage in {"SFT", "CONT"}:
            c["sft"]["trace_file"] = corpus_rel
            c["sft"]["trace_sha256"] = digest(corpus_bytes)
        if stage == "SFT":
            c.pop("warm_start", None)
        elif stage == "CONT":
            c["warm_start"] = f"runs/{NAME}_SFT/adapter"
        else:
            c["warm_start"] = f"runs/{NAME}_CONT/adapter"
            c["train_selection"] = {"path": replay_rel, "sha256": digest(replay_bytes)}
        c = native.validate(c)
        if native.budget(c["lora"]) != 955392:
            raise ValueError("Nominal LoRA allocation must remain 955392 parameters")
        configs[stage] = c
        sources[stage] = {"file": source_rel, "sha256": digest(path.read_bytes())}

    put(out / "data/official/train.csv", train_bytes)
    put(out / corpus_rel, corpus_bytes)
    put(out / replay_rel, replay_bytes)
    row_counts = {}
    for stage, c in configs.items():
        put_json(out / "configs" / (c["experiment"] + ".json"), c)
        row_counts[stage] = len(data.training_rows(out, c))
    if row_counts != {"SFT": 1800, "CONT": 1800, "GRPO": 600}:
        raise ValueError("Native row selection differs from the intended full-TRAIN recipe")
    plan = {
        "status": "CPU_PREPARED_NOT_TRAINED",
        "experiment_prefix": NAME,
        "original_train_rows": 1800,
        "existing_verified_trace_rows": selected,
        "unresolved_non_easy_rows": 1200 - selected,
        "easy_rows_use_native_provided_label_targets": 600,
        "corpus_sha256": digest(corpus_bytes),
        "native_config_validation": "passed using E161 frozen config.py",
        "native_training_row_counts": row_counts,
        "nominal_trainable_parameters": 955392,
        "actual_tensor_count": "must be measured when the future model is loaded; no weights are in this audit package",
        "fixed_stages": {
            "SFT": {"epochs": 3, "expected_updates": 675, "seed": 847, "learning_rate": 0.0002},
            "CONT": {"epochs": 3, "prepared_views": 3600, "expected_updates": 1350, "seed": 1062, "learning_rate": 0.00005},
            "GRPO": {"updates": 150, "prompt_groups": 600, "seed": 1063, "learning_rate": 0.00001},
        },
        "source_configs": sources,
        "inference": configs["GRPO"]["inference"],
        "evaluation": "Retire v3/v4 diagnostics for this full-data lineage. Predeclare one official validation evaluation of the fixed final GRPO endpoint. Do not train from validation/test.",
        "unresolved_policy": "Current draft remains valid with native original-expression/provided-label fallbacks. Recommended optional bounded collection fills only listed unresolved original TRAIN rows before final corpus/config hashes are frozen. Preserve this draft; use a new output directory for refinement.",
        "authorization": "Preparation only. No paid session authorization or training launcher is embedded.",
        "runtime_status": "No model, tokenizer, CUDA, training, validation, TEST inference or server access was executed.",
    }
    put_json(out / "PREPARATION.json", plan)
    print(json.dumps({"output": str(out), "prepared": True, "trained": False,
                      "verified_targets": selected, "remaining": 1200 - selected,
                      "native_row_counts": row_counts}, indent=2))


if __name__ == "__main__":
    main()
