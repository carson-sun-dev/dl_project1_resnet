"""Submission validation checks model-output provenance, never computes answers."""
import csv
import json
import re
import shutil
from pathlib import Path

from .data import read_official
from .reward import INVALID, parse_answer
from .utils import file_hash, read_json, write_json


def validate_submission(root, csv_path, traces_path):
    sample = read_official(root, "sample_submission")
    with Path(csv_path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Submission columns must be id,answer")
        rows = list(reader)
    if [r["id"] for r in rows] != [r["id"] for r in sample]:
        raise ValueError("Submission IDs/count/order differ from official sample")
    traces = [json.loads(line) for line in Path(traces_path).read_text(encoding="utf-8").splitlines()]
    if [t["id"] for t in traces] != [r["id"] for r in sample]:
        raise ValueError("Completion trace IDs differ")
    for row, trace in zip(rows, traces):
        if (None in row or None in row.values() or not re.fullmatch(r"[+-]?[0-9]+", row["answer"])
                or int(row["answer"]) != parse_answer(trace["completion"])
                or trace["prediction"] != int(row["answer"]) or not 0 < trace["new_tokens"] <= 128):
            raise ValueError("Submission answer must come from its one bounded completion")
    return {"valid": True, "rows": len(rows), "invalid_answer_rate":
            sum(int(r["answer"]) == INVALID for r in rows) / len(rows),
            "csv_sha256": file_hash(csv_path), "traces_sha256": file_hash(traces_path)}


def predict_test(root, config, adapter, output):
    from .config import config_hash
    from .data import inference_rows
    from .evaluate import save_predictions
    from .modeling import load_base
    from .predict import generate_rows, load_adapter
    from .train import source_identity
    if config["kind"] != "train" or config["experiment"] == "SMOKE":
        raise ValueError("Only completed non-smoke GRPO adapters can export a submission")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new submission destination")
    rows = inference_rows(root, "test")
    model, tokenizer, _ = load_base(config)
    model = load_adapter(model, config, adapter)
    artifact = read_json(Path(adapter) / "artifact.json")
    if artifact["kind"] != "grpo":
        raise ValueError("Submission requires a GRPO adapter")
    predictions, traces = generate_rows(model, tokenizer, rows, config)
    metadata = save_predictions(output, predictions, traces, {
        "config": config, "config_hash": config_hash(config), "source": source_identity(root),
        "adapter_sha256": artifact["adapter_sha256"], "single_greedy_completion": True})
    shutil.copyfile(output / "predictions.csv", output / "submission.csv")
    report = validate_submission(root, output / "submission.csv", output / "completions.jsonl")
    write_json(output / "verification.json", {**report, "metadata": metadata})
    # Exact runtime package and configuration accompany this export; no label files copied.
    shutil.copytree(Path(root) / "src" / "grpo_project", output / "inference_source" / "grpo_project",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(Path(root) / "requirements.txt", output / "inference_source" / "requirements.txt")
    shutil.copyfile(Path(root) / "requirements-lock.txt", output / "inference_source" / "requirements-lock.txt")
    write_json(output / "inference_source" / "config.json", config)
    return report
