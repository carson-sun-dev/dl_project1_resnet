"""Shared greedy evaluation, raw traces, and explicit labeled validation metrics."""
import csv
import json
import os
import time
import uuid
from pathlib import Path

from .config import config_hash, validate
from .data import inference_rows
from .modeling import load_base
from .predict import generate_rows, load_adapter
from .reward import INVALID
from .tracking import event, register_run
from .utils import environment, file_hash, git_identity, json_hash, read_json, run_lock, write_json


def validation_metrics(rows, predictions, traces):
    if ([r["id"] for r in rows] != [r["id"] for r in predictions]
            or [r["id"] for r in rows] != [r["id"] for r in traces]):
        raise ValueError("Validation ID alignment differs")
    metrics = {}
    for level in ("all", "easy", "medium", "hard"):
        pairs = [(r, p) for r, p in zip(rows, predictions) if level == "all" or r["difficulty"] == level]
        correct = sum(int(r["answer"]) == p["answer"] and p["answer"] != INVALID for r, p in pairs)
        metrics[level] = {"correct": correct, "count": len(pairs), "accuracy": correct / len(pairs) if pairs else None}
    n = len(predictions)
    lengths = [t["new_tokens"] for t in traces]
    metrics["invalid_answer_rate"] = sum(p["answer"] == INVALID for p in predictions) / n if n else None
    metrics["completion_length"] = {"mean": sum(lengths) / n if n else None,
                                    "min": min(lengths) if n else None, "max": max(lengths) if n else None}
    return metrics


def save_predictions(output_dir, predictions, traces, metadata):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Prediction export already exists")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = output_dir.parent / (".staging-predictions-" + uuid.uuid4().hex)
    staged.mkdir()
    with (staged / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "answer"])
        writer.writeheader()
        writer.writerows(predictions)
    with (staged / "completions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, allow_nan=False) + "\n")
    metadata = {**metadata, "csv_sha256": file_hash(staged / "predictions.csv"),
                "traces_sha256": file_hash(staged / "completions.jsonl")}
    write_json(staged / "metadata.json", metadata)
    os.replace(staged, output_dir)
    return metadata


def verify_prediction_export(output_dir, config):
    output_dir = Path(output_dir)
    metadata = read_json(output_dir / "metadata.json")
    if (metadata["config_hash"] != config_hash(config)
            or metadata["csv_sha256"] != file_hash(output_dir / "predictions.csv")
            or metadata["traces_sha256"] != file_hash(output_dir / "completions.jsonl")):
        raise ValueError("Prediction export configuration or integrity differs")
    return metadata


def evaluate(root, config, run_dir, adapter=None):
    """E00 evaluates the frozen base. Trained recipes evaluate their own adapter."""
    import torch
    from transformers import set_seed
    config = validate(config)
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    if config["kind"] in {"train", "sft"} and adapter is None:
        raise ValueError("A trained experiment must evaluate an adapter; use E00 for frozen-base evaluation")
    if config["experiment"] == "E00" and adapter is not None:
        raise ValueError("E00 must evaluate the frozen base only")
    rows = inference_rows(root, "validation")
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation requires a CUDA GPU")
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir / ".run.lock"):
        output = run_dir / "validation"
        if output.exists():
            raise FileExistsError("Validation export already exists; choose a new evaluation directory")
        if (run_dir / "summary.json").exists():
            if read_json(run_dir / "summary.json")["config_hash"] != config_hash(config):
                raise ValueError("Evaluation run configuration differs")
        set_seed(config["seed"])
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer, bf16 = load_base(config)
        if adapter:
            model = load_adapter(model, config, adapter, allow_inference_variant=True)
        model.requires_grad_(False)
        predictions, traces = generate_rows(model, tokenizer, rows, config)
        torch.cuda.synchronize()
        metrics = validation_metrics(rows, predictions, traces)
        env = environment()
        generation = model.generation_config.to_dict()
        from .checkpointing import snapshot_sources
        from .train import source_identity
        snapshot_sources(root, run_dir)
        metadata = {"config_hash": config_hash(config), "config": config, "git": git_identity(root),
                    "source": source_identity(root),
                    "software_versions": env["packages"], "seed": config["seed"],
                    "gpu": env["gpu"], "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "evaluation_wall_seconds": time.monotonic() - started, "validation": metrics,
                    "adapter_sha256": file_hash(Path(adapter) / "adapter_model.safetensors") if adapter else None,
                    "chat_template_sha256": json_hash(tokenizer.chat_template),
                    "base_generation_config": generation}
        save_predictions(output, predictions, traces, metadata)
        existing = read_json(run_dir / "summary.json") if (run_dir / "summary.json").exists() else {
            "experiment": config["experiment"], "config_hash": config_hash(config), "git": git_identity(root),
            "seed": config["seed"], "software_versions": env["packages"], "trainable_parameters": 0,
            "training_wall_seconds": 0.0, "reward_history": [], "zero_variance_group_fraction": None,
            "training_invalid_answer_rate": None, "completion_length": None,
            "training_data_coverage": 0.0, "unique_training_questions_seen": 0,
            "checkpoint_resume_history": "events.jsonl", "status": "complete"}
        if existing["config_hash"] != config_hash(config):
            raise ValueError("Evaluation run configuration differs")
        summary = {**existing, "validation": metrics, "gpu": env["gpu"],
                   "evaluation_wall_seconds": metadata["evaluation_wall_seconds"],
                   "evaluation_peak_allocated_gib": metadata["peak_allocated_gib"],
                   "invalid_answer_rate": metrics["invalid_answer_rate"],
                   "validation_completion_length": metrics["completion_length"]}
        if config["kind"] == "evaluate":
            summary["peak_allocated_gib"] = metadata["peak_allocated_gib"]
        write_json(run_dir / "summary.json", summary)
        write_json(run_dir / "config.json", config)
        write_json(run_dir / "evaluation_environment.json", env)
        register_run(root, run_dir, summary)
        event(run_dir, "validation_complete", validation=metrics)
        print("Trainable parameters during evaluation: 0", flush=True)
        for level in ("all", "easy", "medium", "hard"):
            m = metrics[level]
            print(f"{level}: {m['accuracy']:.2%} ({m['correct']}/{m['count']})", flush=True)
        return summary
