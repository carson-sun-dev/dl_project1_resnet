"""Explicit local operations; never provisions, connects, uploads, or auto-launches jobs."""
import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path

from . import config as recipes
from .data import audit, prepare


def run_stage(command):
    """Wait for a child after relaying stop signals, so timeout's kill grace works.

    The parent must stay alive until the worker saves/exits; otherwise a detached
    worker could outlive a timed-out orchestrator. Process groups are owned by the
    Linux timeout/scheduler, not recreated here.
    """
    process = subprocess.Popen(command)
    stopped = False
    def relay(signum, _frame):
        nonlocal stopped
        stopped = True
        if process.poll() is None:
            try:
                process.send_signal(signum)
            except ProcessLookupError:
                pass
    previous = {sig: signal.signal(sig, relay) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        returncode = process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    return stopped


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Project 2 checkout (default current directory)")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("prepare", "audit", "preflight"):
        s = sub.add_parser(name)
        if name == "preflight":
            s.add_argument("--require-cuda", action="store_true")
    for name in ("plan", "budget", "run", "train", "sft", "evaluate", "predict", "infer"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, required=True)
        if name in {"run", "train", "sft", "evaluate"}:
            s.add_argument("--run-dir", type=Path, required=True)
        if name in {"run", "train", "sft"}:
            s.add_argument("--resume", action="store_true")
            s.add_argument("--stop-after-step", type=int)
        if name in {"evaluate", "predict", "infer"}:
            s.add_argument("--adapter", type=Path, required=name in {"predict", "infer"})
        if name in {"predict", "infer"}:
            s.add_argument("--output", type=Path, required=True)
        if name == "infer":
            s.add_argument("--input", type=Path, required=True)
    s = sub.add_parser("verify-checkpoint")
    s.add_argument("--run-dir", type=Path, required=True)
    s = sub.add_parser("validate-submission")
    s.add_argument("--file", type=Path, required=True)
    s.add_argument("--traces", type=Path, required=True)
    s = sub.add_parser("mine-training")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--group-size", type=int, default=4)
    s.add_argument("--limit", type=int)
    s.add_argument("--offset", type=int, default=0)
    s.add_argument("--adapter", type=Path)
    s.add_argument("--difficulties", nargs="+", choices=["easy", "medium", "hard"], default=["hard"])
    s.add_argument("--mixed-only", action="store_true")
    s.add_argument("--batch-size", type=int, default=2)
    s.add_argument("--assistant-prefix", default="")
    s.add_argument("--min-equations", type=int, default=1)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    root = args.root.resolve()
    if args.command == "prepare":
        result = prepare(root)
    elif args.command == "audit":
        result = audit(root)
    elif args.command == "preflight":
        recipes.check_dependencies()
        from .utils import environment
        result = {"data": audit(root), "environment": environment(), "training_started": False}
        if args.require_cuda:
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("CUDA preflight requires exactly one exposed NVIDIA GPU")
    elif args.command == "verify-checkpoint":
        from .checkpointing import latest_checkpoint
        from .utils import read_json
        path = latest_checkpoint(args.run_dir, read_json(args.run_dir / "identity.json"))
        result = {"verified": str(path)}
    elif args.command == "validate-submission":
        from .submission import validate_submission
        result = validate_submission(root, args.file, args.traces)
    elif args.command == "mine-training":
        from .mining import mine
        result = mine(root, recipes.load(args.config), args.output, args.group_size, args.limit, args.offset,
                      args.adapter, args.difficulties, args.mixed_only, args.batch_size,
                      args.assistant_prefix, args.min_equations)
    else:
        c = recipes.load(args.config)
        if args.command in {"plan", "budget"}:
            result = {"config": c, "config_hash": recipes.config_hash(c),
                      "estimated_adapter_parameters": recipes.budget(c["lora"]),
                      "trainable_parameters": 0 if c["kind"] == "evaluate" else recipes.budget(c["lora"]),
                      "training_started": False}
        elif args.command == "train":
            from .train import train
            result = train(root, c, args.run_dir, args.resume, args.stop_after_step)
        elif args.command == "sft":
            if args.stop_after_step is not None:
                raise ValueError("SFT uses native epoch checkpoints; request early stop with the STOP file")
            from .sft import train_sft
            result = train_sft(root, c, args.run_dir, args.resume)
        elif args.command == "evaluate":
            from .evaluate import evaluate
            result = evaluate(root, c, args.run_dir, args.adapter)
        elif args.command == "predict":
            from .submission import predict_test
            result = predict_test(root, c, args.adapter, args.output)
        elif args.command == "infer":
            from .predict import predict_file
            result = predict_file(c, args.adapter, args.input, args.output)
        elif args.command == "run":
            # Each stage is a clean process, matching the official notebook's memory behavior.
            base = [sys.executable, "-u", "-m", "grpo_project", "--root", str(root)]
            common = ["--config", str(args.config.resolve()), "--run-dir", str(args.run_dir.resolve())]
            if c["kind"] in {"train", "sft"}:
                command = base + ["sft" if c["kind"] == "sft" else "train"] + common
                if args.resume:
                    command.append("--resume")
                if args.stop_after_step is not None:
                    command += ["--stop-after-step", str(args.stop_after_step)]
                stopped = run_stage(command)
                from .utils import read_json
                summary = read_json(args.run_dir / "summary.json")
                if stopped or summary["status"] != "complete":
                    print(json.dumps(summary, indent=2))
                    return 0
                evaluate_command = base + ["evaluate"] + common + ["--adapter", str(args.run_dir.resolve() / "adapter")]
            else:
                if args.resume or args.stop_after_step is not None:
                    raise ValueError("Frozen-base evaluation does not support training resume/stop flags")
                evaluate_command = base + ["evaluate"] + common
            if not (args.run_dir / "validation" / "metadata.json").exists():
                run_stage(evaluate_command)
            else:
                from .evaluate import verify_prediction_export
                verify_prediction_export(args.run_dir / "validation", c)
            result = {"run_dir": str(args.run_dir.resolve()), "status": "complete"}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
