"""Pinned GRPO with operational checkpointing; optimizer/loss settings match starter."""
import os
import signal
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback, set_seed
from trl import GRPOTrainer

from .checkpointing import (commit_checkpoint, latest_checkpoint, new_staging_root,
                            remove_empty_staging, snapshot_sources)
from .compliance import finite_parameters, frozen_base_hash, parameter_inventory, validate_optimizer
from .config import check_dependencies, config_hash, grpo_args, validate
from .data import CSV_HASHES, audit, grpo_dataset_rows
from .modeling import attach_lora, load_base
from .prompting import prompt_messages
from .sampling import ReplayRepeatSampler
from .tracking import Tracker, append_jsonl, event, reconcile_jsonl, register_run
from .training_prefixes import load_training_prefixes, snapshot_training_prefixes
from .utils import (environment, file_hash, finite_tree, git_identity, read_json, run_lock,
                    tree_hashes, utc_now, write_json)


def source_identity(root):
    return {"package": tree_hashes(Path(root) / "src" / "grpo_project"),
            "requirements": file_hash(Path(root) / "requirements.txt"),
            "dependency_lock": file_hash(Path(root) / "requirements-lock.txt"),
            "pyproject": file_hash(Path(root) / "pyproject.toml")}


def immutable_args(args):
    result = args.to_dict()
    for name in ("output_dir", "logging_dir", "run_name"):
        result.pop(name, None)
    return result


def grpo_examples(rows, config, training_prefixes=None):
    examples = [{"prompt": prompt_messages(row["expression"], config), "answer": int(row["answer"]),
                 "question_id": row["id"], "difficulty": row["difficulty"]} for row in rows]
    if config.get("reward") in {"column_progress", "scaffold_progress"}:
        for example, row in zip(examples, rows, strict=True):
            example["expression"] = row["expression"]
    if training_prefixes is not None:
        if {row['id'] for row in rows} != set(training_prefixes):
            raise ValueError('Training prefix metadata must cover exactly the current TRAIN rows')
        for example, row in zip(examples, rows, strict=True):
            prefix = training_prefixes[row['id']]
            if not isinstance(prefix, str) or prefix and not prefix.endswith('\n'):
                raise ValueError('Training prefix must be an exact string of complete working lines')
            example['training_prefix'] = prefix
            if prefix:
                example['prompt'].append({'role': 'assistant', 'content': prefix})
    return examples


def build_reference(model, config):
    """Optional frozen OWN initial policy; original-base KL remains the default."""
    if config.get("reference_policy") != "warm_start":
        return None
    from trl.models import create_reference_model
    reference = create_reference_model(model)
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError("Reference policy must be entirely frozen")
    return reference


def build_optimizer(model, config, args):
    """Use PEFT's native LoRA+ grouping only when explicitly requested."""
    if "loraplus_lr_ratio" not in config:
        return None  # Preserve Trainer's original optimizer, including E01.
    from peft.optimizers import create_loraplus_optimizer
    optimizer = create_loraplus_optimizer(
        model, torch.optim.AdamW, lr=args.learning_rate,
        loraplus_lr_ratio=config["loraplus_lr_ratio"],
        betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_epsilon,
        loraplus_weight_decay=args.weight_decay,
    )
    validate_optimizer(model, optimizer)
    return optimizer


class ReliabilityCallback(TrainerCallback):
    def __init__(self, owner, checkpoint_steps, stop_after_step):
        self.owner = owner
        self.cadence = checkpoint_steps
        self.stop_after_step = stop_after_step
        self.signal_requested = False

    def on_train_begin(self, args, state, control, **kwargs):
        self.owner.tracker.start()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        # Called after Accelerate's unscale/clipping. Check the norm too, because
        # clipping can turn an overflow into NaNs. Never silently hide bad updates.
        # Native GradScaler handles scaled-gradient overflow by skipping the
        # update and backing off its scale. Raw loss and resulting weights must
        # still be finite. BF16/no-scaler training keeps the strict grad check.
        if getattr(getattr(self.owner, "accelerator", None), "scaler", None) is None:
            finite_parameters(kwargs["model"], gradients=True)

    def on_step_end(self, args, state, control, **kwargs):
        t = self.owner
        finite_parameters(kwargs["model"])
        if t.accelerator.optimizer_step_was_skipped:
            t.tracker.state["skipped_amp_updates"] += 1
        stop = (self.signal_requested or (Path(args.output_dir) / "STOP").exists()
                or (self.stop_after_step is not None and state.global_step >= self.stop_after_step))
        if state.global_step % self.cadence == 0 or stop or state.global_step >= args.max_steps:
            control.should_save = True
        if stop:
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        import math
        logs = logs if logs is not None else {}
        accelerator = getattr(self.owner, "accelerator", None)
        if (getattr(accelerator, "scaler", None) is not None
                and getattr(accelerator, "optimizer_step_was_skipped", False)
                and logs.get("grad_norm") is not None and not math.isfinite(float(logs["grad_norm"]))):
            # Keep both our JSON and native TrainerState valid, with an honest
            # overflow marker. Other non-finite metrics remain fatal.
            logs.update(grad_norm=None, amp_overflow=True)
            history = getattr(state, "log_history", [])
            if history and history[-1].get("step") == state.global_step:
                history[-1].update(grad_norm=None, amp_overflow=True)
        finite_tree(logs or {}, "trainer metrics")
        append_jsonl(Path(args.output_dir) / "metrics.jsonl", {"step": state.global_step, **(logs or {})})


class ReliableGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, identity, tracker, checkpoint_steps, stop_after_step=None,
                 recovery=None, **kwargs):
        self.identity = identity
        self.tracker = tracker
        self.recovery = recovery
        self._staging_root = None
        super().__init__(*args, **kwargs)
        if self.args.num_iterations != 1 or self.args.steps_per_generation != self.args.gradient_accumulation_steps:
            raise ValueError("Recovery requires one update per fully consumed rollout batch")
        if self.accelerator.num_processes != 1:
            raise ValueError("Single GPU only")
        if recovery is not None:
            self._step = recovery["microstep"]
            self._buffered_inputs = None  # Saved only after the entire rollout batch was consumed.
            self.tracker.restore(recovery["tracker"])
        self.tracker.step = lambda: self.state.global_step + 1
        self.reliability = ReliabilityCallback(self, checkpoint_steps, stop_after_step)
        self.add_callback(self.reliability)

    def create_optimizer(self):
        result = super().create_optimizer()
        validate_optimizer(self.model, self.optimizer)
        return result

    def _get_train_sampler(self, dataset=None):
        dataset = dataset if dataset is not None else self.train_dataset
        groups_per_update = self.args.generation_batch_size // self.num_generations
        updates_per_pass = len(dataset) // groups_per_update
        if updates_per_pass < 1:
            raise ValueError("Dataset is smaller than one generation batch")
        return ReplayRepeatSampler(data_source=dataset,
                                   mini_repeat_count=self.num_generations,
                                   batch_size=groups_per_update,
                                   repeat_count=self.num_iterations * self.args.steps_per_generation,
                                   shuffle=self.shuffle_dataset, seed=self.args.seed,
                                   minimum_epoch=(self.recovery or {}).get("step", 0) // updates_per_pass)

    def _get_output_dir(self, trial):
        return str(self._staging_root) if self._staging_root is not None else super()._get_output_dir(trial)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        finite_tree(result, "GRPO loss")
        return result

    def _save_checkpoint(self, model, trial):
        started = time.monotonic()
        step = self.state.global_step
        if self._step != step * self.args.gradient_accumulation_steps:
            raise ValueError("Cannot checkpoint a partial rollout/accumulation cycle")
        finite_parameters(self.model)
        # Frozen parameters and optimizer membership are checked at construction.
        # A full base copy/hash is useful at the endpoint, not every periodic save.
        if (step == self.args.max_steps
                and frozen_base_hash(self.model) != self.identity["frozen_base_sha256"]):
            raise ValueError("Frozen base weights changed")
        root = Path(self.args.output_dir)
        staging = new_staging_root(root)
        self._staging_root = staging
        try:
            super()._save_checkpoint(model, trial)
            checkpoint = staging / f"checkpoint-{step}"
            recovery = {"schema": 1, "identity": self.identity, "step": step, "microstep": self._step,
                        "tracker": self.tracker.snapshot(), "rollout_buffer_consumed": True,
                        "peak_allocated_gib": max(torch.cuda.max_memory_allocated() / 2**30,
                                                  (self.recovery or {}).get("peak_allocated_gib", 0)),
                        "peak_reserved_gib": max(torch.cuda.max_memory_reserved() / 2**30,
                                                 (self.recovery or {}).get("peak_reserved_gib", 0))}
            torch.save(recovery, checkpoint / "recovery.pt")
            # Parent writes the authoritative RNG/optimizer/scheduler/scaler state.
            # Serializing/CPU verification must not consume training RNG.
            committed = commit_checkpoint(checkpoint, root, step, self.identity)
            self.recovery = recovery
            event(root, "checkpoint_committed", step=step, path=committed.name,
                  checkpoint_wall_seconds=time.monotonic() - started)
        finally:
            self._staging_root = None
            remove_empty_staging(staging)


def export_adapter(trainer, tokenizer, config, root, kind=None, complete=None):
    root = Path(root)
    destination = root / "adapter"
    if destination.exists():
        artifact = read_json(destination / "artifact.json")
        if (artifact["step"] != trainer.state.global_step or artifact["config_hash"] != config_hash(config)
                or artifact["adapter_sha256"] != file_hash(destination / "adapter_model.safetensors")):
            raise FileExistsError("Existing adapter belongs to a different endpoint")
        return destination
    staging = new_staging_root(root)
    trainer.save_model(str(staging))
    tokenizer.save_pretrained(str(staging))
    write_json(staging / "artifact.json", {"config": config, "config_hash": config_hash(config),
               "step": trainer.state.global_step,
               "complete": complete if complete is not None else trainer.state.global_step == config["training"]["max_steps"],
               "kind": kind or ("smoke" if config["experiment"] == "SMOKE" else "grpo"),
               "identity": trainer.identity,
               "adapter_sha256": file_hash(staging / "adapter_model.safetensors")})
    os.replace(staging, destination)
    return destination


def train(root, config, run_dir, resume=False, stop_after_step=None):
    """Explicit entry point; no command here provisions or connects to a host."""
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    config = validate(config)
    if config["kind"] != "train":
        raise ValueError("Evaluation-only recipe cannot train")
    if stop_after_step is not None and (type(stop_after_step) is not int or stop_after_step <= 0):
        raise ValueError("Stop step must be a positive absolute optimizer step")
    check_dependencies()
    audit(root)
    # Check CUDA before writing an empty run or downloading a model.
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires an explicitly selected CUDA GPU")
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir / ".run.lock"):
        return _train_locked(root, config, run_dir, resume, stop_after_step)


def _train_locked(root, config, run_dir, resume, stop_after_step):
    if not resume and any(p.name != ".run.lock" for p in run_dir.iterdir()):
        raise FileExistsError("Run exists; use --resume or a new run directory")
    if resume and not (run_dir / "identity.json").exists():
        raise FileNotFoundError("No existing experiment to resume")
    if (run_dir / "STOP").exists():
        raise ValueError("Remove the previous STOP file before launching or resuming")
    fit_rows = grpo_dataset_rows(root, config)
    prefixes, prefix_identity, prefix_payload = load_training_prefixes(root, config, fit_rows)
    set_seed(config["seed"])
    # Configuration is identical to official GRPOConfig; recovery is callback-driven.
    model, tokenizer, bf16 = load_base(config)
    parent_sha = None
    if config.get("warm_start"):
        from .modeling import attach_warm_start
        parent = (root / config["warm_start"]).resolve()
        if not parent.is_relative_to(root):
            raise ValueError("Warm start must be a Project 2 artifact")
        model, parent_sha = attach_warm_start(model, config, parent)
    else:
        model = attach_lora(model, config)
    inventory = parameter_inventory(model, config["lora"])
    args = grpo_args(config, run_dir, bf16)
    env = environment()
    identity = {"schema": 1, "config": config, "config_hash": config_hash(config),
                "source": source_identity(root), "data": CSV_HASHES,
                "environment": env, "resolved_training_args": immutable_args(args),
                "precision": {"dtype": "bfloat16" if bf16 else "float16", "scaler": not bf16},
                "frozen_base_sha256": frozen_base_hash(model)}
    if parent_sha:
        identity["warm_start_sha256"] = parent_sha
    if config.get("reference_policy"):
        identity["reference_policy"] = {"kind": "warm_start", "adapter_sha256": parent_sha}
    if prefix_identity is not None:
        identity['training_prefixes'] = prefix_identity
    checkpoint, recovery = None, None
    if resume:
        if read_json(run_dir / "identity.json") != identity:
            raise ValueError("Resume source/config/data/environment/precision identity differs")
        snapshot_training_prefixes(run_dir, prefix_payload, prefix_identity, resume=True)
        checkpoint = latest_checkpoint(run_dir, identity)
        recovery = torch.load(checkpoint / "recovery.pt", map_location="cpu", weights_only=False)
        if stop_after_step is not None and stop_after_step <= recovery["step"]:
            raise ValueError("Stop step is already reached")
        for name in ("rewards.jsonl", "rollouts.jsonl", "metrics.jsonl"):
            reconcile_jsonl(run_dir / name, recovery["step"])
    else:
        write_json(run_dir / "identity.json", identity)
        write_json(run_dir / "config.json", config)
        write_json(run_dir / "environment.json", {**env, "git": git_identity(root), "created_utc": utc_now()})
        write_json(run_dir / "parameters.json", inventory)
        snapshot_sources(root, run_dir)
        snapshot_training_prefixes(run_dir, prefix_payload, prefix_identity)
    prompts_per_update = (config["training"]["per_device_train_batch_size"] *
                          config["training"]["gradient_accumulation_steps"] // config["training"]["num_generations"])
    if len(fit_rows) % prompts_per_update:
        raise ValueError("Training subset must contain complete rollout batches for reliable recovery")
    tracker = Tracker(run_dir, config["training"]["num_generations"],
                      training_count=len({r["id"] for r in fit_rows}),
                      prefix_tokenizer=tokenizer if prefix_identity is not None else None)
    ds = Dataset.from_list(grpo_examples(fit_rows, config, prefixes))
    # Clone the immutable warm start BEFORE Trainer restores the actor checkpoint.
    # A resume therefore uses the same reference rather than the interrupted actor.
    reference = build_reference(model, config)
    trainer = ReliableGRPOTrainer(model=model, args=args, processing_class=tokenizer,
                   reward_funcs=tracker.reward_function(config["training"]["max_completion_length"],
                                                        config.get("reward", "official")),
                   train_dataset=ds, identity=identity, tracker=tracker,
                   checkpoint_steps=config["checkpoint_steps"], stop_after_step=stop_after_step, recovery=recovery,
                   optimizers=(build_optimizer(model, config, args), None))
    if reference is not None:
        trainer.ref_model = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
    print(f"Trainable parameters: {inventory['trainable_parameters']:,}", flush=True)
    event(run_dir, "resume" if resume else "start", from_step=recovery["step"] if recovery else 0,
          environment=env)
    old_handlers = {}
    if __import__("threading").current_thread() is __import__("threading").main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, lambda *_: setattr(trainer.reliability, "signal_requested", True))
    torch.cuda.reset_peak_memory_stats()
    status = "failed"
    started = time.monotonic()
    try:
        if not recovery or recovery["step"] < config["training"]["max_steps"]:
            trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        else:
            # Completed training can recover an interrupted final export without another update.
            trainer._load_from_checkpoint(str(checkpoint))
            from transformers.trainer_callback import TrainerState
            trainer.state = TrainerState.load_from_json(str(checkpoint / "trainer_state.json"))
        tracker.stop()
        complete = trainer.state.global_step == config["training"]["max_steps"]
        if complete:
            export_adapter(trainer, tokenizer, config, run_dir)
        status = "complete" if complete else "interrupted"
        return {"status": status, "step": trainer.state.global_step, "run_dir": str(run_dir)}
    except BaseException as exc:
        event(run_dir, "failure", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        tracker.stop()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        torch.cuda.synchronize()
        summary = {"experiment": config["experiment"], "status": status,
                   "config_hash": config_hash(config), "git": read_json(run_dir / "environment.json")["git"],
                   "seed": config["seed"], "software_versions": env["packages"],
                   "trainable_parameters": inventory["trainable_parameters"], "gpu": env["gpu"],
                   "peak_allocated_gib": max(torch.cuda.max_memory_allocated() / 2**30,
                                               (recovery or {}).get("peak_allocated_gib", 0)),
                   "peak_reserved_gib": max(torch.cuda.max_memory_reserved() / 2**30,
                                              (recovery or {}).get("peak_reserved_gib", 0)),
                   "step": trainer.state.global_step, "validation": None, "invalid_answer_rate": None,
                   "session_wall_seconds": time.monotonic() - started,
                   "checkpoint_resume_history": "events.jsonl", **tracker.summary()}
        write_json(run_dir / "history.json", trainer.state.log_history)
        write_json(run_dir / "summary.json", summary)
        register_run(root, run_dir, summary)
        event(run_dir, status, step=trainer.state.global_step)
