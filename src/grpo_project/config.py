"""Strict, complete recipes. Operational checkpoint hooks do not change GRPO settings."""
import copy
import math
import re
from pathlib import Path

from .utils import json_hash, read_json

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Official model API metadata resolved 2026-12-03; no weights fetched during implementation.
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PINNED = {"transformers": "4.52.4", "trl": "0.18.1", "peft": "0.15.2",
          "accelerate": "1.7.0", "datasets": "3.6.0"}
OFFICIAL_TRAINING = {
    "max_steps": 150, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 4,
    "num_generations": 4, "max_prompt_length": 128, "max_completion_length": 64,
    "learning_rate": 2e-5, "temperature": 0.9, "top_p": 1.0, "top_k": None,
    "beta": 0.02, "loss_type": "grpo", "num_iterations": 1,
    "gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "use_vllm": False, "logging_steps": 5, "save_strategy": "no", "report_to": "none",
    "remove_unused_columns": False,
}
DEFAULT = {
    "experiment": "E01", "kind": "train", "seed": 42, "model": MODEL, "revision": REVISION,
    "lora": {"rank": 8, "alpha": 16, "targets": ["q_proj", "v_proj"], "dropout": 0.0},
    "training": OFFICIAL_TRAINING,
    "inference": {"max_new_tokens": 64, "batch_size": 8, "do_sample": False,
                  "num_beams": 1, "num_return_sequences": 1, "prompt": "official", "parser": "official"},
    "checkpoint_steps": 25,
}
DIMS = {"q_proj": (896, 896), "v_proj": (896, 128), "k_proj": (896, 128),
        "o_proj": (896, 896), "gate_proj": (896, 4864), "up_proj": (896, 4864),
        "down_proj": (4864, 896)}


def positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def budget(lora):
    targets = lora["targets"]
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= DIMS.keys():
        raise ValueError("Invalid or duplicate LoRA target")
    positive_int(lora["rank"], "LoRA rank")
    for field in ("rank_pattern", "alpha_pattern"):
        pattern = lora.get(field, {})
        if not isinstance(pattern, dict):
            raise ValueError("LoRA patterns must be dictionaries")
        for key in pattern:
            if key in targets:
                continue
            match = re.fullmatch(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)", key) if isinstance(key, str) else None
            if (not match or not 0 <= int(match[1]) < 24 or match[3] not in targets
                    or projection_path(int(match[1]), match[3]) != key):
                raise ValueError("LoRA patterns must name configured targets or exact layer paths")
            if match[3] in pattern:
                raise ValueError("Layer LoRA patterns cannot shadow generic target patterns")
    for rank in lora.get("rank_pattern", {}).values():
        positive_int(rank, "module LoRA rank")
    return sum(rank_for(lora, target, layer) * sum(DIMS[target])
               for layer in range(24) for target in targets)


def projection_path(layer, target):
    block = "mlp" if target in {"gate_proj", "up_proj", "down_proj"} else "self_attn"
    return f"model.layers.{layer}.{block}.{target}"


def rank_for(lora, target, layer=None):
    pattern = lora.get("rank_pattern", {})
    default = pattern.get(target, lora["rank"])
    return pattern.get(projection_path(layer, target), default) if layer is not None else default


def alpha_for(lora, target, layer=None):
    pattern = lora.get("alpha_pattern", {})
    default = pattern.get(target, lora["alpha"])
    return pattern.get(projection_path(layer, target), default) if layer is not None else default


def validate(config):
    c = copy.deepcopy(config)
    if not set(DEFAULT) <= set(c) or set(c) - set(DEFAULT) - {"sft", "warm_start", "train_holdout", "train_selection", "training_prefixes", "curriculum", "reward", "warm_start_expand", "precision", "reference_policy", "loraplus_lr_ratio"}:
        raise ValueError("Configuration has missing or unsupported fields")
    if c.get("precision", "auto") not in {"auto", "float16"}:
        raise ValueError("Unsupported compute precision")
    if c.get("reward", "official") not in {"official", "label_distance", "working_bonus", "units_first", "column_progress", "scaffold_progress"}:
        raise ValueError("Unsupported training reward")
    if "curriculum" in c:
        curriculum = c["curriculum"]
        if (not isinstance(curriculum, dict) or not {"difficulties", "mixed_only"} <= set(curriculum)
                or set(curriculum) - {"difficulties", "mixed_only", "hard_mixed_repeats"}
                or not isinstance(curriculum["difficulties"], list) or not curriculum["difficulties"]
                or len(set(curriculum["difficulties"])) != len(curriculum["difficulties"])
                or not set(curriculum["difficulties"]) <= {"easy", "medium", "hard"}
                or type(curriculum["mixed_only"]) is not bool):
            raise ValueError("Curriculum must filter original training rows only")
        positive_int(curriculum.get("hard_mixed_repeats", 1), "hard mixed repetitions")
        if c["kind"] != "train" and curriculum.get("hard_mixed_repeats", 1) != 1:
            raise ValueError("Repetition weights apply only to GRPO training")
    for field in ("train_holdout", "train_selection", "training_prefixes"):
        if field in c:
            holdout = c[field]
            if (not isinstance(holdout, dict) or set(holdout) != {"path", "sha256"}
                    or not isinstance(holdout["path"], str) or not re.fullmatch(r"[a-f0-9]{64}", holdout["sha256"])):
                raise ValueError("Training subset requires an immutable ID manifest")
    if 'training_prefixes' in c and (c['kind'] != 'train' or not c.get('train_holdout') or not c.get('train_selection')
            or c['inference']['prompt'] != 'scaffold_v1'):
        raise ValueError('Training prefixes require GRPO, explicit TRAIN split/replay and ordinary scaffold prompt')
    if not re.fullmatch(r"[A-Za-z0-9_-]+", c["experiment"]) or c["kind"] not in {"train", "evaluate", "sft"}:
        raise ValueError("Invalid experiment name/kind")
    if type(c["seed"]) is not int or c["seed"] < 0:
        raise ValueError("Invalid seed")
    if c["model"] != MODEL or not re.fullmatch(r"[a-f0-9]{40}", c["revision"]):
        raise ValueError("Use only the official base at an immutable revision")
    lora = c["lora"]
    if (not set(DEFAULT["lora"]) <= set(lora) or set(lora) - set(DEFAULT["lora"]) - {"rank_pattern", "alpha_pattern"}
            or budget(lora) > 1_000_000):
        raise ValueError("LoRA parameter cap exceeded or unsupported LoRA fields")
    if (not isinstance(lora["alpha"], (int, float)) or not math.isfinite(lora["alpha"])
            or lora["alpha"] <= 0 or lora["dropout"] != 0.0):
        raise ValueError("Positive alpha and zero dropout required in this implementation")
    if any(type(a) not in (int, float) or not math.isfinite(a) or a <= 0
           for a in lora.get("alpha_pattern", {}).values()):
        raise ValueError("Module LoRA alpha must be positive and finite")
    inf = c["inference"]
    if c.get("reward") == "units_first" and inf.get("prompt") != "units_first_v1":
        raise ValueError("Units-first reward requires its matching fixed prompt")
    if c.get("reward") == "column_progress" and inf.get("prompt") != "column_v1":
        raise ValueError("Column progress requires its matching fixed prompt")
    if c.get("reward") == "scaffold_progress" and inf.get("prompt") != "scaffold_v1":
        raise ValueError("Arithmetic progress requires its matching fixed prompt")
    if set(inf) != set(DEFAULT["inference"]):
        raise ValueError("Unsupported inference overrides")
    positive_int(inf["batch_size"], "inference batch size")
    positive_int(inf["max_new_tokens"], "inference token cap")
    positive_int(inf["num_beams"], "number of beams")
    positive_int(inf["num_return_sequences"], "number of sequences")
    if (inf["max_new_tokens"] > 128 or inf["do_sample"] is not False or inf["num_beams"] != 1
            or inf["num_return_sequences"] != 1 or inf["prompt"] not in {"official", "reasoning_v1", "compact_v1", "order_v1", "decompose_v1", "units_first_v1", "column_v1", "scaffold_v1", "scaffold_units_first_v1", "scaffold_padded_v1", "subtract_first_v1", "four_fact_horner_v1", "arithmetic_tail_v1", "complement100_v1"}
            or inf["parser"] != "official"):
        raise ValueError("Competition requires a fixed permitted prompt/parser and single greedy <=128 tokens")
    t = c["training"]
    if not set(OFFICIAL_TRAINING) <= set(t) or set(t) - set(OFFICIAL_TRAINING) - {"scale_rewards"}:
        raise ValueError("Unsupported training override")
    if "scale_rewards" in t and type(t["scale_rewards"]) is not bool:
        raise ValueError("Reward scaling must be boolean")
    for key in ("max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
                "num_generations", "max_prompt_length", "max_completion_length", "logging_steps"):
        positive_int(t[key], key)
    if t["num_generations"] < 2:
        raise ValueError("GRPO needs at least two completions per group")
    effective = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
    if effective % t["num_generations"]:
        raise ValueError("Effective batch must be divisible by group size")
    if 1800 % (effective // t["num_generations"]):
        raise ValueError("Recovery requires complete generation batches over the official training pass")
    for key in ("learning_rate", "temperature", "top_p", "beta"):
        if type(t[key]) not in (int, float) or not math.isfinite(t[key]) or t[key] < 0:
            raise ValueError(f"Invalid {key}")
    if t["learning_rate"] == 0 or t["temperature"] == 0 or not 0 < t["top_p"] <= 1:
        raise ValueError("Invalid LR/temperature/top_p")
    # Keep the first implementation's recovery contract deliberately narrow.
    if type(t["gradient_checkpointing"]) is not bool:
        raise ValueError("Gradient checkpointing must be boolean")
    if t["loss_type"] not in {"grpo", "dr_grpo"}:
        raise ValueError("Use a verified native GRPO loss normalization")
    fixed = ("num_iterations", "gradient_checkpointing_kwargs",
             "use_vllm", "save_strategy", "report_to", "remove_unused_columns", "top_k")
    if any(t[k] != OFFICIAL_TRAINING[k] for k in fixed):
        raise ValueError("Unsupported algorithm/backend override; recovery contract must be extended first")
    positive_int(c["checkpoint_steps"], "checkpoint cadence")
    if c["kind"] == "sft":
        s = c.get("sft", {})
        required = {"epochs", "learning_rate", "batch_size", "accumulation_steps", "max_length"}
        if not required <= set(s) or set(s) - required - {"trace_file", "trace_sha256", "drop_untraced_hard", "working_format", "answer_format", "loss_mask", "weight_decay", "lr_scheduler_type", "target_views"}:
            raise ValueError("SFT needs a complete explicit recipe")
        if 'weight_decay' in s and (type(s['weight_decay']) not in (int, float)
                or not math.isfinite(s['weight_decay']) or s['weight_decay'] < 0):
            raise ValueError('SFT weight decay must be finite and nonnegative')
        if s.get('lr_scheduler_type', 'linear') not in {'linear', 'constant'}:
            raise ValueError('SFT scheduler must be native linear or constant')
        if s.get("answer_format", "canonical") not in {"canonical", "units_first", "equation", "equation_units_first", "equation_padded"}:
            raise ValueError("Unsupported SFT answer representation")
        if s.get("loss_mask", "full") not in {"full", "results"}:
            raise ValueError("Unsupported SFT loss mask")
        if "target_views" in s:
            if s["target_views"] not in {"full_pair", "full_and_operands"} or s.get("loss_mask", "full") != "full":
                raise ValueError("Paired SFT target views require full_pair/full_and_operands and full loss masking")
            if s["target_views"] == "full_and_operands" and s.get("answer_format", "canonical") != "equation":
                raise ValueError("Operand target views require ordinary equation targets")
        if s.get("loss_mask") == "results" and s.get("answer_format", "canonical") != "equation":
            raise ValueError("Result loss masking requires equation supervision")
        if s.get("answer_format") in {"equation", "equation_units_first", "equation_padded"} and s.get("working_format", "raw") != "raw":
            raise ValueError("Equation supervision preserves provided expressions and selected trace text")
        if ((s.get("answer_format") == "equation_units_first")
                != (inf["prompt"] == "scaffold_units_first_v1")):
            raise ValueError("Reversed working requires its matching fixed prompt and equation_units_first format")
        if ((s.get("answer_format") == "equation_padded")
                != (inf["prompt"] == "scaffold_padded_v1")):
            raise ValueError("Padded working requires its matching fixed prompt and equation_padded format")
        if s.get("answer_format") == "units_first" and ("trace_file" in s or inf["prompt"] != "units_first_v1"):
            raise ValueError("Units-first label targets require their matching prompt and no reasoning corpus")
        if s.get("working_format", "raw") not in ("raw", "minimal"):
            raise ValueError("Working format must be raw or minimal")
        if ("trace_file" in s) != ("trace_sha256" in s):
            raise ValueError("Training traces require path and immutable hash")
        if "drop_untraced_hard" in s and (type(s["drop_untraced_hard"]) is not bool or "trace_file" not in s):
            raise ValueError("Hard training filter requires explicit verified traces")
        for key in ("epochs", "batch_size", "accumulation_steps", "max_length"):
            positive_int(s[key], "SFT " + key)
        if type(s["learning_rate"]) not in (int, float) or not 0 < s["learning_rate"] < 1:
            raise ValueError("Invalid SFT learning rate")
    elif "sft" in c:
        raise ValueError("SFT settings require an SFT recipe")
    if "warm_start" in c:
        if c["kind"] not in {"train", "sft"} or not isinstance(c["warm_start"], str) or not c["warm_start"]:
            raise ValueError("Warm start requires an explicit GRPO parent adapter")
    if "warm_start_expand" in c and (c["warm_start_expand"] is not True or "warm_start" not in c):
        raise ValueError("Rank/target expansion must explicitly name its warm-start parent")
    if "reference_policy" in c:
        if (c["reference_policy"] != "warm_start" or c["kind"] != "train"
                or "warm_start" not in c or t["beta"] <= 0):
            raise ValueError("Own reference requires a GRPO warm-start parent and positive KL coefficient")
    if "loraplus_lr_ratio" in c:
        ratio = c["loraplus_lr_ratio"]
        if c["kind"] != "train" or type(ratio) not in (int, float) or not math.isfinite(ratio) or not 1 <= ratio <= 128:
            raise ValueError("LoRA+ requires GRPO and a finite B/A learning-rate ratio in [1,128]")
    if c["experiment"] == "E01":
        if (set(c) != set(DEFAULT) or c["kind"] != "train" or c["seed"] != 42 or lora != DEFAULT["lora"]
                or t != OFFICIAL_TRAINING or inf != DEFAULT["inference"]):
            raise ValueError("E01 must retain the exact official experimental settings")
    if c["experiment"] == "E00" and c["kind"] != "evaluate":
        raise ValueError("E00 is frozen-base evaluation only")
    return c


def load(path):
    return validate(read_json(Path(path)))


def config_hash(config):
    return json_hash(validate(config))


def grpo_args(config, output_dir, bf16):
    from trl import GRPOConfig
    return GRPOConfig(output_dir=str(output_dir), **config["training"], seed=config["seed"],
                      fp16=not bf16, bf16=bf16)


def check_dependencies():
    from importlib.metadata import version
    for package, wanted in PINNED.items():
        if version(package) != wanted:
            raise RuntimeError(f"{package} must be {wanted}; found {version(package)}")
