"""Short native TRL SFT warm starts on the supplied training labels only."""
import time
import json
import re
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from .checkpointing import snapshot_sources
from .compliance import finite_parameters, frozen_base_hash, parameter_inventory, validate_optimizer
from .config import config_hash, validate
from .data import CSV_HASHES, training_rows
from .modeling import attach_lora, attach_warm_start, load_base
from .prompting import prompt_messages
from .reward import parse_answer
from .tracking import event, register_run
from .train import export_adapter, immutable_args, source_identity
from .utils import environment, file_hash, finite_tree, git_identity, read_json, run_lock, write_json


def validated_traces(rows, path, preserve_text=False):
    official = {r["id"]: r for r in rows}
    traces, seen = {}, set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        row = official.get(record["id"])
        if (row is None or row["expression"] != record["expression"] or row["answer"] != record["answer"]
                or record["id"] in seen):
            raise ValueError("Trace is not an unchanged official training question")
        seen.add(record["id"])
        selected = record["selected"]
        if selected is not None:
            if selected not in record["completions"] or parse_answer(selected) != int(row["answer"]):
                raise ValueError("Selected trace is not a correct model-generated training completion")
            traces[row["id"]] = selected if preserve_text else selected.strip()
    return traces


def minimal_working(text):
    """Remove presentation markup/headings, preserving generated numeric content."""
    original = text
    text = re.sub(r"\\(?:begin|end)\{(?:align\*?|aligned|equation\*?|array)\}(?:\{[lcr ]+\})?", "", text)
    text = re.sub(r"\\(?:times|cdot)(?![A-Za-z])", " * ", text)
    text = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", text)
    for token in (r"\[", r"\]", r"\(", r"\)"):
        text = text.replace(token, "")
    text = text.replace(r"\\", "\n").replace("&", "")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line and (re.search(r"\d|FINAL:", line) or "\\" in line
                     or any(symbol in line for symbol in "=+-*/()")
                     or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", line)
                     or not re.search(r"[A-Za-z]", line)):
            lines.append(line)
    result = "\n".join(lines)
    if (re.findall(r"\d+", original) != re.findall(r"\d+", result)
            or parse_answer(original) != parse_answer(result)):
        raise ValueError("Working format changed generated numbers or final answer")
    return result


def units_first_target(answer):
    """Re-encode an existing TRAIN label lexically, without computing arithmetic."""
    if not isinstance(answer, str) or re.fullmatch(r"(?:0|-?[1-9][0-9]*)", answer) is None:
        raise ValueError("Units-first targets require canonical integer training labels")
    negative = answer.startswith("-")
    magnitude = answer[1:] if negative else answer
    digits = ("- " if negative else "") + " ".join(reversed(magnitude))
    return "UNITS_FIRST: " + digits + "\nFINAL: " + answer


def reverse_working_integers(text):
    """Involutively re-encode working numerals using strings; preserve FINAL.

    Signs and all digit characters, including zeros, are retained. Identifiers
    and decimal/scientific tokens are not integer tokens. This helper is for
    training notation and CPU audits only; inference must parse ordinary FINAL.
    """
    if not isinstance(text, str):
        raise ValueError("Reversed working requires a source text string")
    return "".join(
        line if re.match(r"^[ \t]*FINAL\s*:", line, re.I)
        else re.sub(r"(?<![\w.])[0-9]+(?![\w.])", lambda match: match[0][::-1], line)
        for line in text.splitlines(keepends=True))


def pad_working_integers(text):
    """Lexically pad existing working magnitudes to four digits; preserve FINAL.

    Signs and noninteger text stay unchanged. Only leading zeros are added;
    this TRAIN target formatter is never used by inference or the answer parser.
    """
    if not isinstance(text, str):
        raise ValueError("Padded working requires a source text string")

    def pad(match):
        if len(match[0]) > 4:
            raise ValueError("Padded working requires integer magnitudes of at most four digits")
        return match[0].zfill(4)

    return "".join(
        line if re.match(r"^[ \t]*FINAL\s*:", line, re.I)
        else re.sub(r"(?<![\w.])[0-9]+(?![\w.])", pad, line)
        for line in text.splitlines(keepends=True))


def sft_examples(rows, tokenizer, config, traces=None):
    sft = config.get("sft", {})
    answer_format = sft.get("answer_format", "canonical")
    if answer_format not in ("canonical", "units_first", "equation", "equation_units_first", "equation_padded"):
        raise ValueError("Unsupported SFT answer format")
    if answer_format == "units_first" and ("trace_file" in sft or traces):
        raise ValueError("Units-first label targets cannot be combined with reasoning traces")
    if answer_format in ("equation", "equation_units_first", "equation_padded") and sft.get("working_format", "raw") != "raw":
        raise ValueError("Equation answer format preserves exact source strings and requires raw working format")
    if answer_format == "equation_units_first" and (sft.get("loss_mask", "full") != "full"
            or config["inference"]["prompt"] != "scaffold_units_first_v1"):
        raise ValueError("Reversed working requires its matching fixed prompt and full completion supervision")
    if answer_format == "equation_padded" and (sft.get("loss_mask", "full") != "full"
            or config["inference"]["prompt"] != "scaffold_padded_v1"):
        raise ValueError("Padded working requires its matching fixed prompt and full completion supervision")
    traces = traces or {}
    examples = []
    for row in rows:
        if answer_format == "units_first":
            target = units_first_target(row["answer"])
        elif row["id"] in traces:
            target = traces[row["id"]]
        elif answer_format in ("equation", "equation_units_first", "equation_padded"):
            target = row["expression"] + " = " + row["answer"] + "\nFINAL: " + row["answer"]
        else:
            target = "FINAL: " + row["answer"]
        if answer_format == "equation_units_first":
            target = reverse_working_integers(target)
        if answer_format == "equation_padded":
            target = pad_working_integers(target)
        if sft.get("working_format", "raw") == "minimal":
            target = minimal_working(target)
        examples.append({"prompt": tokenizer.apply_chat_template(prompt_messages(row["expression"], config),
                         tokenize=False, add_generation_prompt=True),
                         "completion": target + tokenizer.eos_token})
    return examples


def result_completion_mask(example, raw_example, tokenizer):
    """Mask copied context; supervise only existing numeric RHS/FINAL spans and EOS."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Result loss masking requires a fast tokenizer with character offsets")
    prompt, completion = raw_example["prompt"], raw_example["completion"]
    eos = tokenizer.eos_token
    if not eos or not completion.endswith(eos):
        raise ValueError("Result loss masking requires the complete literal EOS target")
    body, text = completion[:-len(eos)], prompt + completion
    if eos in body:
        raise ValueError("Result loss masking requires one completion EOS at the end")
    # Pinned TRL 0.18.1 adds special tokens for our non-conversational string
    # prompt/completion examples. Refuse any difference, including truncation.
    encoded = tokenizer(text=text, add_special_tokens=True, truncation=False, return_offsets_mapping=True)
    ids, old = example["input_ids"], example["completion_mask"]
    if encoded["input_ids"] != ids:
        raise ValueError("Result loss-mask token IDs differ from native SFT preprocessing")
    if (len(old) != len(ids) or len(encoded["offset_mapping"]) != len(ids)
            or not ids or ids[-1] != tokenizer.eos_token_id or old[-1] != 1):
        raise ValueError("Native SFT completion mask or EOS alignment differs")
    spans = []
    for pattern in (r"(?m)^[^=\r\n]+=[ \t]*([+-]?[0-9]{1,6})[ \t]*\r?$",
                    r"(?im)^[ \t]*FINAL:[ \t]*([+-]?[0-9]{1,6})[ \t]*\r?$"):
        spans.extend((len(prompt) + match.start(1), len(prompt) + match.end(1))
                     for match in re.finditer(pattern, body))
    mask = []
    for start, end in encoded["offset_mapping"]:
        selected = any(start < right and end > left for left, right in spans)
        # A result token may include leading whitespace or a sign, but must
        # never straddle an operand/operator or FINAL marker.
        if selected and re.fullmatch(r"[+\-0-9]+", text[start:end].strip()) is None:
            raise ValueError("Result token overlaps copied grammar")
        mask.append(int(selected))
    if not any(mask[:-1]):
        raise ValueError("Result loss masking found no actual numeric target tokens")
    mask[-1] = 1
    if any(selected and not original for selected, original in zip(mask, old, strict=True)):
        raise ValueError("Result loss mask overlaps the original prompt mask")
    return mask


def apply_sft_loss_mask(dataset, examples, tokenizer, sft):
    mode = sft.get("loss_mask", "full")
    if mode == "full":
        return dataset
    if mode != "results" or sft.get("answer_format", "canonical") != "equation":
        raise ValueError("SFT result loss masking requires loss_mask=results and answer_format=equation")
    if len(dataset) != len(examples):
        raise ValueError("Native SFT examples and original string examples differ in count")

    def remask(example, index):
        return {"completion_mask": result_completion_mask(example, examples[index], tokenizer)}

    return dataset.map(remask, with_indices=True, load_from_cache_file=False, desc="Masking numeric result tokens")


def operand_completion_mask(example, raw_example, tokenizer):
    """Supervise existing LHS integer digits (including constants), FINAL digits and EOS."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Operand loss masking requires a fast tokenizer with character offsets")
    prompt, completion = raw_example["prompt"], raw_example["completion"]
    eos = tokenizer.eos_token
    if not eos or not completion.endswith(eos):
        raise ValueError("Operand loss masking requires the complete literal EOS target")
    body, text = completion[:-len(eos)], prompt + completion
    if eos in body:
        raise ValueError("Operand loss masking requires one completion EOS at the end")
    encoded = tokenizer(text=text, add_special_tokens=True, truncation=False, return_offsets_mapping=True)
    ids, original = example["input_ids"], example["completion_mask"]
    if encoded["input_ids"] != ids:
        raise ValueError("Operand loss-mask token IDs differ from native SFT preprocessing")
    if (len(original) != len(ids) or len(encoded["offset_mapping"]) != len(ids)
            or not ids or ids[-1] != tokenizer.eos_token_id or original[-1] != 1):
        raise ValueError("Native SFT completion mask or EOS alignment differs")
    spans = []
    for left in re.finditer(r"(?m)^([^=\r\n]+)=", body):
        spans.extend((len(prompt) + left.start(1) + match.start(),
                      len(prompt) + left.start(1) + match.end())
                     for match in re.finditer(r"(?<![\w.])[0-9]+(?![\w.])", left.group(1)))
    if not spans:
        raise ValueError("Operand loss masking found no actual numeric LHS operands")
    finals = list(re.finditer(r"(?im)^[ \t]*FINAL:[ \t]*[+-]?([0-9]{1,6})[ \t]*\r?$", body))
    if len(finals) != 1:
        raise ValueError("Operand loss masking requires one numeric FINAL target")
    spans.extend((len(prompt) + match.start(1), len(prompt) + match.end(1)) for match in finals)
    mask = []
    for start, end in encoded["offset_mapping"]:
        selected = any(start < right and end > left for left, right in spans)
        if selected and re.fullmatch(r"[0-9]+", text[start:end]) is None:
            raise ValueError("Operand token overlaps syntax or a sign")
        mask.append(int(selected))
    mask[-1] = 1
    if any(selected and not old for selected, old in zip(mask, original, strict=True)):
        raise ValueError("Operand loss mask overlaps the original prompt mask")
    return mask


def apply_sft_target_views(dataset, examples, tokenizer, sft):
    """Pair unchanged native sequences; only the second view's labels may differ."""
    if "target_views" not in sft:
        return dataset
    mode = sft["target_views"]
    if mode not in {"full_pair", "full_and_operands"} or sft.get("loss_mask", "full") != "full":
        raise ValueError("Paired SFT target views require full loss masking")
    if len(dataset) != len(examples):
        raise ValueError("Native SFT examples and paired target views differ in count")
    if mode == "full_and_operands" and sft.get("answer_format", "canonical") != "equation":
        raise ValueError("Operand target views require ordinary equation targets")
    paired = []
    for example, raw in zip(dataset, examples, strict=True):
        first, second = dict(example), dict(example)
        if mode == "full_and_operands":
            second["completion_mask"] = operand_completion_mask(example, raw, tokenizer)
        paired.extend((first, second))
    return Dataset.from_list(paired)


class FiniteSFTTrainer(SFTTrainer):
    def create_optimizer(self):
        result = super().create_optimizer()
        validate_optimizer(self.model, self.optimizer)
        return result

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        finite_tree(result[0] if return_outputs else result, "SFT loss")
        return result


class StopSFT(TrainerCallback):
    def __init__(self, root):
        self.root = root

    def on_step_end(self, args, state, control, model=None, **kwargs):
        finite_parameters(model)
        if (self.root / "STOP").exists():
            control.should_save = True
            control.should_training_stop = True
        return control


def sft_args(config, run_dir, bf16):
    """Native arguments; absent optional knobs retain the previous exact defaults."""
    s = config['sft']
    optional = {key: s[key] for key in ('weight_decay',) if key in s}
    return SFTConfig(output_dir=str(run_dir), num_train_epochs=s['epochs'],
        per_device_train_batch_size=s['batch_size'], gradient_accumulation_steps=s['accumulation_steps'],
        learning_rate=s['learning_rate'], warmup_ratio=0.03, lr_scheduler_type=s.get('lr_scheduler_type', 'linear'),
        max_length=s['max_length'], completion_only_loss=True, packing=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        bf16=bf16, fp16=not bf16, logging_steps=25, save_strategy='epoch', save_total_limit=2,
        report_to='none', seed=config['seed'], dataloader_num_workers=0, **optional)


def train_sft(root, config, run_dir, resume=False):
    config = validate(config)
    if config["kind"] != "sft":
        raise ValueError("SFT command requires an explicit SFT recipe")
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    rows = training_rows(root)
    if not torch.cuda.is_available():
        raise RuntimeError("SFT requires the local CUDA GPU")
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir / ".run.lock"):
        if not resume and any(p.name != ".run.lock" for p in run_dir.iterdir()):
            raise FileExistsError("SFT run exists; use a new run or --resume")
        if (run_dir / "STOP").exists():
            raise ValueError("Remove STOP before resuming")
        set_seed(config["seed"])
        model, tokenizer, bf16 = load_base(config)
        parent_sha = None
        if config.get("warm_start"):
            parent = (root / config["warm_start"]).resolve()
            if not parent.is_relative_to(root):
                raise ValueError("SFT warm start must be a Project 2 artifact")
            model, parent_sha = attach_warm_start(model, config, parent)
        else:
            model = attach_lora(model, config)
        base_digest = frozen_base_hash(model)
        inventory = parameter_inventory(model, config["lora"])
        s = config["sft"]
        traces = {}
        if "trace_file" in s:
            trace_path = (root / s["trace_file"]).resolve()
            if not trace_path.is_relative_to(root) or file_hash(trace_path) != s["trace_sha256"]:
                raise ValueError("Training trace provenance differs")
            traces = validated_traces(rows, trace_path,
                                      preserve_text=s.get("answer_format") in ("equation", "equation_units_first", "equation_padded"))
            if s.get("drop_untraced_hard"):
                rows = [r for r in rows if r["difficulty"] != "hard" or r["id"] in traces]
        fit_ids = {r["id"] for r in training_rows(root, config)}
        rows = [r for r in rows if r["id"] in fit_ids]
        traces = {key: value for key, value in traces.items() if key in fit_ids}
        args = sft_args(config, run_dir, bf16)
        env = environment()
        identity = {"config": config, "config_hash": config_hash(config), "source": source_identity(root),
                    "data": CSV_HASHES, "environment": env, "resolved_training_args": immutable_args(args),
                    "frozen_base_sha256": base_digest}
        if parent_sha:
            identity["warm_start_sha256"] = parent_sha
        if resume:
            if read_json(run_dir / "identity.json") != identity:
                raise ValueError("SFT resume identity differs")
        else:
            write_json(run_dir / "identity.json", identity)
            write_json(run_dir / "config.json", config)
            write_json(run_dir / "environment.json", {**env, "git": git_identity(root)})
            write_json(run_dir / "parameters.json", inventory)
            snapshot_sources(root, run_dir)
        examples = sft_examples(rows, tokenizer, config, traces)
        trainer = FiniteSFTTrainer(model=model, args=args, processing_class=tokenizer,
                     train_dataset=Dataset.from_list(examples),
                     callbacks=[StopSFT(run_dir)])
        trainer.train_dataset = apply_sft_loss_mask(trainer.train_dataset, examples, tokenizer, s)
        if "target_views" in s:
            trainer.train_dataset = apply_sft_target_views(trainer.train_dataset, examples, tokenizer, s)
        trainer.identity = identity
        # Prevent a silent loss-mask or truncation bug before the first update.
        for example in trainer.train_dataset:
            mask = example["completion_mask"]
            if not any(mask) or len(mask) != len(example["input_ids"]) or example["input_ids"][-1] != tokenizer.eos_token_id:
                raise ValueError("SFT completion was truncated or incorrectly masked")
        event(run_dir, "sft_resume" if resume else "sft_start", train_rows=len(rows))
        print(f"SFT: {len(rows)} official rows; {inventory['trainable_parameters']:,} trainable parameters", flush=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        status = "failed"
        try:
            trainer.train(resume_from_checkpoint=True if resume else None)
            if frozen_base_hash(model) != base_digest:
                raise ValueError("SFT modified frozen base weights")
            complete = trainer.state.epoch >= s["epochs"]
            status = "complete" if complete else "interrupted"
            if complete:
                export_adapter(trainer, tokenizer, config, run_dir, kind="sft", complete=True)
        finally:
            torch.cuda.synchronize()
            summary = {"experiment": config["experiment"], "status": status, "kind": "sft",
                "config_hash": config_hash(config), "git": read_json(run_dir / "environment.json")["git"],
                "seed": config["seed"], "software_versions": env["packages"], "gpu": env["gpu"],
                "trainable_parameters": inventory["trainable_parameters"], "step": trainer.state.global_step,
                "training_wall_seconds": time.monotonic() - started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "unique_training_questions_seen": len(rows) if trainer.state.epoch >= 1 else None,
                "training_data_coverage": len(rows)/1800 if trainer.state.epoch >= 1 else None,
                "validation": None, "self_generated_working_targets": len(traces),
                "reward_history": [], "zero_variance_group_fraction": None,
                "checkpoint_resume_history": "events.jsonl"}
            if "target_views" in s:
                summary.update(target_views=s["target_views"], prepared_target_views=len(trainer.train_dataset))
            write_json(run_dir / "history.json", trainer.state.log_history)
            write_json(run_dir / "summary.json", summary)
            register_run(root, run_dir, summary)
            event(run_dir, "sft_" + status, step=trainer.state.global_step)
        return summary
