"""Self-generated training traces, accepted only against provided training labels.

No new questions, external teacher, solver, validation questions or test answers.
This is a training-data operation; its multiple samples are never submission inference.
"""
import time
from pathlib import Path

import torch
from transformers import set_seed

from .config import validate
from .data import CSV_HASHES, training_rows
from .modeling import load_base
from .prompting import prompt_messages
from .reward import parse_answer
from .tracking import append_jsonl
from .utils import file_hash, write_json


def mine(root, config, output, group_size=4, limit=None, offset=0, adapter=None,
         difficulties=("hard",), mixed_only=False, batch_size=2, assistant_prefix="", min_equations=1):
    config = validate(config)
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Use a new training trace file")
    if not set(difficulties) <= {"easy", "medium", "hard"} or batch_size < 1:
        raise ValueError("Invalid training mining scope or batch size")
    rows = [r for r in training_rows(root, config) if r["difficulty"] in difficulties]
    if mixed_only:
        rows = [r for r in rows if "(" not in r["expression"] and "*" in r["expression"]
                and ("+" in r["expression"] or "-" in r["expression"])]
    if offset < 0:
        raise ValueError("Training mining offset must be nonnegative")
    rows = rows[offset:]
    if limit is not None and limit <= 0:
        raise ValueError("Training mining limit must be positive")
    if limit:
        rows = rows[:limit]
    if group_size < 2:
        raise ValueError("Need multiple training samples")
    set_seed(config["seed"] + offset)
    model, tokenizer, _ = load_base(config)
    if adapter:
        from .predict import load_adapter
        model = load_adapter(model, config, adapter, allow_inference_variant=True)
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = True
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    accepted, correct_samples, invalid, samples, tokens = 0, 0, 0, 0, 0
    torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(rows), batch_size):
        if output.with_suffix(".STOP").exists():
            break
        batch = rows[start:start+batch_size]
        prompts = [tokenizer.apply_chat_template(prompt_messages(r["expression"], config),
                   tokenize=False, add_generation_prompt=True) + assistant_prefix for r in batch]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=True, temperature=0.9, top_p=1.0, top_k=None,
                        num_beams=1, num_return_sequences=group_size, max_new_tokens=96,
                        pad_token_id=tokenizer.pad_token_id, use_cache=True)
        outputs = generated[:, inputs["input_ids"].shape[1]:].tolist()
        texts = [assistant_prefix + text for text in tokenizer.batch_decode(outputs, skip_special_tokens=True)]
        for index, row in enumerate(batch):
            candidates = texts[index*group_size:(index+1)*group_size]
            correct = [t for t in candidates if parse_answer(t) == int(row["answer"])]
            # Prefer a concise successful working trace; a bare answer teaches no reasoning.
            working = [t for t in correct if len(t.strip().splitlines()) > 1 and t.count("=") >= min_equations]
            selected = min(working, key=len) if working else None
            accepted += selected is not None
            correct_samples += len(correct)
            invalid += sum(parse_answer(t) == -999999 for t in candidates)
            samples += len(candidates)
            append_jsonl(output, {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                         "completions": candidates, "selected": selected})
        tokens += sum(t.index(tokenizer.eos_token_id)+1 if tokenizer.eos_token_id in t else len(t) for t in outputs)
        if (start+len(batch)) % 40 == 0 or start+len(batch) == len(rows):
            print(f"Mined {start+len(batch)}/{len(rows)} training questions; accepted working traces: {accepted}",
                  flush=True)
    torch.cuda.synchronize()
    manifest = {"config": config, "seed": config["seed"] + offset, "offset": offset, "data": CSV_HASHES,
                "training_questions": samples//group_size, "requested_questions": len(rows),
                "status": "complete" if samples//group_size == len(rows) else "stopped",
                "accepted_working_questions": accepted, "assistant_prefix": assistant_prefix,
                "min_equations": min_equations,
                "samples": samples, "correct_samples": correct_samples, "invalid_samples": invalid,
                "group_size": group_size, "temperature": 0.9, "max_new_tokens": 96,
                "difficulties": list(difficulties), "mixed_only": mixed_only, "batch_size": batch_size,
                "adapter_sha256": file_hash(Path(adapter)/"adapter_model.safetensors") if adapter else None,
                "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
                "generated_tokens": tokens, "seconds": time.monotonic()-started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                "traces_sha256": file_hash(output)}
    write_json(output.with_suffix(".manifest.json"), manifest)
    return manifest
