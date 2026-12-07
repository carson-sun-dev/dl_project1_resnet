"""One expression-only greedy completion per question; no answer computation."""
from pathlib import Path

from .config import config_hash, validate
from .compliance import parameter_inventory
from .reward import INVALID, parse_answer
from .prompting import prompt_messages
from .utils import file_hash, read_json


def load_adapter(model, config, adapter, allow_inference_variant=False):
    from peft import PeftModel
    adapter = Path(adapter)
    artifact = read_json(adapter / "artifact.json")
    compatible = artifact["config_hash"] == config_hash(config)
    if allow_inference_variant:
        compatible = all(artifact["config"][k] == config[k] for k in ("model", "revision", "lora"))
    if (not compatible or not artifact["complete"]
            or artifact["adapter_sha256"] != file_hash(adapter / "adapter_model.safetensors")):
        raise ValueError("Adapter provenance/config/integrity mismatch or incomplete training")
    peft_config = read_json(adapter / "adapter_config.json")
    lora = config["lora"]
    if (peft_config["peft_type"] != "LORA" or peft_config["r"] != lora["rank"]
            or peft_config["lora_alpha"] != lora["alpha"]
            or set(peft_config["target_modules"]) != set(lora["targets"])
            or peft_config["bias"] != "none" or peft_config.get("modules_to_save")
            or peft_config.get("use_dora") or peft_config.get("use_rslora")
            or peft_config.get("rank_pattern", {}) != lora.get("rank_pattern", {})
            or peft_config.get("alpha_pattern", {}) != lora.get("alpha_pattern", {})):
        raise ValueError("Unsupported adapter configuration")
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.requires_grad_(False)
    parameter_inventory(model, lora, training=False)
    return model


def generate_rows(model, tokenizer, rows, config):
    """Also supports fresh hidden question IDs. Labels/difficulty never enter prompts."""
    import torch
    config = validate(config)
    policy = config["inference"]
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = True
    predictions, traces = [], []
    ids_seen = set()
    for row in rows:
        if not row.get("id") or row["id"] in ids_seen or not isinstance(row.get("expression"), str):
            raise ValueError("Question IDs must be unique and expressions must be strings")
        ids_seen.add(row["id"])
    for start in range(0, len(rows), policy["batch_size"]):
        batch = rows[start:start+policy["batch_size"]]
        prompts = [tokenizer.apply_chat_template(prompt_messages(row["expression"], config), tokenize=False,
                                                  add_generation_prompt=True) for row in batch]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=policy["max_new_tokens"],
                                       do_sample=False, num_beams=1, num_return_sequences=1,
                                       pad_token_id=tokenizer.pad_token_id, use_cache=True)
        if generated.shape[0] != len(batch):
            raise ValueError("Generation returned multiple or missing completions")
        completions = generated[:, inputs["input_ids"].shape[1]:]
        if completions.shape[1] > policy["max_new_tokens"]:
            raise ValueError("Generation exceeded token cap")
        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        for row, text, token_ids in zip(batch, texts, completions.tolist()):
            if tokenizer.eos_token_id in token_ids:
                token_ids = token_ids[:token_ids.index(tokenizer.eos_token_id)+1]
            prediction = parse_answer(text)
            predictions.append({"id": row["id"], "answer": prediction})
            traces.append({"id": row["id"], "completion": text, "prediction": prediction,
                           "valid": prediction != INVALID, "token_ids": token_ids,
                           "new_tokens": len(token_ids), "at_token_cap": len(token_ids) >= policy["max_new_tokens"]})
    return predictions, traces


def predict_file(config, adapter, input_path, output_dir):
    """Portable exact inference on fresh questions; requires no competition labels."""
    import csv
    from .evaluate import save_predictions
    from .modeling import load_base
    with Path(input_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (not reader.fieldnames or not {"id", "expression"} <= set(reader.fieldnames)
                or not set(reader.fieldnames) <= {"id", "expression", "difficulty"}):
            raise ValueError("Fresh question CSV must contain id,expression and optional ignored difficulty")
        rows = [{"id": r["id"], "expression": r["expression"]} for r in reader]
    if Path(output_dir).exists():
        raise FileExistsError("Inference output already exists")
    model, tokenizer, _ = load_base(config)
    model = load_adapter(model, config, adapter)
    predictions, traces = generate_rows(model, tokenizer, rows, config)
    return save_predictions(output_dir, predictions, traces, {
        "config_hash": config_hash(config), "config": config, "single_greedy_completion": True,
        "adapter_sha256": file_hash(Path(adapter) / "adapter_model.safetensors"),
        "input_sha256": file_hash(input_path), "base_generation_config": model.generation_config.to_dict()})
