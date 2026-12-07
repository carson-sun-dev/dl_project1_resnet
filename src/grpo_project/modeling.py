"""Official base loading and plain LoRA construction, matching baseline.py."""
from .config import MODEL, check_dependencies
from .compliance import parameter_inventory


def load_base(config):
    check_dependencies()
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Model execution requires one CUDA GPU; use audit/budget/tests locally")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES; distributed training is unsupported")
    bf16 = torch.cuda.get_device_capability()[0] >= 8 and config.get("precision", "auto") != "float16"
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, revision=config["revision"], padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=config["revision"],
                                               torch_dtype=dtype, attn_implementation="sdpa").to("cuda")
    if model.config._commit_hash != config["revision"]:
        raise ValueError("Loaded model revision differs")
    return model, tok, bf16


def attach_lora(model, config):
    from peft import LoraConfig, get_peft_model
    lora = config["lora"]
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=lora["rank"],
                          lora_alpha=lora["alpha"], target_modules=lora["targets"],
                          rank_pattern=lora.get("rank_pattern", {}), alpha_pattern=lora.get("alpha_pattern", {}),
                          lora_dropout=0.0, bias="none"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    parameter_inventory(model, lora)
    return model


def attach_warm_start(model, config, parent):
    from pathlib import Path
    from peft import PeftModel
    from .utils import file_hash, read_json
    parent = Path(parent)
    artifact = read_json(parent / "artifact.json")
    if not artifact["complete"] or artifact["kind"] not in {"sft", "grpo"}:
        raise ValueError("Warm start must be a completed team-trained adapter")
    for field in ("model", "revision"):
        if artifact["config"][field] != config[field]:
            raise ValueError("Warm-start base/revision/LoRA differs")
    digest = file_hash(parent / "adapter_model.safetensors")
    if digest != artifact["adapter_sha256"]:
        raise ValueError("Warm-start adapter integrity failure")
    if config.get("warm_start_expand"):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        from .rank_expansion import expand_state, validate_expansion
        validate_expansion(artifact["config"]["lora"], config["lora"])
        model = attach_lora(model, config)
        expanded = expand_state(get_peft_model_state_dict(model), load_file(str(parent / "adapter_model.safetensors")))
        result = set_peft_model_state_dict(model, expanded)
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise ValueError("Expanded adapter was not fully loaded")
    else:
        if artifact["config"]["lora"] != config["lora"]:
            raise ValueError("Warm-start LoRA differs; expansion must be explicit")
        model = PeftModel.from_pretrained(model, str(parent), is_trainable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    parameter_inventory(model, config["lora"])
    return model, digest
