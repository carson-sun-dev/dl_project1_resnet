"""Tensor-level LoRA and frozen-base checks; no problem-solving code."""
import hashlib
import re

from .config import budget, rank_for


def parameter_inventory(model, lora, training=True):
    """Validate exact adapter shapes/placement as well as total trainable count."""
    expected, inventory, trainable, adapter_count = set(), {}, 0, 0
    for layer in range(24):
        for target in lora["targets"]:
            expected.add((layer, target, "A"))
            expected.add((layer, target, "B"))
    found = set()
    from .config import DIMS
    for name, p in model.named_parameters():
        match = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.default\.weight$", name)
        if match:
            layer, target, matrix = int(match[1]), match[2], match[3]
            if (layer, target, matrix) not in expected:
                raise ValueError(f"Unexpected adapter tensor {name}")
            inp, out = DIMS[target]
            rank = rank_for(lora, target, layer)
            shape = (rank, inp) if matrix == "A" else (out, rank)
            if tuple(p.shape) != shape or p.requires_grad != training:
                raise ValueError(f"Adapter shape/trainability mismatch: {name}")
            found.add((layer, target, matrix))
            adapter_count += p.numel()
        elif "lora_" in name or p.requires_grad:
            raise ValueError(f"Non-LoRA trainable or unsupported adapter tensor: {name}")
        if p.requires_grad:
            trainable += p.numel()
        inventory[name] = {"shape": list(p.shape), "dtype": str(p.dtype), "trainable": p.requires_grad}
    if found != expected or adapter_count != budget(lora) or trainable > 1_000_000:
        raise ValueError("Incomplete adapter placement or trainable parameter cap violation")
    return {"trainable_parameters": trainable, "adapter_parameters": adapter_count, "tensors": inventory}


def frozen_base_hash(model):
    """Full base tensor digest. Only used at run/checkpoint boundaries, not every step."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if "lora_" in name:
            continue
        if p.requires_grad:
            raise ValueError(f"Base weight unfrozen: {name}")
        h.update(name.encode())
        h.update(str((tuple(p.shape), p.dtype)).encode())
        # uint8 view supports BF16 without a NumPy BF16 conversion.
        import torch
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def validate_optimizer(model, optimizer):
    intended = {id(p) for p in model.parameters() if p.requires_grad}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if not intended or set(actual) != intended or len(actual) != len(set(actual)):
        raise ValueError("Optimizer must contain each trainable LoRA parameter exactly once")


def finite_parameters(model, gradients=False):
    from .utils import finite_tree
    for name, p in model.named_parameters():
        if p.requires_grad:
            value = p.grad if gradients else p.data
            if value is not None:
                finite_tree(value, ("gradient " if gradients else "parameter ") + name)
