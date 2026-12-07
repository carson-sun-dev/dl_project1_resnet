"""Preserve an owned LoRA update while adding native PEFT capacity; no base merge."""

from .config import rank_for, alpha_for


def validate_expansion(old, new):
    if not set(old["targets"]) <= set(new["targets"]) or old["dropout"] != new["dropout"]:
        raise ValueError("Expansion cannot remove targets or change dropout")
    increased = False
    for layer in range(24):
        for target in old["targets"]:
            before, after = rank_for(old, target, layer), rank_for(new, target, layer)
            if (after < before
                    or alpha_for(new, target, layer) / after != alpha_for(old, target, layer) / before):
                raise ValueError("Expansion must preserve old ranks and alpha/r scaling")
            increased = increased or after > before
    if set(old["targets"]) == set(new["targets"]) and not increased:
        raise ValueError("No new adapter capacity requested")


def expand_state(initialized, parent):
    if not set(parent) <= set(initialized):
        raise ValueError("Expansion cannot drop parent adapter weights")
    expanded = {}
    for name, initial in initialized.items():
        value = initial.clone()
        if ".lora_B." in name:
            value.zero_()
        elif ".lora_A." not in name:
            raise ValueError("Only ordinary LoRA A/B matrices can be expanded")
        if name in parent:
            old = parent[name].to(device=value.device, dtype=value.dtype)
            if ".lora_A." in name:
                if value.shape[1] != old.shape[1] or value.shape[0] < old.shape[0]:
                    raise ValueError("Incompatible LoRA A expansion")
                value[:old.shape[0]].copy_(old)
            else:
                if value.shape[0] != old.shape[0] or value.shape[1] < old.shape[1]:
                    raise ValueError("Incompatible LoRA B expansion")
                value[:, :old.shape[1]].copy_(old)
        expanded[name] = value
    return expanded
