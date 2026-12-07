"""Committed multi-file checkpoint transactions and strict recovery validation."""
import os
import shutil
import uuid
from pathlib import Path

from .utils import file_hash, finite_tree, read_json, write_json

REQUIRED = {"adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt",
            "rng_state.pth", "trainer_state.json", "recovery.pt"}


def check_precision(policy, scaler_present):
    if policy not in ({"dtype": "bfloat16", "scaler": False}, {"dtype": "float16", "scaler": True}):
        raise ValueError("Unsupported recovery precision policy")
    if policy["scaler"] != scaler_present:
        raise ValueError("Precision/AMP scaler state mismatch")


def safe_checkpoint_path(run_dir, name):
    import re
    if not isinstance(name, str) or not re.fullmatch(r"checkpoint-[0-9]+", name):
        raise ValueError("Invalid checkpoint name")
    root = Path(run_dir).resolve()
    path = root / name
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("Checkpoint escapes run directory")
    return path


def verify_checkpoint(path, identity=None, load_tensors=True):
    path = Path(path)
    manifest = read_json(path / "COMMITTED.json")
    if manifest.get("schema") != 1 or (identity is not None and manifest["identity"] != identity):
        raise ValueError("Resume source/config/data/environment/precision identity differs")
    names = {p.name for p in path.iterdir() if p.is_file() and p.name != "COMMITTED.json"}
    if names != set(manifest["files"]) or not REQUIRED <= names:
        raise ValueError("Incomplete checkpoint file set")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or file_hash(path / name) != digest:
            raise ValueError(f"Checkpoint integrity failure: {name}")
    check_precision(manifest["identity"]["precision"], "scaler.pt" in names)
    state = read_json(path / "trainer_state.json")
    if state["global_step"] != manifest["step"] or manifest["step"] <= 0:
        raise ValueError("Checkpoint step mismatch")
    if load_tensors:
        import torch
        from safetensors.torch import load_file
        finite_tree(load_file(str(path / "adapter_model.safetensors")), "adapter")
        # Only trusted locally-created/team recovery files; RNG/optimizer are not deployment files.
        recovery = torch.load(path / "recovery.pt", map_location="cpu", weights_only=False)
        if recovery["identity"] != manifest["identity"] or recovery["step"] != manifest["step"]:
            raise ValueError("Recovery metadata mismatch")
        accumulation = manifest["identity"]["config"]["training"]["gradient_accumulation_steps"]
        if recovery["microstep"] != recovery["step"] * accumulation or recovery["microstep"] % accumulation:
            raise ValueError("Checkpoint is not at a consumed rollout/optimizer boundary")
        for name in ("optimizer.pt", "scheduler.pt"):
            finite_tree(torch.load(path / name, map_location="cpu", weights_only=True), name)
        scheduler = torch.load(path / "scheduler.pt", map_location="cpu", weights_only=True)
        if scheduler["last_epoch"] != manifest["step"] - recovery["tracker"]["skipped_amp_updates"]:
            raise ValueError("Optimizer/scheduler update count mismatch")
        if "scaler.pt" in names:
            scaler = torch.load(path / "scaler.pt", map_location="cpu", weights_only=True)
            finite_tree(scaler, "scaler")
            if not scaler or scaler.get("scale", 0) <= 0:
                raise ValueError("Invalid FP16 scaler state")
        finite_tree(recovery, "recovery")
    return manifest


def commit_checkpoint(staged, run_dir, step, identity):
    """Publish once. A killed write leaves the previous latest pointer intact."""
    staged, root = Path(staged), Path(run_dir)
    destination = safe_checkpoint_path(root, f"checkpoint-{step}")
    if destination.exists():
        raise FileExistsError("Committed checkpoints are immutable")
    files = {p.name: file_hash(p) for p in staged.iterdir() if p.is_file()}
    write_json(staged / "COMMITTED.json", {"schema": 1, "step": step, "identity": identity, "files": files})
    verify_checkpoint(staged, identity)
    os.replace(staged, destination)
    write_json(root / "latest.json", {"checkpoint": destination.name, "step": step,
                                      "manifest_sha256": file_hash(destination / "COMMITTED.json")})
    return destination


def latest_checkpoint(run_dir, identity):
    root = Path(run_dir)
    pointer = read_json(root / "latest.json")
    path = safe_checkpoint_path(root, pointer["checkpoint"])
    if file_hash(path / "COMMITTED.json") != pointer["manifest_sha256"]:
        raise ValueError("Latest checkpoint manifest changed")
    manifest = verify_checkpoint(path, identity)
    if pointer["step"] != manifest["step"]:
        raise ValueError("Latest pointer step differs")
    return path


def new_staging_root(run_dir):
    root = Path(run_dir) / (".staging-" + uuid.uuid4().hex)
    root.mkdir()
    return root


def remove_empty_staging(root):
    # Caller only passes a newly created workspace staging directory.
    if not any(Path(root).iterdir()):
        Path(root).rmdir()


def snapshot_sources(project_root, run_dir):
    project_root, target = Path(project_root), Path(run_dir) / "source"
    if target.exists():
        return
    for source in [*sorted((project_root / "src" / "grpo_project").glob("*.py")),
                   project_root / "requirements.txt", project_root / "requirements-lock.txt",
                   project_root / "pyproject.toml"]:
        relative = source.relative_to(project_root)
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target / relative)
