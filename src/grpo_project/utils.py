"""Local I/O and process reliability, adapted from Project 1 src/utils.py.

See docs/REFERENCES.md. No runtime dependency on the previous repository.
"""
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Same-filesystem atomic replacement; unique temporary path, flushed to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def run_lock(path):
    """Nonblocking OS lock, released even after process termination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Run directory already has a writer") from exc
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Run directory already has a writer") from exc
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def finite_tree(value, label="state"):
    """Reject non-finite numeric state, including nested Torch tensors."""
    if isinstance(value, dict):
        for key, child in value.items():
            finite_tree(child, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite_tree(child, label)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite {label}")
    elif hasattr(value, "is_floating_point") and value.is_floating_point():
        import torch
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Non-finite {label}")


def tree_hashes(root, patterns=("*.py",)):
    root = Path(root)
    paths = {p for pattern in patterns for p in root.rglob(pattern) if p.is_file()}
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(paths)}


def git_identity(root):
    def git(*args):
        r = subprocess.run(["git", "--no-optional-locks", *args], cwd=root,
                           capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else None
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain=v1")}


PACKAGES = ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "numpy",
            "tokenizers", "safetensors", "huggingface-hub")


def environment():
    from importlib.metadata import distributions
    import torch
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cuda = torch.cuda.is_available()
    driver = None
    if cuda:
        try:
            query = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                   capture_output=True, text=True, check=True, timeout=10)
            driver = sorted(set(query.stdout.strip().splitlines()))
        except (OSError, subprocess.SubprocessError):
            pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "installed_packages": {d.metadata["Name"]: d.version for d in distributions()},
            "nvidia_driver_versions": driver,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else None,
            "gpu_capability": list(torch.cuda.get_device_capability(0)) if cuda else None,
            "backend": {"cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "cudnn_deterministic": torch.backends.cudnn.deterministic,
                        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                        "matmul_precision": torch.get_float32_matmul_precision()}}


def rng_state():
    import random
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    import random
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA RNG checkpoint cannot resume on CPU")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
