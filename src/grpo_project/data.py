"""Official material verification and role-specific data access. Never solve expressions."""
import csv
import io
import zipfile
from collections import Counter
from pathlib import Path

from .utils import file_hash, read_json, write_json

ARCHIVES = {
    "project2.pdf": "eac511daffc8c92007eea436755dd4dbfd2e111cdb82708dab3572b041b5fbb4",
    "project2_data.zip": "e2d30cc7a979b9694e21992b5c65258e43a153f57354e27b3ed5c0ec91e9f666",
    "project2_starterkit.zip": "232e03933cdfb3ea6aa56d561d6e0fbef1d7e991a8db72f8e132791e349944d3",
}
CSV_HASHES = {
    "train.csv": "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6",
    "validation.csv": "0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731",
    "test.csv": "f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896",
    "sample_submission.csv": "8ed3e0255c3d571a26ee80f5bae8130816a1700147b72400639697ecf9c478e8",
}
COUNTS = {"train": 1800, "validation": 300, "test": 600, "sample_submission": 600}


def prepare(root):
    """Extract verified bytes only. Never overwrite a changed reference file."""
    root = Path(root)
    for name, digest in ARCHIVES.items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Official artifact hash mismatch: {name}")
    import hashlib
    manifest = {"archives": ARCHIVES, "starter": {}, "data": CSV_HASHES}
    with zipfile.ZipFile(root / "project2_starterkit.zip") as starter:
        for info in starter.infolist():
            name = info.filename
            if Path(name).name != name or info.is_dir():
                raise ValueError("Unexpected archive entry")
            content = starter.read(name)
            manifest["starter"][name] = hashlib.sha256(content).hexdigest()
            _preserve(root / "official" / "starter" / name, content)
    with zipfile.ZipFile(root / "project2_data.zip") as data:
        if set(data.namelist()) != set(CSV_HASHES):
            raise ValueError("Unexpected official data members")
        for name, digest in CSV_HASHES.items():
            content = data.read(name)
            if hashlib.sha256(content).hexdigest() != digest or digest != manifest["starter"][name]:
                raise ValueError("Dataset/starter mismatch")
            _preserve(root / "data" / "official" / name, content)
    write_json(root / "official" / "manifest.json", manifest)
    return audit(root)


def _preserve(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to replace modified reference: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def read_official(root, role):
    if role not in COUNTS:
        raise ValueError("Unknown data role")
    name = role + ".csv"
    path = Path(root) / "data" / "official" / name
    if file_hash(path) != CSV_HASHES[name]:
        raise ValueError(f"Official {role} bytes differ; do not substitute or rename splits")
    rows = list(csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8-sig"))))
    columns = (["id", "answer"] if role == "sample_submission" else
               ["id", "expression", "difficulty"] + ([] if role == "test" else ["answer"]))
    if len(rows) != COUNTS[role] or any(list(row) != columns or None in row.values() for row in rows):
        raise ValueError("Official CSV schema/count mismatch")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    return rows


def _heldout_ids(root, config, rows):
    if config is not None and not isinstance(config, dict):
        raise TypeError("Training accepts a recipe, never a validation/test split or dataset path")
    holdout = (config or {}).get("train_holdout")
    if not holdout:
        return set()
    root = Path(root).resolve()
    path = (root / holdout["path"]).resolve()
    if not path.is_relative_to(root) or file_hash(path) != holdout["sha256"]:
        raise ValueError("Training holdout manifest integrity differs")
    ids = read_json(path)["ids"]
    if (not ids or len(ids) != len(set(ids)) or not set(ids) < {r["id"] for r in rows}):
        raise ValueError("Holdout must be unique IDs strictly within official TRAIN")
    return set(ids)


def training_rows(root, config=None):
    """Deliberately no user-supplied dataset path or split argument."""
    rows = read_official(root, "train")
    excluded = _heldout_ids(root, config, rows)
    rows = [r for r in rows if r["id"] not in excluded]
    selection = (config or {}).get("train_selection")
    if selection:
        root = Path(root).resolve()
        path = (root / selection["path"]).resolve()
        if not path.is_relative_to(root) or file_hash(path) != selection["sha256"]:
            raise ValueError("Training selection manifest integrity differs")
        ids = read_json(path)["ids"]
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= {r["id"] for r in rows}:
            raise ValueError("Training selection must be unique eligible TRAIN IDs; no probe/validation/test rows")
        rows = [r for r in rows if r["id"] in set(ids)]
    curriculum = (config or {}).get("curriculum")
    if curriculum:
        rows = [r for r in rows if r["difficulty"] in curriculum["difficulties"]]
        if curriculum["mixed_only"]:
            rows = [r for r in rows if "(" not in r["expression"] and "*" in r["expression"]
                    and ("+" in r["expression"] or "-" in r["expression"])]
    return rows


def heldout_training_rows(root, config):
    rows = read_official(root, "train")
    ids = _heldout_ids(root, config, rows)
    if not ids:
        raise ValueError("An explicit training holdout is required")
    return [r for r in rows if r["id"] in ids]


def grpo_dataset_rows(root, config):
    rows = training_rows(root, config)
    repeat = config.get("curriculum", {}).get("hard_mixed_repeats", 1)
    return [r for r in rows for _ in range(repeat if r["difficulty"] == "hard"
            and "(" not in r["expression"] else 1)]


def inference_rows(root, role):
    if role not in {"validation", "test"}:
        raise ValueError("Inference role must be validation or test")
    return read_official(root, role)


def audit(root):
    root = Path(root)
    manifest = read_json(root / "official" / "manifest.json")
    if manifest["archives"] != ARCHIVES or manifest["data"] != CSV_HASHES:
        raise ValueError("Official manifest differs")
    for name, digest in manifest["starter"].items():
        if Path(name).name != name or file_hash(root / "official" / "starter" / name) != digest:
            raise ValueError(f"Starter reference changed: {name}")
    splits = {role: read_official(root, role) for role in COUNTS}
    for i, role in enumerate(("train", "validation", "test")):
        rows = splits[role]
        if len({r["expression"] for r in rows}) != len(rows):
            raise ValueError("Duplicate expressions")
        if Counter(r["difficulty"] for r in rows) != dict.fromkeys(("easy", "medium", "hard"), len(rows) // 3):
            raise ValueError("Difficulty balance differs")
        for other in ("train", "validation", "test")[i+1:]:
            for column in ("id", "expression"):
                if {r[column] for r in rows} & {r[column] for r in splits[other]}:
                    raise ValueError("Split leakage")
    if [r["id"] for r in splits["test"]] != [r["id"] for r in splits["sample_submission"]]:
        raise ValueError("Sample/test ID order differs")
    return {"valid": True, "rows": {role: len(rows) for role, rows in splits.items()},
            "data_hashes": CSV_HASHES, "starter_files_verified": len(manifest["starter"])}
