"""Freeze a label-blind, balanced holdout within the unchanged official TRAIN set."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from grpo_project.data import CSV_HASHES, read_official
from grpo_project.utils import file_hash

FORMS = {
    "easy_add": ("easy", r"\d+\s*\+\s*\d+"),
    "easy_subtract": ("easy", r"\d+\s*-\s*\d+"),
    "medium_multiply": ("medium", r"\d+\s*\*\s*\d+"),
    "medium_precedence": ("medium", r"\d+\s*\+\s*\d+\s*\*\s*\d+"),
    "hard_mixed": ("hard", r"\d+\s*\*\s*\d+\s*-\s*\d+"),
    "hard_parenthesized": ("hard", r"\(\d+\s*-\s*\d+\)\s*\*\s*\d+"),
}


def shape_of(row):
    for name, (difficulty, pattern) in FORMS.items():
        if re.fullmatch(pattern, row["expression"].strip()):
            if row["difficulty"] != difficulty:
                raise ValueError("Expression form disagrees with official difficulty")
            return name
    raise ValueError("Unexpected official TRAIN expression form")


def build_manifest(rows, seed=841):
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if len({r["id"] for r in rows}) != len(rows) or len({r["expression"] for r in rows}) != len(rows):
        raise ValueError("Official TRAIN rows must have unique IDs and expressions")
    groups = {name: [] for name in FORMS}
    for row in rows:
        groups[shape_of(row)].append(row)
    counts = {name: len(group) for name, group in groups.items()}
    if counts != dict.fromkeys(FORMS, 300):
        raise ValueError("Expected exactly 300 official TRAIN rows per form")
    selected = set()
    for group in groups.values():
        ranked = sorted(group, key=lambda r: hashlib.sha256(
            f"{seed}\n{r['expression']}".encode("utf-8")).hexdigest())
        selected.update(row["id"] for row in ranked[:60])
    return {
        "schema": 1, "role": "training_holdout", "seed": seed,
        "train_sha256": CSV_HASHES["train.csv"],
        "selection": "Lowest SHA256(seed + newline + unchanged expression) per form; no labels or model scores",
        "population_counts": counts, "counts": dict.fromkeys(FORMS, 60),
        "fit_counts": dict.fromkeys(FORMS, 240),
        "ids": [row["id"] for row in sorted(rows, key=lambda r: r["id"]) if row["id"] in selected],
    }


def verify_manifest(rows, manifest):
    if manifest != build_manifest(rows, manifest.get("seed")):
        raise ValueError("Holdout manifest differs from its deterministic label-blind definition")
    return set(manifest["ids"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/train_holdout_v3.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = (root / args.output).resolve()
    if not output.is_relative_to(root):
        raise ValueError("Holdout manifest must stay within Project 2")
    manifest = build_manifest(read_official(root, "train"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"path": output.relative_to(root).as_posix(), "sha256": file_hash(output),
                      "holdout": len(manifest["ids"]), "fit": sum(manifest["fit_counts"].values()),
                      "counts": Counter(manifest["counts"])}))


if __name__ == "__main__":
    main()
