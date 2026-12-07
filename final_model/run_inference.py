"""Exact frozen inference entry point: one greedy model completion per input row."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference_source"))

from grpo_project.config import load  # noqa: E402
from grpo_project.predict import predict_file  # noqa: E402
from transformers import set_seed  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Unlabeled CSV: id,expression[,difficulty]")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    config = load(ROOT / "experiment_config.json")
    set_seed(config["seed"])
    metadata = predict_file(config, ROOT, args.input, args.output)
    print(json.dumps(metadata, indent=2), flush=True)
