#!/usr/bin/env bash
set -euo pipefail
# Explicit user execution on an authorized GPU only. This script never provisions.
P="${P2_PYTHON:-python}"
"$P" scripts/verify_release.py --require-training
"$P" -m grpo_project prepare
"$P" -m grpo_project sft --config configs/C100_FULL1800_20261205_SFT.json --run-dir runs/C100_FULL1800_20261205_SFT
"$P" -m grpo_project sft --config configs/C100_FULL1800_20261205_CONT.json --run-dir runs/C100_FULL1800_20261205_CONT
"$P" -m grpo_project train --config configs/C100_FULL1800_20261205_GRPO.json --run-dir runs/C100_FULL1800_20261205_GRPO --stop-after-step 5
"$P" -m grpo_project verify-checkpoint --run-dir runs/C100_FULL1800_20261205_GRPO
"$P" -m grpo_project train --config configs/C100_FULL1800_20261205_GRPO.json --run-dir runs/C100_FULL1800_20261205_GRPO --resume
"$P" -m grpo_project evaluate --config configs/C100_FULL1800_20261205_GRPO.json --adapter runs/C100_FULL1800_20261205_GRPO/adapter --run-dir evaluations/FINAL_GRPO_ONCE
