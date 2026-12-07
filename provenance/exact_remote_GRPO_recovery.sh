#!/usr/bin/env bash
set -euo pipefail
STAGE=/workspace/dl_project2_grpo/research_handoff_100/refit_staging
ROOT="$STAGE/execution_fulltrain"
mkdir "$STAGE/execution_logs_grpo"
exec > "$STAGE/execution_logs_grpo/pipeline.log" 2>&1
trap 'printf "%s\n" "$?" > "$STAGE/execution_logs_grpo/pipeline.exit"' EXIT
exec 9>/workspace/dl_project2_grpo/artifacts/research_gpu.lock
flock -w 30 9
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/workspace/dl_project2_grpo/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/src"
P=/opt/p2_venv/bin/python
cd "$ROOT"
python3 /workspace/dl_project2_grpo/artifacts/refit_session_guard.py
"$P" -u -m grpo_project train --config configs/C100_FULL1800_20261205_GRPO.json --run-dir runs/C100_FULL1800_20261205_GRPO --stop-after-step 5
"$P" -m grpo_project verify-checkpoint --run-dir runs/C100_FULL1800_20261205_GRPO
"$P" -u -m grpo_project train --config configs/C100_FULL1800_20261205_GRPO.json --run-dir runs/C100_FULL1800_20261205_GRPO --resume
python3 /workspace/dl_project2_grpo/artifacts/refit_session_guard.py
"$P" -u -m grpo_project evaluate --config configs/C100_FULL1800_20261205_GRPO.json --adapter runs/C100_FULL1800_20261205_GRPO/adapter --run-dir evaluations/FINAL_GRPO_ONCE
