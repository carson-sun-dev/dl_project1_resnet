#!/usr/bin/env bash
# PREPARED ONLY. Requires a newly authorized GPU session and live shutdown guard.
set -euo pipefail
STAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${P2_PROJECT_ROOT:?existing project workspace required}"
: "${P2_PYTHON:?explicit authorized Project2 interpreter required}"
: "${P2_SESSION_GUARD:?fresh authenticated budget/shutdown guard required}"
ROOT="$STAGE/execution_fulltrain"
test ! -e "$ROOT"
test ! -e "$STAGE/collection_once"
exec 9>"$P2_PROJECT_ROOT/artifacts/research_gpu.lock"
flock -w 30 9
"$P2_PYTHON" "$P2_SESSION_GUARD"
export HF_HOME="$P2_PROJECT_ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir "$STAGE/execution_logs_recovery"
exec > "$STAGE/execution_logs_recovery/pipeline.log" 2>&1
trap 'printf "%s\n" "$?" > "$STAGE/execution_logs_recovery/pipeline.exit"' EXIT
"$P2_PYTHON" -u "$STAGE/collect_missing_59_runtime.py" --project-root "$P2_PROJECT_ROOT" --adapter "$P2_PROJECT_ROOT/runs/E161_remote/adapter" --output "$STAGE/collection_once"
"$P2_PYTHON" "$P2_SESSION_GUARD"
"$P2_PYTHON" "$STAGE/../materialize_refit_configs.py" --audit-root "$STAGE/audit_sources" --corpus "$STAGE/collection_once/refined_targets.jsonl" --out "$ROOT"
cp -a "$STAGE/audit_sources/backup49/runs/E161_remote/source/." "$ROOT/"
cp "$P2_PROJECT_ROOT/data/official/validation.csv" "$ROOT/data/official/validation.csv"
export PYTHONPATH="$ROOT/src"
cd "$ROOT"
"$P2_PYTHON" -u -m grpo_project sft --config configs/C100_FULL1800_20261205_SFT.json --run-dir runs/C100_FULL1800_20261205_SFT
"$P2_PYTHON" "$P2_SESSION_GUARD"
"$P2_PYTHON" -u -m grpo_project sft --config configs/C100_FULL1800_20261205_CONT.json --run-dir runs/C100_FULL1800_20261205_CONT
"$P2_PYTHON" "$P2_SESSION_GUARD"
"$P2_PYTHON" -u -m grpo_project train --config configs/C100_FULL1800_20261205_GRPO.json --run-dir runs/C100_FULL1800_20261205_GRPO --stop-after-step 5
"$P2_PYTHON" -m grpo_project verify-checkpoint --run-dir runs/C100_FULL1800_20261205_GRPO
"$P2_PYTHON" -u -m grpo_project train --config configs/C100_FULL1800_20261205_GRPO.json --run-dir runs/C100_FULL1800_20261205_GRPO --resume
"$P2_PYTHON" "$P2_SESSION_GUARD"
"$P2_PYTHON" -u -m grpo_project evaluate --config configs/C100_FULL1800_20261205_GRPO.json --adapter runs/C100_FULL1800_20261205_GRPO/adapter --run-dir evaluations/FINAL_GRPO_ONCE
# Agent must download/hash-verify important results and invoke authenticated podStop.
# No TEST generation, old v3/v4 evaluation, extra model selection, or further jobs.
