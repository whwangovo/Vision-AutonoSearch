#!/usr/bin/env bash
# Train Vision-AutonoSearch-9B with GRPO+ECCR on 4 x 8 GPUs.
# Before this script: export VAS_JUDGE_API_KEY on every node and only then start the Ray cluster
# (ray start --head on node 0, ray start --address=<head>:<port> on the others), so that Ray workers inherit
# the key from the raylet environment; it is never placed in the training config, which veRL prints.
# Then start the tool service (python -m vision_autonosearch.env.http, docs/tool_api.md).
#
#   RUN_DIR=runs/vas-9b-eccr MODEL=/models/vas-9b-sft TOOL_URL=http://tools:18997 \
#   JUDGE_URL=https://api.deepseek.com/v1 JUDGE_MODEL=deepseek-v4-flash \
#   bash scripts/train.sh [reward_mode]          # reward_mode: eccr (default) | grpo
set -euo pipefail
: "${RUN_DIR:?}" "${MODEL:?}" "${TOOL_URL:?}" "${JUDGE_URL:?}" "${JUDGE_MODEL:?}" "${VAS_JUDGE_API_KEY:?}"
MODE="${1:-eccr}"
# vLLM and FlashInfer compile kernels at start-up; the Ray nodes must have been started from a shell that
# sourced scripts/env.sh (docs/environment.md).
command -v ninja >/dev/null && command -v nvcc >/dev/null \
  || { echo "ninja or nvcc not on PATH: source scripts/env.sh before starting Ray" >&2; exit 1; }
curl -fsS "$TOOL_URL/health" >/dev/null || { echo "tool service at $TOOL_URL is not ready" >&2; exit 1; }
python -m vision_autonosearch.rl.main --config "$(dirname "$0")/../configs/vas_9b_32gpu.yaml" \
  vas.run_dir="$RUN_DIR" vas.environment.url="$TOOL_URL" vas.reward_mode="$MODE" \
  vas.judge.base_url="$JUDGE_URL" vas.judge.model="$JUDGE_MODEL" \
  actor_rollout_ref.model.path="$MODEL" trainer.experiment_name="vas-9b-$MODE" \
  ray_kwargs.ray_init.address=auto
