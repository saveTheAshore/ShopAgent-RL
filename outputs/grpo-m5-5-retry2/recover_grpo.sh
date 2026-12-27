#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
logdir="$repo/outputs/grpo-m5-5-retry2"
cd "$repo"
shop_pid=""
finish() {
  code=$?
  trap - EXIT
  if [[ -n "$shop_pid" ]]; then kill "$shop_pid" 2>/dev/null || true; wait "$shop_pid" 2>/dev/null || true; fi
  printf '%s\n' "$code" >"$logdir/.run.exit.tmp"
  mv "$logdir/.run.exit.tmp" "$logdir/run.exit"
  exit "$code"
}
trap finish EXIT
shop="$repo/environments/ShopSimulator/shop_env"
export SHOP_ENVIRONMENT_VERSION=shopsimulator-environment-v2.1 SHOP_ENV_CONFIG="$shop/configs/environment.json"
export SHOP_SEARCH_INDEX="$shop/search_engine/products.sqlite3" SHOP_MAX_STEPS=35 SHOPSIM_ENV_SLOTS=8 SHOPSIM_PORT=5700
(
  cd "$shop/shop_env"
  exec ../../.venv-shopsim/bin/python -c 'import pack_api; pack_api.initialize_environments(); pack_api.app.run(host="127.0.0.1", port=pack_api.SERVER_PORT)'
) >"$logdir/shop-recovery.log" 2>&1 &
shop_pid=$!
.venv/bin/python - "$shop_pid" <<'PY'
import os, socket, sys, time
for _ in range(90):
    os.kill(int(sys.argv[1]), 0)
    try:
        with socket.create_connection(("127.0.0.1", 5700), timeout=2): break
    except OSError: time.sleep(1)
else: raise TimeoutError("ShopSimulator did not start")
PY
export PYTHONPATH="$repo/src" SHOPPING_GRPO_ROOT="$repo" SHOPPING_ENVIRONMENT_VERSION=shopsimulator-environment-v2.1 SHOPPING_ENV_MANIFEST="$repo/data/environment.json" GRPO_MODEL_PATH="$repo/outputs/models/sft-curriculum/stage-c/merged" GRPO_TRAIN_FILE="$repo/data/grpo/train.parquet" GRPO_VAL_FILE="$repo/data/grpo/validation.parquet" GRPO_OUTPUT_DIR="$repo/outputs/models/grpo-m5-5-retry2" SHOPPING_GRPO_DIAGNOSTICS_PATH="$logdir/training_diagnostics.jsonl" SHOPSIM_BASE_URL="http://127.0.0.1:5700" SHOPPING_AGENT_LOOP_CONFIG="$repo/configs/agent_loop.yaml" SHOPPING_TOOL_CONFIG="$repo/configs/tools.json" GRPO_CONFIG_NAME=grpo
exec .venv/bin/python -m verl.trainer.main_ppo --config-path="$repo/configs" --config-name=grpo trainer.logger='[console]' trainer.experiment_name=shopping-agent-grpo-m5-5-retry2 actor_rollout_ref.rollout.gpu_memory_utilization=0.30 actor_rollout_ref.rollout.max_num_seqs=4 actor_rollout_ref.actor.calculate_entropy=false actor_rollout_ref.model.enable_activation_offload=false shopping_dynamic_sampling.max_consecutive_skipped_updates=50 trainer.save_freq=10
