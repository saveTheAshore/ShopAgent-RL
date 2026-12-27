declare -a grpo_args=([0]="--model" [1]="outputs/models/sft-curriculum/stage-c/merged" [2]="--output" [3]="outputs/models/grpo-m5-5-retry2" [4]="--experiment-name" [5]="shopping-agent-grpo-m5-5-retry2" [6]="--" [7]="actor_rollout_ref.rollout.gpu_memory_utilization=0.30" [8]="actor_rollout_ref.rollout.max_num_seqs=4" [9]="actor_rollout_ref.actor.calculate_entropy=false" [10]="actor_rollout_ref.model.enable_activation_offload=false")
set -euo pipefail
shop_pid=
finish() {
  code=$?
  trap - EXIT
  if [[ -n "$shop_pid" ]]; then kill "$shop_pid" 2>/dev/null || true; wait "$shop_pid" 2>/dev/null || true; fi
  printf '%s\n' "$code" >"$logdir/.run.exit.tmp"
  mv "$logdir/.run.exit.tmp" "$logdir/run.exit"
  exit "$code"
}
trap finish EXIT
(
  shop="$PWD/environments/ShopSimulator/shop_env"
  export SHOP_ENVIRONMENT_VERSION=shopsimulator-environment-v2.1 SHOP_ENV_CONFIG="$shop/configs/environment.json"
  export SHOP_SEARCH_INDEX="$shop/search_engine/products.sqlite3" SHOP_MAX_STEPS=35 SHOPSIM_ENV_SLOTS=8 SHOPSIM_PORT=5700
  cd "$shop/shop_env"
  exec ../../.venv-shopsim/bin/python -c 'import pack_api; pack_api.initialize_environments(); pack_api.app.run(host="127.0.0.1", port=pack_api.SERVER_PORT)'
) >"$logdir/shop.log" 2>&1 &
shop_pid=$!
.venv/bin/python - "$shop_pid" <<'PY'
import os, socket, sys, time
for _ in range(90):
    os.kill(int(sys.argv[1]), 0)
    try:
        with socket.create_connection(("127.0.0.1", 5700), timeout=2):
            break
    except OSError:
        time.sleep(1)
else:
    raise TimeoutError("ShopSimulator did not start")
PY
grpo_args+=("trainer.save_freq=10")
bash scripts/grpo.sh "${grpo_args[@]}"
