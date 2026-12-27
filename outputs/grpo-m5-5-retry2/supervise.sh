#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
logdir="$repo/outputs/grpo-m5-5-retry2"
run_exit="$logdir/run.exit"
run_pid_file="$logdir/run.pid"

exec 9>"$logdir/supervisor.lock"
flock -n 9 || exit 0
cd "$repo"
printf '%s supervisor started\n' "$(date -Is)" >>"$logdir/supervisor.log"

attempt=0
while true; do
  if [[ ! -f "$run_exit" ]]; then
    run_pid="$(cat "$run_pid_file" 2>/dev/null || true)"
    if [[ -n "$run_pid" ]] && kill -0 "$run_pid" 2>/dev/null; then
      sleep 30
      continue
    fi
    for _ in $(seq 1 60); do
      [[ -f "$run_exit" ]] && break
      sleep 1
    done
  fi

  if [[ ! -f "$run_exit" ]]; then
    printf '%s run pid disappeared without exit marker\n' "$(date -Is)" >>"$logdir/supervisor.log"
    sleep 30
    continue
  fi

  exit_code="$(cat "$run_exit" 2>/dev/null || printf '1')"
  if [[ "$exit_code" == 0 ]]; then
    printf '%s training completed successfully\n' "$(date -Is)" >>"$logdir/supervisor.log"
    exit 0
  fi

  attempt=$((attempt + 1))
  stamp="$(date +%Y%m%d-%H%M%S)"
  cp "$run_exit" "$logdir/run.exit.failure.$stamp"
  printf '%s training exited %s; recovery attempt %s\n' "$(date -Is)" "$exit_code" "$attempt" >>"$logdir/supervisor.log"

  delay=$((attempt * 30))
  if (( delay > 300 )); then delay=300; fi
  sleep "$delay"

  free_gib="$(df -BG --output=avail "$repo" | tail -1 | tr -dc '0-9')"
  if [[ -z "$free_gib" ]] || (( free_gib < 15 )); then
    printf '%s waiting for at least 15 GiB free, currently %s GiB\n' "$(date -Is)" "${free_gib:-unknown}" >>"$logdir/supervisor.log"
    sleep 300
    continue
  fi

  cp "$logdir/recover_grpo.sh" "$logdir/restart.sh"
  chmod 700 "$logdir/restart.sh"
  rm -f "$run_exit"
  if ! kill -0 "$(cat "$logdir/checkpoint-retention.pid" 2>/dev/null || printf '0')" 2>/dev/null; then
    nohup "$repo/.venv/bin/python" "$logdir/retain_checkpoints.py" --watch >>"$logdir/checkpoint-retention.log" 2>&1 </dev/null &
    echo "$!" >"$logdir/checkpoint-retention.pid"
  fi
  printf '%s launching recovery from latest veRL checkpoint when available\n' "$(date -Is)" >>"$logdir/supervisor.log"
  logdir="$logdir" bash "$logdir/restart.sh" >>"$logdir/run.log" 2>&1 &
  child="$!"
  echo "$child" >"$run_pid_file"
  wait "$child" || true
done
