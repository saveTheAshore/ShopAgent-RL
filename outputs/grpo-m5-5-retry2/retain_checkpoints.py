"""Retain recent and highest-scoring checkpoints for the active GRPO run."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import time


METRIC = "val-core/shopsimulator/reward/mean@1"
RECENT_COUNT = 3


def validation_scores(path):
    scores = {}
    if not path.is_file():
        return scores
    with path.open("rb") as diagnostics:
        for line in diagnostics:
            # The trainer may be appending the final line while we read.
            if not line.endswith(b"\n"):
                break
            event = json.loads(line)
            if event["event"] != "optimizer_step":
                continue
            reward = event["metrics"].get(METRIC)
            if reward is not None:
                step = int(event["global_step"])
                if not math.isfinite(reward):
                    raise ValueError(f"Non-finite validation reward for step {step}")
                scores[step] = reward
    return scores


def checkpoint_complete(directory):
    actor = directory / "actor"
    return all(path.is_file() and path.stat().st_size > 0 for path in (
        directory / "data.pt",
        actor / "model_world_size_1_rank_0.pt",
        actor / "optim_world_size_1_rank_0.pt",
        actor / "extra_state_world_size_1_rank_0.pt",
        actor / "fsdp_config.json",
    ))


def retain(root, status_path, dry_run):
    scores = validation_scores(root / "training_diagnostics.jsonl")
    index = root / "latest_checkpointed_iteration.txt"
    text = index.read_text().strip() if index.is_file() else ""
    latest = int(text) if text else 0
    best = max(scores, key=lambda step: (scores[step], step)) if scores else None
    saved = {}
    for path in root.iterdir():
        match = re.fullmatch(r"global_step_(\d+)", path.name)
        if match and not path.is_symlink() and path.is_dir():
            saved[int(match[1])] = path

    completed = {step for step, path in saved.items() if step <= latest and checkpoint_complete(path)}
    recent = sorted(completed, reverse=True)[:RECENT_COUNT]
    keep = {*recent, latest, best}
    candidates = []
    waiting = None
    if latest not in completed or latest not in scores:
        waiting = "Waiting for the newest complete checkpoint and its validation result."
    elif best not in completed:
        raise RuntimeError(f"Best validated checkpoint {best} is missing or incomplete")
    else:
        candidates = sorted(completed.intersection(scores).difference(keep))
    for step in candidates:
        if dry_run:
            continue
        if int(index.read_text().strip() or "0") != latest:
            raise RuntimeError("Checkpoint index advanced during cleanup. Retry on next poll.")
        shutil.rmtree(saved[step])
        print(f"Removed validated checkpoint {step}", flush=True)

    status = {
        "latest_checkpoint": latest,
        "best_checkpoint": best,
        "best_validation_mean_reward": scores.get(best),
        "recent_checkpoints": recent,
        "validation_mean_reward_by_step": dict(sorted(scores.items())),
        "retained_checkpoints": sorted(set(saved).difference(candidates if not dry_run else ())),
        "would_remove": candidates if dry_run else [],
        "waiting": waiting,
        "free_gib": round(shutil.disk_usage(root).free / 2**30, 2),
    }
    if not dry_run:
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(status_path)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()

    root = Path("outputs/models/grpo-m5-5-retry2").resolve(strict=True)
    logs = Path("outputs/grpo-m5-5-retry2").resolve(strict=True)
    if args.dry_run:
        print(json.dumps(retain(root, logs / "checkpoint-retention.json", dry_run=True)))
        return

    with (logs / "checkpoint-retention.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_status = None
        while True:
            finished = (logs / "run.exit").is_file()
            try:
                status = retain(root, logs / "checkpoint-retention.json", dry_run=False)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"Checkpoint retention error: {exc}", flush=True)
                if finished or not args.watch:
                    raise
            else:
                if status != last_status:
                    print(json.dumps(status), flush=True)
                    last_status = status
            if finished or not args.watch:
                break
            time.sleep(55)


if __name__ == "__main__":
    main()
