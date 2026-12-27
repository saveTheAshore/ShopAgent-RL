#!/usr/bin/env python3
"""Run the frozen Flash Rubric and Pro trajectory evaluation over M6 runs."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from shopping_grpo.evaluation.artifacts import iter_jsonl, write_json_atomic, write_jsonl_atomic
from shopping_grpo.evaluation.comparison import compare_evaluation_runs
from shopping_grpo.evaluation.contracts import (
    ContractValidationError,
    JUDGE_SCHEMA_VERSION,
    rubric_ids,
    validate_judge_result,
)
from shopping_grpo.evaluation.manifest import build_run_manifest
from shopping_grpo.evaluation.metrics import compute_deterministic_metrics
from shopping_grpo.evaluation.model_client import (
    DEFAULT_FLASH_MODEL,
    DEFAULT_PRO_MODEL,
    ModelResponseError,
    client_from_environment,
)
from shopping_grpo.evaluation.prompts import (
    RUBRIC_CURATOR_PROMPT_VERSION,
    TRAJECTORY_JUDGE_PROMPT_VERSION,
    build_rubric_curator_messages,
    build_trajectory_judge_messages,
)
from shopping_grpo.evaluation.results import (
    assemble_task_evaluation,
    build_not_judged_result,
    summarize_evaluations,
)
from shopping_grpo.evaluation.rubric import (
    extract_rubric_candidates,
    materialize_rubric_bundle,
    stable_hash,
)
from shopping_grpo.evaluation.trajectory import normalize_trajectory


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index(rows: list[dict], *, label: str) -> dict[int, dict]:
    result = {}
    for row in rows:
        task_id = int(row["task_id"])
        if task_id in result:
            raise ValueError(f"{label} has duplicate task_id {task_id}")
        result[task_id] = row
    return result


def _read(path: Path) -> list[dict]:
    return list(iter_jsonl(path)) if path.exists() else []


def _sanitize_invalid_judges(judges: dict[int, dict]) -> bool:
    """Discard unsupported scores from responses already marked invalid."""

    changed = False
    for row in judges.values():
        result = row.get("result") or {}
        if (
            result.get("judge_status") in {"invalid", "not_judged"}
            and (result.get("rubric_assessments") or result.get("dimension_scores"))
        ):
            row["raw_invalid_result"] = deepcopy(result)
            row["result"] = {
                "schema_version": JUDGE_SCHEMA_VERSION,
                "task_id": result.get("task_id"),
                "trajectory_id": result.get("trajectory_id"),
                "judge_status": result["judge_status"],
                "rubric_assessments": [],
                "dimension_scores": {},
                "errors": {
                    "primary": None,
                    "secondary": [],
                    "evidence_event_ids": [],
                },
                "overall_diagnosis": (
                    "Judge 输出未通过 schema 校验，未计入 Rubric 和轨迹质量评分。"
                ),
            }
            changed = True
    return changed


def _invalidate_judge(row: dict, reason: str) -> None:
    result = row.get("result") or {}
    row["raw_invalid_result"] = deepcopy(result)
    row["validation_error"] = str(reason)
    row["result"] = {
        "schema_version": JUDGE_SCHEMA_VERSION,
        "task_id": row["task_id"],
        "trajectory_id": row["trajectory_id"],
        "judge_status": "invalid",
        "rubric_assessments": [],
        "dimension_scores": {},
        "errors": {
            "primary": None,
            "secondary": [],
            "evidence_event_ids": [],
        },
        "overall_diagnosis": (
            "Judge 输出未通过 schema 校验，未计入 Rubric 和轨迹质量评分。"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flash-model", default=DEFAULT_FLASH_MODEL)
    parser.add_argument("--pro-model", default=DEFAULT_PRO_MODEL)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offline-finalize", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected = [int(row["task_id"]) for row in _read(args.tasks)]
    if len(expected) != 200 or len(set(expected)) != 200:
        raise ValueError("the frozen Final-200 Clean task list must contain 200 unique IDs")
    facts = _index(_read(args.facts), label="task facts")
    if set(facts) != set(expected):
        raise ValueError("TaskFacts IDs do not match Final-200 Clean")
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    flash = None
    pro = None
    if not args.offline_finalize:
        flash = client_from_environment(
            model=args.flash_model,
            max_tokens=4096,
            timeout=args.timeout,
            retries=args.retries,
            response_format_json=True,
        )
        pro = client_from_environment(
            model=args.pro_model,
            max_tokens=8192,
            timeout=args.timeout,
            retries=args.retries,
            response_format_json=True,
        )

    shared = args.output / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    candidate_path = shared / "rubric_candidates.jsonl"
    rubric_path = shared / "rubrics.jsonl"
    candidates_by_task = _index(_read(candidate_path), label="Rubric candidates")
    rubrics_by_task = _index(_read(rubric_path), label="Rubrics")
    for task_id in expected:
        if task_id not in candidates_by_task:
            candidates_by_task[task_id] = extract_rubric_candidates(facts[task_id])
    if args.offline_finalize and any(task_id not in rubrics_by_task for task_id in expected):
        raise ValueError("offline finalization requires all shared Rubrics")
    write_jsonl_atomic(candidate_path, [candidates_by_task[i] for i in expected], force=True)
    missing_rubrics = [task_id for task_id in expected if task_id not in rubrics_by_task]
    if args.offline_finalize and missing_rubrics:
        raise ValueError("offline finalization cannot call Flash for missing Rubrics")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(
                flash.complete_json,
                build_rubric_curator_messages(
                    task_id=task_id,
                    query=facts[task_id]["query"],
                    candidates=candidates_by_task[task_id]["candidates"],
                ),
            ): task_id
            for task_id in missing_rubrics
        }
        for future in as_completed(pending):
            task_id = pending[future]
            response = future.result()
            rubrics_by_task[task_id] = materialize_rubric_bundle(
                task_facts=facts[task_id],
                candidates=candidates_by_task[task_id],
                curator_response=response["result"],
                curator_model=response["metadata"]["provider_model"],
                curator_prompt_version=RUBRIC_CURATOR_PROMPT_VERSION,
                rubric_version="shopping-final200-clean-rubric-v1",
            )
            rubrics_by_task[task_id]["curator_request_metadata"] = response["metadata"]
            write_jsonl_atomic(rubric_path, [rubrics_by_task[i] for i in expected if i in rubrics_by_task], force=True)
            print(f"Frozen Rubric {len(rubrics_by_task)}/200", flush=True)
    write_jsonl_atomic(rubric_path, [rubrics_by_task[i] for i in expected], force=True)

    run_specs = {
        "baseline": ("baseline", "base"),
        "sft": ("m6-2-sft-stage-c", "sft"),
        "grpo": ("m6-2-grpo-step500", "grpo-step500"),
    }
    model_evaluations = {}
    for label, (run_name, actor_name) in run_specs.items():
        run_dir = args.evaluation_root / run_name
        trajectories = _index(_read(run_dir / "trajectories.jsonl"), label=f"{label} trajectories")
        if set(trajectories) != set(expected):
            raise ValueError(f"{label} trajectory IDs do not match Final-200 Clean")
        output_dir = args.output / label
        output_dir.mkdir(parents=True, exist_ok=True)
        judge_path = output_dir / "judges.jsonl"
        evaluation_path = output_dir / "evaluations.jsonl"
        judges = _index(_read(judge_path), label=f"{label} judges")
        evaluations = _index(_read(evaluation_path), label=f"{label} evaluations")
        if args.offline_finalize and any(task_id not in judges for task_id in expected):
            raise ValueError(f"offline finalization requires all {label} Judge results")
        if _sanitize_invalid_judges(judges):
            write_jsonl_atomic(judge_path, [judges[i] for i in expected if i in judges], force=True)
        prepared = {}
        judge_inputs = {}
        for task_id in expected:
            trajectory = trajectories[task_id]
            normalized = normalize_trajectory(trajectory)
            metrics = compute_deterministic_metrics(normalized)
            prepared[task_id] = (normalized, metrics)
            if task_id in judges:
                continue
            if metrics["validity"].get("infrastructure_invalid"):
                judges[task_id] = {
                    "task_id": task_id,
                    "trajectory_id": normalized["trajectory_id"],
                    "result": build_not_judged_result(
                        task_id=task_id,
                        trajectory_id=normalized["trajectory_id"],
                        reason="infrastructure_invalid",
                    ),
                    "request_hash": None,
                    "metadata": {"provider_model": None, "skipped": True},
                }
                continue
            messages = build_trajectory_judge_messages(
                normalized=normalized,
                rubric_bundle=rubrics_by_task[task_id],
                deterministic_metrics=metrics,
            )
            judge_inputs[task_id] = messages
        write_jsonl_atomic(judge_path, [judges[i] for i in expected if i in judges], force=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending = {
                executor.submit(pro.complete_json, messages): task_id
                for task_id, messages in judge_inputs.items()
            }
            for future in as_completed(pending):
                task_id = pending[future]
                try:
                    response = future.result()
                except ModelResponseError:
                    response = None
                    for _ in range(2):
                        try:
                            response = pro.complete_json(judge_inputs[task_id])
                            break
                        except ModelResponseError:
                            continue
                    if response is None:
                        raise
                normalized = prepared[task_id][0]
                judges[task_id] = {
                    "task_id": task_id,
                    "trajectory_id": normalized["trajectory_id"],
                    "result": response["result"],
                    "request_hash": stable_hash(judge_inputs[task_id]),
                    "provider": "codemax",
                    "metadata": response["metadata"],
                }
                write_jsonl_atomic(judge_path, [judges[i] for i in expected if i in judges], force=True)
                if len(judges) % 10 == 0:
                    print(f"{label} judged {len(judges)}/200", flush=True)
        write_jsonl_atomic(judge_path, [judges[i] for i in expected], force=True)
        for task_id in expected:
            normalized, metrics = prepared[task_id]
            judge_row = judges[task_id]
            try:
                validate_judge_result(
                    judge_row["result"],
                    rubric_ids=rubric_ids(rubrics_by_task[task_id]),
                    expected_task_id=task_id,
                    expected_trajectory_id=normalized["trajectory_id"],
                    allowed_event_ids=[
                        event["event_id"]
                        for event in normalized.get("events") or []
                        if isinstance(event, dict) and event.get("event_id")
                    ],
                )
            except ContractValidationError as exc:
                _invalidate_judge(judge_row, str(exc))
            write_jsonl_atomic(judge_path, [judges[i] for i in expected], force=True)
            if task_id not in evaluations:
                evaluations[task_id] = assemble_task_evaluation(
                    actor={"name": actor_name},
                    normalized_trajectory=normalized,
                    deterministic_metrics=metrics,
                    rubric_bundle=rubrics_by_task[task_id],
                    judge_result=judges[task_id]["result"],
                )
                write_jsonl_atomic(evaluation_path, [evaluations[i] for i in expected if i in evaluations], force=True)
            if task_id % 10 == 0:
                print(f"{label}: {task_id}/200 complete", flush=True)
        model_evaluations[label] = [evaluations[i] for i in expected]
        summary = summarize_evaluations(expected_task_ids=expected, evaluations=model_evaluations[label])
        summary["actor"] = actor_name
        summary["judge_model"] = args.pro_model
        summary["rubric_curator_model"] = args.flash_model
        summary["judge_provider_counts"] = dict(
            sorted(
                Counter(
                    str(row.get("provider") or "unspecified")
                    for row in judges.values()
                ).items()
            )
        )
        write_json_atomic(output_dir / "evaluation_summary.json", summary, force=True)

    comparison = compare_evaluation_runs(expected_task_ids=expected, runs=model_evaluations)
    write_json_atomic(args.output / "model_comparison.json", comparison, force=True)
    freeze = _json(args.evaluation_root / "final200-clean-freeze-m6-1.json")
    manifest = build_run_manifest(
        run_id="m7-final200-clean-dual-judge",
        actor={"name": "baseline-sft-grpo-step500"},
        task_manifest={
            "path": str(args.tasks),
            "sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
            "expected_tasks": len(expected),
        },
        environment={
            "environment_version": freeze.get("environment_version"),
            "reward_version": freeze.get("reward_version"),
        },
        protocol={"rubric_policy": "shared frozen Rubric per task", "judge_temperature": 0.0},
        code={"evaluation_contract": "shopsimulator-evaluation-contract-v1"},
        judge={
            "provider_policy": "Codemax for new requests; prior checkpoints retain their provider provenance",
            "base_url": "https://api.codemax.store/v1",
            "rubric_curator_model": args.flash_model,
            "trajectory_judge_model": args.pro_model,
        },
        outputs={"directory": str(args.output), "freeze_manifest": str(args.evaluation_root / "final200-clean-freeze-m6-1.json")},
    )
    write_json_atomic(args.output / "manifest.json", manifest, force=True)
    print("M7 dual-Judge evaluation complete", flush=True)


if __name__ == "__main__":
    main()
