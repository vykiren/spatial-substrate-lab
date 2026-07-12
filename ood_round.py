from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

from ablation_round import (
    HOME,
    MODELS,
    Arm,
    activation_positions,
    clustered_statistics,
    evaluate_arm,
)
from spatial_lab.capture import CaptureArtifact, capture_huggingface
from spatial_lab.domain import GroundedState, generate_dataset, load_dataset, save_dataset
from spatial_lab.paths import HF_CACHE, PIP_CACHE


OOD_ARMS = (
    Arm("ood_activation_static", dynamics_rounds=0),
    Arm("ood_activation_dynamic", dynamics_rounds=3),
    Arm("ood_symbolic_static", position_mode="symbolic", dynamics_rounds=0),
    Arm("ood_symbolic_dynamic", position_mode="symbolic", dynamics_rounds=3),
    Arm("ood_smol_cross_family", sources=("smol135", "smol360"), dynamics_rounds=0),
    Arm("ood_qwen_same_family", sources=("qwen17",), dynamics_rounds=0),
    Arm("ood_model_preference_only", evidence_mode="preference_only", dynamics_rounds=0),
    Arm("ood_activation_static_ungated", dynamics_rounds=0, gate_mode="ungated"),
    Arm("ood_activation_dynamic_ungated", dynamics_rounds=3, gate_mode="ungated"),
    Arm("ood_symbolic_static_ungated", position_mode="symbolic", dynamics_rounds=0, gate_mode="ungated"),
    Arm("ood_symbolic_dynamic_ungated", position_mode="symbolic", dynamics_rounds=3, gate_mode="ungated"),
)


def subset_artifact(artifact: CaptureArtifact, ids: set[str]) -> CaptureArtifact:
    indices = [i for i, state_id in enumerate(artifact.state_ids) if state_id in ids]
    return CaptureArtifact(
        artifact.model_id,
        artifact.layer_index,
        [artifact.state_ids[i] for i in indices],
        artifact.activations[indices],
        [artifact.action_scores[i] for i in indices],
        [artifact.chosen_indices[i] for i in indices],
    )


def concatenate(first: CaptureArtifact, second: CaptureArtifact) -> CaptureArtifact:
    if first.model_id != second.model_id or first.layer_index != second.layer_index:
        raise ValueError("capture model or layer mismatch")
    return CaptureArtifact(
        first.model_id,
        first.layer_index,
        first.state_ids + second.state_ids,
        np.concatenate([first.activations, second.activations], axis=0),
        first.action_scores + second.action_scores,
        first.chosen_indices + second.chosen_indices,
    )


def prepare_ood_dataset(seeds: Sequence[int], problems: int, path: Path) -> List[GroundedState]:
    if path.exists():
        return load_dataset(path)
    records: List[GroundedState] = []
    for seed in seeds:
        records.extend(
            generate_dataset(
                problems,
                seed=seed + 10_000,
                train_fraction=0.0,
                number_min=10,
                number_max=20,
                id_prefix=f"ood{seed}-",
            )
        )
    save_dataset(records, path)
    return records


def capture_target(records: Sequence[GroundedState], dataset: Path, output: Path) -> CaptureArtifact:
    if (output / "metadata.json").exists():
        return CaptureArtifact.load(output)
    print(json.dumps({"event": "ood_capture_start", "states": len(records), "output": str(output)}), flush=True)
    artifact = capture_huggingface(
        records,
        "Qwen/Qwen3-0.6B",
        HF_CACHE,
        "cuda",
        0.65,
        None,
        HOME / "status" / "ood-target-capture-progress.json",
        output / ".partial",
    )
    artifact.save(output)
    print(json.dumps({"event": "ood_capture_complete", "states": len(artifact.state_ids)}), flush=True)
    return artifact


def run(seeds: Sequence[int], problems: int, output: Path) -> None:
    os.environ.update(
        {
            "SPATIAL_LAB_HOME": str(HOME),
            "HF_HOME": str(HF_CACHE),
            "HUGGINGFACE_HUB_CACHE": str(HF_CACHE / "hub"),
            "PIP_CACHE_DIR": str(PIP_CACHE),
        }
    )
    root = output.parent
    root.mkdir(parents=True, exist_ok=True)
    dataset = HOME / "datasets" / f"countdown-ood-range10-20-{len(seeds)}x{problems}.jsonl"
    ood_records = prepare_ood_dataset(seeds, problems, dataset)
    ood_capture = capture_target(
        ood_records,
        dataset,
        HOME / "captures" / f"ood-range10-20-{len(seeds)}x{problems}" / MODELS["target"],
    )
    records_by_seed: Dict[int, Dict[str, GroundedState]] = {}
    arm_runs: Dict[str, List[Mapping[str, object]]] = {arm.name: [] for arm in OOD_ARMS}
    started = time.time()
    for seed in seeds:
        original = load_dataset(HOME / "datasets" / f"countdown-400-seed-{seed}.jsonl")
        training = [record for record in original if record.split == "train"]
        test = [record for record in ood_records if record.problem_id.startswith(f"ood{seed}-")]
        combined_records = training + test
        records = {record.state_id: record for record in combined_records}
        records_by_seed[seed] = records
        capture_root = HOME / "captures" / f"batch-400-seed-{seed}"
        artifacts: Dict[str, CaptureArtifact] = {
            name: CaptureArtifact.load(capture_root / directory)
            for name, directory in MODELS.items()
        }
        train_ids = {record.state_id for record in training}
        test_ids = {record.state_id for record in test}
        artifacts["target"] = concatenate(
            subset_artifact(artifacts["target"], train_ids),
            subset_artifact(ood_capture, test_ids),
        )
        fitted = {}
        rmses = {}
        for name, artifact in artifacts.items():
            fitted[name], rmses[name] = activation_positions(records, artifact)
        for arm in OOD_ARMS:
            print(json.dumps({"event": "ood_arm_start", "seed": seed, "arm": arm.name}), flush=True)
            result = evaluate_arm(arm, seed, combined_records, artifacts, fitted, rmses)
            arm_runs[arm.name].append(result)
            (root / f"seed-{seed}-{arm.name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps({"event": "ood_arm_complete", "seed": seed, "arm": arm.name}), flush=True)
    summary = {
        "complete": True,
        "distribution": {"number_min": 10, "number_max": 20, "problems_per_seed": problems},
        "seeds": list(seeds),
        "arms": {name: clustered_statistics(runs, records_by_seed) for name, runs in arm_runs.items()},
        "started_at": started,
        "finished_at": time.time(),
    }
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"event": "ood_complete", "output": str(output)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 43, 47, 53, 59])
    parser.add_argument("--problems", type=int, default=100)
    parser.add_argument("--output", type=Path, default=HOME / "ablation-runs" / "ood-range10-20-v1" / "summary.json")
    args = parser.parse_args()
    run(args.seeds, args.problems, args.output)


if __name__ == "__main__":
    main()
