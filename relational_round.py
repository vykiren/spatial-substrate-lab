from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

from ablation_round import HOME, MODELS, Arm, clustered_statistics, evaluate_arm
from ood_round import concatenate, subset_artifact
from spatial_lab.capture import CaptureArtifact
from spatial_lab.domain import GroundedState, load_dataset
from spatial_lab.relational import (
    activation_relational_positions,
    exact_relational_positions,
    fit_normalizer,
)


@dataclass(frozen=True)
class Specification:
    name: str
    kind: str
    address: str
    rounds: int = 0
    ungated: bool = False


ID_SPECS = (
    Specification("id_global_exact_static", "global", "exact"),
    Specification("id_global_activation_static", "global", "activation"),
    Specification("id_affordance_exact_static", "affordance", "exact"),
    Specification("id_affordance_exact_dynamic", "affordance", "exact", rounds=3),
    Specification("id_affordance_activation_static", "affordance", "activation"),
    Specification("id_affordance_activation_dynamic", "affordance", "activation", rounds=3),
)

OOD_SPECS = (
    Specification("ood_global_exact_gated", "global", "exact"),
    Specification("ood_global_exact_ungated", "global", "exact", ungated=True),
    Specification("ood_global_activation_gated", "global", "activation"),
    Specification("ood_global_activation_ungated", "global", "activation", ungated=True),
    Specification("ood_affordance_exact_gated", "affordance", "exact"),
    Specification("ood_affordance_exact_ungated", "affordance", "exact", ungated=True),
    Specification("ood_affordance_activation_gated", "affordance", "activation"),
    Specification("ood_affordance_activation_ungated", "affordance", "activation", ungated=True),
)


def load_artifacts(seed: int) -> Dict[str, CaptureArtifact]:
    root = HOME / "captures" / f"batch-400-seed-{seed}"
    return {name: CaptureArtifact.load(root / directory) for name, directory in MODELS.items()}


def position_banks(
    records_list: Sequence[GroundedState], artifacts: Mapping[str, CaptureArtifact]
) -> tuple[
    Dict[str, Dict[str, Mapping[str, object]]],
    Dict[str, Dict[str, Mapping[str, float]]],
]:
    records = {record.state_id: record for record in records_list}
    banks: Dict[str, Dict[str, Mapping[str, object]]] = {}
    errors: Dict[str, Dict[str, Mapping[str, float]]] = {}
    for kind in ("global", "affordance"):
        feature_function, normalizer = fit_normalizer(records_list, kind)
        exact = {}
        activation = {}
        activation_errors = {}
        exact_errors = {}
        for name, artifact in artifacts.items():
            exact[name] = exact_relational_positions(records, artifact, feature_function, normalizer)
            activation[name], activation_errors[name] = activation_relational_positions(
                records, artifact, feature_function, normalizer
            )
            exact_errors[name] = {"train": 0.0, "test": 0.0}
        banks[kind] = {"exact": exact, "activation": activation}
        errors[kind] = {"exact": exact_errors, "activation": activation_errors}
    return banks, errors


def run_specs(
    seed: int,
    records_list: Sequence[GroundedState],
    artifacts: Mapping[str, CaptureArtifact],
    specs: Sequence[Specification],
    output_root: Path,
) -> Dict[str, Mapping[str, object]]:
    banks, errors = position_banks(records_list, artifacts)
    results = {}
    for spec in specs:
        print(json.dumps({"event": "relational_arm_start", "seed": seed, "arm": spec.name}), flush=True)
        arm = Arm(
            spec.name,
            position_mode="activation",
            dynamics_rounds=spec.rounds,
            gate_mode="ungated" if spec.ungated else "train90",
        )
        result = evaluate_arm(
            arm,
            seed,
            records_list,
            artifacts,
            banks[spec.kind][spec.address],
            errors[spec.kind][spec.address],
        )
        results[spec.name] = result
        (output_root / "details" / f"seed-{seed}-{spec.name}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps({"event": "relational_arm_complete", "seed": seed, "arm": spec.name}), flush=True)
    return results


def run(seeds: Sequence[int], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    (output.parent / "details").mkdir(parents=True, exist_ok=True)
    ood_capture = CaptureArtifact.load(
        HOME / "captures" / "ood-range10-20-5x100" / MODELS["target"]
    )
    ood_all = load_dataset(HOME / "datasets" / "countdown-ood-range10-20-5x100.jsonl")
    id_records: Dict[int, Dict[str, GroundedState]] = {}
    ood_records: Dict[int, Dict[str, GroundedState]] = {}
    id_runs: Dict[str, List[Mapping[str, object]]] = {spec.name: [] for spec in ID_SPECS}
    ood_runs: Dict[str, List[Mapping[str, object]]] = {spec.name: [] for spec in OOD_SPECS}
    started = time.time()
    for seed in seeds:
        original = load_dataset(HOME / "datasets" / f"countdown-400-seed-{seed}.jsonl")
        artifacts = load_artifacts(seed)
        id_records[seed] = {record.state_id: record for record in original}
        for name, result in run_specs(seed, original, artifacts, ID_SPECS, output.parent).items():
            id_runs[name].append(result)

        training = [record for record in original if record.split == "train"]
        test = [record for record in ood_all if record.problem_id.startswith(f"ood{seed}-")]
        combined = training + test
        ood_records[seed] = {record.state_id: record for record in combined}
        train_ids = {record.state_id for record in training}
        test_ids = {record.state_id for record in test}
        ood_artifacts = dict(artifacts)
        ood_artifacts["target"] = concatenate(
            subset_artifact(artifacts["target"], train_ids),
            subset_artifact(ood_capture, test_ids),
        )
        for name, result in run_specs(seed, combined, ood_artifacts, OOD_SPECS, output.parent).items():
            ood_runs[name].append(result)
    summary = {
        "complete": True,
        "seeds": list(seeds),
        "representations": {
            "global": "26 bounded rank, ratio, and normalized-separation coordinates",
            "affordance": "global coordinates plus 48 validator-free operation availability/result-to-target coordinates",
        },
        "in_distribution": {
            name: clustered_statistics(runs, id_records) for name, runs in id_runs.items()
        },
        "out_of_distribution": {
            name: clustered_statistics(runs, ood_records) for name, runs in ood_runs.items()
        },
        "started_at": started,
        "finished_at": time.time(),
    }
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"event": "relational_complete", "output": str(output)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 43, 47, 53, 59])
    parser.add_argument(
        "--output",
        type=Path,
        default=HOME / "ablation-runs" / "relational-representation-v1" / "summary.json",
    )
    args = parser.parse_args()
    run(args.seeds, args.output)


if __name__ == "__main__":
    main()
