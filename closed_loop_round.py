from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ablation_round import ConfigurableField, HOME, MODELS, choose, make_entities
from spatial_lab.capture import CaptureArtifact, capture_huggingface
from spatial_lab.domain import GroundedState, load_dataset, save_dataset
from spatial_lab.paths import HF_CACHE
from spatial_lab.relational import exact_relational_positions, fit_normalizer, global_relational_features
from spatial_lab.successor import (
    SuccessorValueField,
    expanded_training_memory,
    shortest_steps,
    state_for_numbers,
)


SOURCE_NAMES = ("smol135", "smol360", "qwen17")
BETA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SCORE_CONTROLLERS = (
    "target",
    "current_vote",
    "terminal_only",
    "successor_potential",
    "successor_solvability",
    "shuffled_successor",
)
ALL_CONTROLLERS = (*SCORE_CONTROLLERS, "successor_only", "oracle")


StateKey = Tuple[str, Tuple[int, ...], int]


@dataclass
class Trajectory:
    problem_id: str
    target: int
    numbers: Tuple[int, ...]
    steps: int = 0
    history: List[Dict[str, object]] = field(default_factory=list)

    @property
    def solved(self) -> bool:
        return self.target in self.numbers


def state_key(state: GroundedState) -> StateKey:
    return state.problem_id, state.numbers, state.target


def capture_state(seed: int, problem_id: str, numbers: Tuple[int, ...], target: int) -> GroundedState:
    digest = hashlib.sha1(f"{seed}|{problem_id}|{numbers}|{target}".encode()).hexdigest()[:14]
    return state_for_numbers(
        numbers,
        target,
        f"closed-loop-{seed}-{problem_id}-{digest}",
        problem_id,
        "test",
        4 - len(numbers),
    )


def load_seed_artifacts(seed: int) -> Dict[str, CaptureArtifact]:
    root = HOME / "captures" / f"batch-400-seed-{seed}"
    return {name: CaptureArtifact.load(root / directory) for name, directory in MODELS.items()}


def initial_score_cache(
    records: Sequence[GroundedState], artifact: CaptureArtifact
) -> Dict[StateKey, List[float]]:
    by_id = {record.state_id: record for record in records}
    output = {}
    for state_id, scores in zip(artifact.state_ids, artifact.action_scores):
        record = by_id.get(state_id)
        if record is not None:
            output[state_key(record)] = list(scores)
    return output


def ensure_scores(
    seed: int,
    step: int,
    states: Sequence[GroundedState],
    cache: Dict[StateKey, List[float]],
    capture_tag: str,
) -> None:
    missing_by_key = {state_key(state): state for state in states if state_key(state) not in cache}
    if not missing_by_key:
        return
    records = list(missing_by_key.values())
    root = HOME / "captures" / capture_tag / f"seed-{seed}" / f"step-{step}"
    dataset = HOME / "datasets" / f"{capture_tag}-seed-{seed}-step-{step}.jsonl"
    save_dataset(records, dataset)
    if (root / "metadata.json").exists():
        artifact = CaptureArtifact.load(root)
    else:
        print(json.dumps({"event": "closed_loop_capture_start", "seed": seed, "step": step, "states": len(records)}), flush=True)
        artifact = capture_huggingface(
            records,
            "Qwen/Qwen3-0.6B",
            HF_CACHE,
            "cuda",
            0.65,
            None,
            HOME / "status" / f"closed-loop-seed-{seed}-step-{step}-progress.json",
            root / ".partial",
        )
        artifact.save(root)
        partial = root / ".partial"
        if partial.exists():
            shutil.rmtree(partial)
        print(json.dumps({"event": "closed_loop_capture_complete", "seed": seed, "step": step, "states": len(records)}), flush=True)
    by_id = {record.state_id: record for record in records}
    for state_id, scores in zip(artifact.state_ids, artifact.action_scores):
        cache[state_key(by_id[state_id])] = list(scores)


def tune_successor_beta(
    records: Sequence[GroundedState],
    target: CaptureArtifact,
    field: SuccessorValueField,
    component: str,
) -> float:
    by_id = {record.state_id: record for record in records}
    examples = []
    for state_id, scores in zip(target.state_ids, target.action_scores):
        record = by_id.get(state_id)
        if record is None or record.split != "train" or not record.candidates:
            continue
        estimates = field.candidate_estimates(record)
        values = np.asarray([getattr(estimate, component) for estimate in estimates], dtype=float)
        examples.append((record, np.asarray(scores, dtype=float), values))
    def accuracy(beta: float) -> float:
        correct = 0
        for record, scores, values in examples:
            selected = int(np.argmax(scores + beta * values))
            correct += int(record.candidates[selected].good)
        return correct / max(len(examples), 1)
    return max(BETA_GRID, key=lambda beta: (accuracy(beta), -beta))


def tune_terminal_beta(records: Sequence[GroundedState], target: CaptureArtifact) -> float:
    by_id = {record.state_id: record for record in records}
    examples = []
    for state_id, scores in zip(target.state_ids, target.action_scores):
        record = by_id.get(state_id)
        if record is None or record.split != "train" or not record.candidates:
            continue
        terminal = np.asarray([float(record.target in candidate.next_numbers) for candidate in record.candidates])
        examples.append((record, np.asarray(scores, dtype=float), terminal))
    def accuracy(beta: float) -> float:
        return float(np.mean([
            record.candidates[int(np.argmax(scores + beta * terminal))].good
            for record, scores, terminal in examples
        ]))
    return max(BETA_GRID, key=lambda beta: (accuracy(beta), -beta))


def build_current_field(
    records: Sequence[GroundedState],
    artifacts: Mapping[str, CaptureArtifact],
    seed: int,
) -> tuple[ConfigurableField, object, float, float]:
    records_by_id = {record.state_id: record for record in records}
    feature_function, normalizer = fit_normalizer(records, "global")
    entities = []
    for name in SOURCE_NAMES:
        artifact = artifacts[name]
        positions = exact_relational_positions(records_by_id, artifact, feature_function, normalizer)
        entities.extend(make_entities(records_by_id, artifact, positions, "validator_floor", seed))
    field = ConfigurableField(entities, 0, True, True)
    detail = json.loads(
        (
            HOME
            / "ablation-runs"
            / "relational-representation-v1"
            / "details"
            / f"seed-{seed}-id_global_exact_static.json"
        ).read_text(encoding="utf-8")
    )
    return field, normalizer, float(detail["beta"]), float(detail["gate_distance"])


def select_action(
    controller: str,
    state: GroundedState,
    scores: Sequence[float] | None,
    current_field: ConfigurableField,
    current_normalizer,
    current_beta: float,
    current_gate: float,
    successor_field: SuccessorValueField,
    shuffled_field: SuccessorValueField,
    beta_potential: float,
    beta_solvability: float,
    beta_terminal: float,
) -> int:
    if controller == "oracle":
        distances = [shortest_steps(candidate.next_numbers, state.target) for candidate in state.candidates]
        return min(range(len(distances)), key=lambda index: distances[index] if distances[index] is not None else 999)
    if controller == "successor_only":
        values = [estimate.potential for estimate in successor_field.candidate_estimates(state)]
        return int(np.argmax(values))
    assert scores is not None
    raw = np.asarray(scores, dtype=float)
    if controller == "target":
        return int(np.argmax(raw))
    if controller == "current_vote":
        position = current_normalizer.transform(global_relational_features(state))
        result = current_field.query(position)
        return choose(state, raw, result, current_beta, current_gate)
    if controller == "terminal_only":
        terminal = np.asarray([float(state.target in candidate.next_numbers) for candidate in state.candidates])
        return int(np.argmax(raw + beta_terminal * terminal))
    field = shuffled_field if controller == "shuffled_successor" else successor_field
    estimates = field.candidate_estimates(state)
    if controller == "successor_solvability":
        values = np.asarray([estimate.solvability for estimate in estimates])
        beta = beta_solvability
    else:
        values = np.asarray([estimate.potential for estimate in estimates])
        beta = beta_potential
    return int(np.argmax(raw + beta * values))


def exact_mcnemar(helped: int, harmed: int) -> float:
    discordant = helped + harmed
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(helped, harmed) + 1)) / (2**discordant)
    return min(1.0, 2.0 * tail)


def run_seed(seed: int, problems: int, output_root: Path, ood: bool = False) -> Dict[str, object]:
    records = load_dataset(HOME / "datasets" / f"countdown-400-seed-{seed}.jsonl")
    artifacts = load_seed_artifacts(seed)
    if ood:
        ood_records = load_dataset(HOME / "datasets" / "countdown-ood-range10-20-5x100.jsonl")
        initials = sorted(
            [
                record
                for record in ood_records
                if record.problem_id.startswith(f"ood{seed}-") and record.depth == 0
            ],
            key=lambda record: record.problem_id,
        )[:problems]
    else:
        ood_records = []
        initials = sorted(
            [record for record in records if record.split == "test" and record.depth == 0],
            key=lambda record: record.problem_id,
        )[:problems]
    expanded = expanded_training_memory(records)
    feature_function, successor_normalizer = fit_normalizer(expanded, "global")
    del feature_function
    successor_field = SuccessorValueField(expanded, successor_normalizer, k=48)
    shuffled_field = SuccessorValueField(expanded, successor_normalizer, k=48, shuffle_values=True, seed=seed)
    beta_potential = tune_successor_beta(records, artifacts["target"], successor_field, "potential")
    beta_solvability = tune_successor_beta(records, artifacts["target"], successor_field, "solvability")
    beta_terminal = tune_terminal_beta(records, artifacts["target"])
    current_field, current_normalizer, current_beta, current_gate = build_current_field(records, artifacts, seed)
    score_cache = initial_score_cache(records, artifacts["target"])
    if ood:
        ood_artifact = CaptureArtifact.load(
            HOME / "captures" / "ood-range10-20-5x100" / MODELS["target"]
        )
        score_cache.update(initial_score_cache(ood_records, ood_artifact))
    trajectories: Dict[str, Dict[str, Trajectory]] = {
        controller: {
            initial.problem_id: Trajectory(initial.problem_id, initial.target, initial.numbers)
            for initial in initials
        }
        for controller in ALL_CONTROLLERS
    }
    initial_baseline_good: Dict[str, bool] = {}
    for step in range(3):
        needed = []
        for controller in SCORE_CONTROLLERS:
            for trajectory in trajectories[controller].values():
                if not trajectory.solved and len(trajectory.numbers) > 1:
                    needed.append(capture_state(seed, trajectory.problem_id, trajectory.numbers, trajectory.target))
        capture_tag = f"closed-loop-{'ood-' if ood else ''}{problems}-v2"
        ensure_scores(seed, step, needed, score_cache, capture_tag)
        for controller in ALL_CONTROLLERS:
            for trajectory in trajectories[controller].values():
                if trajectory.solved or len(trajectory.numbers) <= 1:
                    continue
                state = capture_state(seed, trajectory.problem_id, trajectory.numbers, trajectory.target)
                scores = score_cache.get(state_key(state)) if controller in SCORE_CONTROLLERS else None
                selected = select_action(
                    controller,
                    state,
                    scores,
                    current_field,
                    current_normalizer,
                    current_beta,
                    current_gate,
                    successor_field,
                    shuffled_field,
                    beta_potential,
                    beta_solvability,
                    beta_terminal,
                )
                candidate = state.candidates[selected]
                if step == 0 and controller == "target":
                    initial_baseline_good[trajectory.problem_id] = bool(candidate.good)
                trajectory.history.append(
                    {
                        "numbers": list(trajectory.numbers),
                        "selected": candidate.text,
                        "schema": candidate.schema,
                        "validator_good": candidate.good,
                        "next_numbers": list(candidate.next_numbers),
                    }
                )
                trajectory.numbers = candidate.next_numbers
                trajectory.steps += 1
    controller_metrics = {}
    baseline = trajectories["target"]
    for controller, items in trajectories.items():
        solved = [int(item.solved) for item in items.values()]
        helped = sum(not baseline[problem_id].solved and item.solved for problem_id, item in items.items())
        harmed = sum(baseline[problem_id].solved and not item.solved for problem_id, item in items.items())
        efficiencies = []
        for initial in initials:
            item = items[initial.problem_id]
            optimal = shortest_steps(initial.numbers, initial.target)
            if item.solved and optimal is not None and item.steps:
                efficiencies.append(optimal / item.steps)
        controller_metrics[controller] = {
            "solve_rate": float(np.mean(solved)),
            "solved": int(sum(solved)),
            "problems": len(solved),
            "mean_steps_solved": float(np.mean([item.steps for item in items.values() if item.solved])) if any(solved) else None,
            "path_efficiency": float(np.mean(efficiencies)) if efficiencies else None,
            "helped_vs_target": int(helped),
            "harmed_vs_target": int(harmed),
            "mcnemar_exact_p": exact_mcnemar(int(helped), int(harmed)),
            "rescued_initial_target_errors": int(
                sum(not initial_baseline_good.get(problem_id, True) and item.solved for problem_id, item in items.items())
            ),
        }
    payload = {
        "seed": seed,
        "ood": ood,
        "training_graph_states": len(expanded),
        "captured_score_states": len(score_cache),
        "beta_potential": beta_potential,
        "beta_solvability": beta_solvability,
        "beta_terminal": beta_terminal,
        "beta_current": current_beta,
        "controllers": controller_metrics,
        "trajectories": {
            controller: {
                problem_id: {
                    "solved": item.solved,
                    "steps": item.steps,
                    "final_numbers": list(item.numbers),
                    "history": item.history,
                }
                for problem_id, item in values.items()
            }
            for controller, values in trajectories.items()
        },
    }
    (output_root / f"seed-{seed}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def aggregate(results: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    controllers = {}
    total_problems = sum(int(result["controllers"]["target"]["problems"]) for result in results)  # type: ignore[index]
    for controller in ALL_CONTROLLERS:
        entries = [result["controllers"][controller] for result in results]  # type: ignore[index]
        solved = sum(int(entry["solved"]) for entry in entries)
        helped = sum(int(entry["helped_vs_target"]) for entry in entries)
        harmed = sum(int(entry["harmed_vs_target"]) for entry in entries)
        seed_rates = [float(entry["solve_rate"]) for entry in entries]
        efficiency_values = [
            entry["path_efficiency"] for entry in entries if entry["path_efficiency"] is not None
        ]
        controllers[controller] = {
            "solve_rate": solved / total_problems,
            "solved": solved,
            "problems": total_problems,
            "seed_solve_rates": seed_rates,
            "all_seed_deltas_positive": all(
                rate > float(result["controllers"]["target"]["solve_rate"])  # type: ignore[index]
                for rate, result in zip(seed_rates, results)
            ) if controller != "target" else False,
            "helped_vs_target": helped,
            "harmed_vs_target": harmed,
            "mcnemar_exact_p": exact_mcnemar(helped, harmed),
            "rescued_initial_target_errors": sum(int(entry["rescued_initial_target_errors"]) for entry in entries),
            "mean_path_efficiency": float(np.mean(efficiency_values)) if efficiency_values else None,
        }
    return {"problems": total_problems, "controllers": controllers}


def run(seeds: Sequence[int], problems: int, output_root: Path, ood: bool = False) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    results = []
    started = time.time()
    for seed in seeds:
        print(json.dumps({"event": "closed_loop_seed_start", "seed": seed}), flush=True)
        results.append(run_seed(seed, problems, output_root, ood))
        print(json.dumps({"event": "closed_loop_seed_complete", "seed": seed}), flush=True)
    summary = {
        "complete": True,
        "seeds": list(seeds),
        "problems_per_seed": problems,
        "protocol": (
            "three-step closed loop over unseen 10-20 number-range problems"
            if ood
            else "three-step closed loop over independently generated in-distribution test problems"
        ),
        "aggregate": aggregate(results),
        "started_at": started,
        "finished_at": time.time(),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"event": "closed_loop_complete", "summary": str(output_root / "summary.json")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 43, 47, 53, 59])
    parser.add_argument("--problems", type=int, default=40)
    parser.add_argument("--output-root", type=Path, default=HOME / "ablation-runs" / "closed-loop-successor-v1")
    parser.add_argument("--ood", action="store_true")
    args = parser.parse_args()
    run(args.seeds, args.problems, args.output_root, args.ood)


if __name__ == "__main__":
    main()
