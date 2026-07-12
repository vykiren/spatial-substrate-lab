from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

from spatial_lab.capture import CaptureArtifact
from spatial_lab.domain import GroundedState, load_dataset, state_features
from spatial_lab.paths import DATA_HOME
from spatial_lab.substrate import FieldResult, ReasoningEntity, RidgeProjector


HOME = DATA_HOME
MODELS = {
    "smol135": "HuggingFaceTB--SmolLM2-135M-Instruct",
    "smol360": "HuggingFaceTB--SmolLM2-360M-Instruct",
    "qwen17": "Qwen--Qwen3-1.7B",
    "target": "Qwen--Qwen3-0.6B",
}
BETA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass(frozen=True)
class Arm:
    name: str
    sources: tuple[str, ...] = ("smol135", "smol360", "qwen17")
    position_mode: str = "activation"
    evidence_mode: str = "validator_floor"
    dynamics_rounds: int = 3
    provenance_bonus: bool = True
    relational_messages: bool = True
    symbolic_entities: bool = False
    gate_mode: str = "train90"
    entity_fraction: float = 1.0


ARMS = (
    Arm("activation_static", dynamics_rounds=0),
    Arm("activation_dynamic_r1", dynamics_rounds=1),
    Arm("activation_dynamic_r3", dynamics_rounds=3),
    Arm("activation_dynamic_r5", dynamics_rounds=5),
    Arm("symbolic_static", position_mode="symbolic", dynamics_rounds=0),
    Arm("symbolic_dynamic", position_mode="symbolic", dynamics_rounds=3),
    Arm("oracle_symbolic_static", position_mode="symbolic", dynamics_rounds=0, symbolic_entities=True),
    Arm("oracle_symbolic_dynamic", position_mode="symbolic", dynamics_rounds=3, symbolic_entities=True),
    Arm("random_projection", position_mode="random", dynamics_rounds=3),
    Arm("shuffled_positions", position_mode="shuffled", dynamics_rounds=3),
    Arm("shuffled_validator_labels", evidence_mode="shuffled_labels", dynamics_rounds=3),
    Arm("validator_no_floor", evidence_mode="validator_no_floor", dynamics_rounds=3),
    Arm("model_preference_only", evidence_mode="preference_only", dynamics_rounds=3),
    Arm("source_top_outcome", evidence_mode="top_outcome", dynamics_rounds=3),
    Arm("positive_entities_only", evidence_mode="positive_only", dynamics_rounds=3),
    Arm("no_provenance_bonus", dynamics_rounds=3, provenance_bonus=False),
    Arm("no_relational_messages", dynamics_rounds=3, relational_messages=False),
    Arm("smol135_only", sources=("smol135",), dynamics_rounds=3),
    Arm("smol360_only", sources=("smol360",), dynamics_rounds=3),
    Arm("smol_cross_family", sources=("smol135", "smol360"), dynamics_rounds=3),
    Arm("qwen_same_family", sources=("qwen17",), dynamics_rounds=3),
    Arm("activation_static_uniform", evidence_mode="validator_uniform", dynamics_rounds=0),
    Arm("symbolic_static_uniform", position_mode="symbolic", evidence_mode="validator_uniform", dynamics_rounds=0),
    Arm("activation_static_10pct", dynamics_rounds=0, entity_fraction=0.10),
    Arm("activation_static_25pct", dynamics_rounds=0, entity_fraction=0.25),
    Arm("activation_static_50pct", dynamics_rounds=0, entity_fraction=0.50),
    Arm("symbolic_static_10pct", position_mode="symbolic", dynamics_rounds=0, entity_fraction=0.10),
    Arm("symbolic_static_25pct", position_mode="symbolic", dynamics_rounds=0, entity_fraction=0.25),
    Arm("symbolic_static_50pct", position_mode="symbolic", dynamics_rounds=0, entity_fraction=0.50),
)


def stable_rng(*parts: object) -> np.random.Generator:
    value = "|".join(map(str, parts)).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(value).digest()[:8], "little")
    return np.random.default_rng(seed)


class ConfigurableField:
    def __init__(
        self,
        entities: Sequence[ReasoningEntity],
        rounds: int,
        provenance_bonus: bool,
        relational_messages: bool,
        k: int = 24,
    ) -> None:
        if not entities:
            raise ValueError("field requires entities")
        self.entities = list(entities)
        self.positions = np.stack([entity.position for entity in entities]).astype(np.float32)
        self.rounds = rounds
        self.provenance_bonus = provenance_bonus
        self.relational_messages = relational_messages
        self.k = k

    @staticmethod
    def parts(schema: str) -> tuple[str, str]:
        pieces = schema.split(":")
        return pieces[0], ":".join(pieces[1:3])

    def query(self, position: np.ndarray, exclude_state_id: str | None = None) -> FieldResult:
        distances = np.linalg.norm(self.positions - position[None, :], axis=1)
        order = np.argsort(distances)
        if exclude_state_id is not None:
            order = np.asarray(
                [i for i in order if self.entities[int(i)].state_id != exclude_state_id], dtype=int
            )
        indices = order[: min(self.k, len(order))]
        if not len(indices):
            return FieldResult({}, float("inf"), 0.0)
        local_distances = distances[indices]
        scale = max(float(np.median(local_distances)), 0.05)
        weights = np.exp(-0.5 * (local_distances / scale) ** 2)
        scores: Dict[str, float] = {}
        provenance: Dict[str, set[str]] = {}
        for weight, index in zip(weights, indices):
            entity = self.entities[int(index)]
            scores[entity.schema] = scores.get(entity.schema, 0.0) + (
                float(weight) * entity.polarity * entity.confidence
            )
            provenance.setdefault(entity.schema, set()).add(entity.source)
        for _ in range(self.rounds):
            updated = dict(scores)
            for schema, value in scores.items():
                neighbor_signal = 0.0
                if self.relational_messages:
                    operation, ranks = self.parts(schema)
                    for other, other_value in scores.items():
                        if other == schema:
                            continue
                        other_operation, other_ranks = self.parts(other)
                        if operation == other_operation:
                            neighbor_signal += 0.055 * other_value
                        if ranks == other_ranks:
                            neighbor_signal += 0.035 * other_value
                bonus = 0.04 * math.log1p(len(provenance.get(schema, set()))) if self.provenance_bonus else 0.0
                updated[schema] = 0.82 * value + neighbor_signal + bonus
            scores = updated
        magnitudes = sorted((abs(value) for value in scores.values()), reverse=True)
        margin = magnitudes[0] - magnitudes[1] if len(magnitudes) > 1 else magnitudes[0]
        confidence = margin / (1.0 + magnitudes[0]) if magnitudes else 0.0
        return FieldResult(scores, float(local_distances[0]), float(confidence))


def activation_positions(
    records: Mapping[str, GroundedState], artifact: CaptureArtifact
) -> tuple[Dict[str, np.ndarray], Dict[str, float]]:
    rows = {state_id: i for i, state_id in enumerate(artifact.state_ids)}
    train_ids = [i for i in artifact.state_ids if i in records and records[i].split == "train"]
    indices = [rows[i] for i in train_ids]
    targets = np.asarray([state_features(records[i]) for i in train_ids], dtype=np.float32)
    projector = RidgeProjector()
    projector.fit(artifact.activations[indices], targets)
    projected = projector.project(artifact.activations)
    positions = {state_id: projected[i] for i, state_id in enumerate(artifact.state_ids)}
    rmse: Dict[str, float] = {}
    for split in ("train", "test"):
        ids = [i for i in artifact.state_ids if i in records and records[i].split == split]
        if not ids:
            rmse[split] = float("nan")
            continue
        observed = np.stack([positions[i] for i in ids])
        expected = np.asarray([state_features(records[i]) for i in ids], dtype=np.float32)
        rmse[split] = float(np.sqrt(np.mean(np.sum((observed - expected) ** 2, axis=1))))
    return positions, rmse


def symbolic_positions(records: Mapping[str, GroundedState], artifact: CaptureArtifact) -> Dict[str, np.ndarray]:
    return {
        state_id: np.asarray(state_features(records[state_id]), dtype=np.float32)
        for state_id in artifact.state_ids
        if state_id in records
    }


def random_positions(artifact: CaptureArtifact) -> Dict[str, np.ndarray]:
    rng = stable_rng("random-projector", artifact.model_id)
    matrix = rng.normal(0.0, 1.0 / math.sqrt(artifact.activations.shape[1]), size=(artifact.activations.shape[1], 24))
    values = np.tanh(artifact.activations.astype(np.float64) @ matrix).astype(np.float32)
    return {state_id: values[i] for i, state_id in enumerate(artifact.state_ids)}


def shuffled_positions(positions: Mapping[str, np.ndarray], model_id: str, seed: int) -> Dict[str, np.ndarray]:
    ids = sorted(positions)
    permutation = stable_rng("position-shuffle", model_id, seed).permutation(len(ids))
    return {state_id: positions[ids[int(permutation[i])]] for i, state_id in enumerate(ids)}


def make_entities(
    records: Mapping[str, GroundedState],
    artifact: CaptureArtifact,
    positions: Mapping[str, np.ndarray],
    mode: str,
    seed: int,
) -> List[ReasoningEntity]:
    entities: List[ReasoningEntity] = []
    for state_id, scores in zip(artifact.state_ids, artifact.action_scores):
        record = records.get(state_id)
        if record is None or record.split != "train" or state_id not in positions or not scores:
            continue
        raw = np.asarray(scores, dtype=float)
        preference = np.exp(raw - np.max(raw))
        preference /= max(float(preference.sum()), 1e-12)
        relative = preference / max(float(preference.max()), 1e-12)
        chosen = int(np.argmax(raw))
        for index, (candidate, confidence) in enumerate(zip(record.candidates, relative)):
            if mode == "top_outcome" and index != chosen:
                continue
            polarity = 1.0 if candidate.good else -1.0
            weight = float(0.15 + 0.85 * confidence)
            if mode == "validator_no_floor":
                weight = float(confidence)
            elif mode == "validator_uniform":
                weight = 1.0
            elif mode == "preference_only":
                polarity = 1.0
                weight = float(confidence)
            elif mode == "top_outcome":
                weight = 1.0
            elif mode == "positive_only" and not candidate.good:
                continue
            entities.append(ReasoningEntity(positions[state_id], candidate.schema, polarity, weight, artifact.model_id, state_id))
    if mode == "shuffled_labels":
        polarities = np.asarray([e.polarity for e in entities])
        stable_rng("label-shuffle", artifact.model_id, seed).shuffle(polarities)
        entities = [
            ReasoningEntity(e.position, e.schema, float(p), e.confidence, e.source, e.state_id)
            for e, p in zip(entities, polarities)
        ]
    return entities


def make_symbolic_entities(
    records: Mapping[str, GroundedState], positions: Mapping[str, np.ndarray]
) -> List[ReasoningEntity]:
    return [
        ReasoningEntity(positions[record.state_id], candidate.schema, 1.0 if candidate.good else -1.0, 1.0, "symbolic", record.state_id)
        for record in records.values()
        if record.split == "train" and record.state_id in positions
        for candidate in record.candidates
    ]


def choose(record: GroundedState, target_scores: Sequence[float], result: FieldResult | None, beta: float, gate: float) -> int:
    combined = np.asarray(target_scores, dtype=float).copy()
    if result is not None and result.nearest_distance <= gate and result.confidence >= 0.002:
        normalizer = max(max((abs(v) for v in result.scores.values()), default=0.0), 1e-6)
        for index, candidate in enumerate(record.candidates):
            combined[index] += beta * result.scores.get(candidate.schema, 0.0) / normalizer
    return int(np.argmax(combined))


def outcomes(
    records: Mapping[str, GroundedState], target: CaptureArtifact, target_positions: Mapping[str, np.ndarray],
    field: ConfigurableField | None, beta: float, gate: float, split: str,
) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for state_id, scores in zip(target.state_ids, target.action_scores):
        record = records.get(state_id)
        if record is None or record.split != split or state_id not in target_positions:
            continue
        query = field.query(target_positions[state_id], state_id if split == "train" else None) if field else None
        selected = choose(record, scores, query, beta, gate)
        result[state_id] = int(record.candidates[selected].good)
    return result


def cached_queries(
    records: Mapping[str, GroundedState],
    target: CaptureArtifact,
    target_positions: Mapping[str, np.ndarray],
    field: ConfigurableField,
    split: str,
) -> Dict[str, FieldResult]:
    return {
        state_id: field.query(target_positions[state_id], state_id if split == "train" else None)
        for state_id in target.state_ids
        if state_id in records and records[state_id].split == split and state_id in target_positions
    }


def outcomes_from_queries(
    records: Mapping[str, GroundedState],
    target: CaptureArtifact,
    queries: Mapping[str, FieldResult],
    beta: float,
    gate: float,
) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for state_id, scores in zip(target.state_ids, target.action_scores):
        if state_id not in queries:
            continue
        record = records[state_id]
        selected = choose(record, scores, queries[state_id], beta, gate)
        result[state_id] = int(record.candidates[selected].good)
    return result


def evaluate_arm(
    arm: Arm, seed: int, records_list: Sequence[GroundedState], artifacts: Mapping[str, CaptureArtifact],
    fitted_positions: Mapping[str, Mapping[str, np.ndarray]], rmses: Mapping[str, Mapping[str, float]],
) -> Dict[str, object]:
    records = {r.state_id: r for r in records_list}
    selected = [artifacts[name] for name in arm.sources]
    position_sets: Dict[str, Mapping[str, np.ndarray]] = {}
    for name in (*arm.sources, "target"):
        artifact = artifacts[name]
        if arm.position_mode == "symbolic":
            position_sets[name] = symbolic_positions(records, artifact)
        elif arm.position_mode == "random":
            position_sets[name] = random_positions(artifact)
        elif arm.position_mode == "shuffled":
            position_sets[name] = shuffled_positions(fitted_positions[name], artifact.model_id, seed)
        else:
            position_sets[name] = fitted_positions[name]
    if arm.symbolic_entities:
        entities = make_symbolic_entities(records, position_sets["target"])
    else:
        entities = []
        for name, artifact in zip(arm.sources, selected):
            entities.extend(make_entities(records, artifact, position_sets[name], arm.evidence_mode, seed))
    if arm.entity_fraction < 1.0:
        train_problems = sorted(
            {r.problem_id for r in records.values() if r.split == "train"},
            key=lambda problem_id: hashlib.sha256(f"{seed}|{problem_id}".encode()).digest(),
        )
        keep_count = max(1, round(len(train_problems) * arm.entity_fraction))
        allowed_problems = set(train_problems[:keep_count])
        allowed_states = {r.state_id for r in records.values() if r.problem_id in allowed_problems}
        entities = [entity for entity in entities if entity.state_id in allowed_states]
    field = ConfigurableField(entities, arm.dynamics_rounds, arm.provenance_bonus, arm.relational_messages)
    target = artifacts["target"]
    target_positions = position_sets["target"]
    train_queries = cached_queries(records, target, target_positions, field, "train")
    nearest = [result.nearest_distance for result in train_queries.values()]
    gate = float(np.quantile(nearest, 0.90)) if nearest else float("inf")
    train_scores = {
        beta: np.mean(list(outcomes_from_queries(records, target, train_queries, beta, gate).values()))
        for beta in BETA_GRID
    }
    beta = max(BETA_GRID, key=lambda value: (train_scores[value], -value))
    if arm.gate_mode == "ungated":
        gate = float("inf")
    baseline = outcomes(records, target, target_positions, None, 0.0, gate, "test")
    test_queries = cached_queries(records, target, target_positions, field, "test")
    guided = outcomes_from_queries(records, target, test_queries, beta, gate)
    ids = sorted(set(baseline) & set(guided))
    return {
        "name": arm.name,
        "seed": seed,
        "beta": beta,
        "gate_distance": gate,
        "entities": len(entities),
        "baseline": {i: baseline[i] for i in ids},
        "guided": {i: guided[i] for i in ids},
        "projector_rmse": dict(rmses) if arm.position_mode == "activation" else None,
    }


def clustered_statistics(runs: Sequence[Mapping[str, object]], records_by_seed: Mapping[int, Mapping[str, GroundedState]]) -> Dict[str, object]:
    state_baseline: List[int] = []
    state_guided: List[int] = []
    problem_deltas: List[float] = []
    per_seed: List[Dict[str, float | int]] = []
    for run in runs:
        seed = int(run["seed"])
        baseline = run["baseline"]
        guided = run["guided"]
        assert isinstance(baseline, dict) and isinstance(guided, dict)
        ids = sorted(baseline)
        b = np.asarray([baseline[i] for i in ids], dtype=float)
        g = np.asarray([guided[i] for i in ids], dtype=float)
        state_baseline.extend(map(int, b))
        state_guided.extend(map(int, g))
        grouped: Dict[str, List[float]] = {}
        for state_id, delta in zip(ids, g - b):
            grouped.setdefault(records_by_seed[seed][state_id].problem_id, []).append(float(delta))
        seed_problem_deltas = [float(np.mean(values)) for values in grouped.values()]
        problem_deltas.extend(seed_problem_deltas)
        per_seed.append({
            "seed": seed,
            "states": len(ids),
            "problems": len(grouped),
            "baseline": float(b.mean()),
            "guided": float(g.mean()),
            "state_delta": float((g - b).mean()),
            "problem_delta": float(np.mean(seed_problem_deltas)),
        })
    b = np.asarray(state_baseline, dtype=float)
    g = np.asarray(state_guided, dtype=float)
    deltas = g - b
    clusters = np.asarray(problem_deltas, dtype=float)
    rng = stable_rng("cluster-bootstrap", runs[0]["name"])
    samples = rng.choice(clusters, size=(10000, len(clusters)), replace=True).mean(axis=1)
    helped = int(np.sum(deltas > 0))
    harmed = int(np.sum(deltas < 0))
    return {
        "states": len(deltas),
        "problems": len(clusters),
        "baseline_accuracy": float(b.mean()),
        "guided_accuracy": float(g.mean()),
        "state_weighted_delta": float(deltas.mean()),
        "problem_weighted_delta": float(clusters.mean()),
        "problem_clustered_bootstrap_95_interval": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
        "helped_states": helped,
        "harmed_states": harmed,
        "all_seed_deltas_positive": all(float(x["state_delta"]) > 0 for x in per_seed),
        "per_seed": per_seed,
    }


def run(seeds: Sequence[int], output: Path, arms: Sequence[Arm] = ARMS) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    details_dir = output.parent / "details"
    details_dir.mkdir(parents=True, exist_ok=True)
    records_by_seed: Dict[int, Dict[str, GroundedState]] = {}
    arm_runs: Dict[str, List[Dict[str, object]]] = {arm.name: [] for arm in arms}
    started = time.time()
    for seed in seeds:
        records_list = load_dataset(HOME / "datasets" / f"countdown-400-seed-{seed}.jsonl")
        records = {r.state_id: r for r in records_list}
        records_by_seed[seed] = records
        root = HOME / "captures" / f"batch-400-seed-{seed}"
        artifacts = {name: CaptureArtifact.load(root / directory) for name, directory in MODELS.items()}
        fitted: Dict[str, Mapping[str, np.ndarray]] = {}
        rmses: Dict[str, Mapping[str, float]] = {}
        for name, artifact in artifacts.items():
            fitted[name], rmses[name] = activation_positions(records, artifact)
        for arm in arms:
            print(json.dumps({"event": "arm_start", "seed": seed, "arm": arm.name}), flush=True)
            result = evaluate_arm(arm, seed, records_list, artifacts, fitted, rmses)
            arm_runs[arm.name].append(result)
            detail = details_dir / f"seed-{seed}-{arm.name}.json"
            detail.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps({"event": "arm_complete", "seed": seed, "arm": arm.name}), flush=True)
    summary = {
        "complete": True,
        "seeds": list(seeds),
        "arms": {name: clustered_statistics(runs, records_by_seed) for name, runs in arm_runs.items()},
        "started_at": started,
        "finished_at": time.time(),
    }
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", "output": str(output), "elapsed_seconds": time.time() - started}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 43, 47, 53, 59])
    parser.add_argument("--output", type=Path, default=HOME / "ablation-runs" / "mechanism-isolation-v1" / "summary.json")
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    selected = ARMS
    if args.arms:
        requested = set(args.arms)
        selected = tuple(arm for arm in ARMS if arm.name in requested)
        missing = requested - {arm.name for arm in selected}
        if missing:
            parser.error(f"unknown arms: {', '.join(sorted(missing))}")
    run(args.seeds, args.output, selected)


if __name__ == "__main__":
    main()
