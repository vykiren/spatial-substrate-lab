from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .capture import CaptureArtifact
from .domain import GroundedState, state_features


class RidgeProjector:
    def __init__(self, ridge: float = 1e-2) -> None:
        self.ridge = ridge
        self.weights: np.ndarray | None = None

    def fit(self, activations: np.ndarray, targets: np.ndarray) -> None:
        design = np.concatenate([activations.astype(np.float64), np.ones((len(activations), 1))], axis=1)
        # Use the dual ridge solution because hidden width usually exceeds the
        # number of grounded anchor states.
        kernel = design @ design.T
        self.weights = design.T @ np.linalg.solve(
            kernel + self.ridge * np.eye(kernel.shape[0]),
            targets.astype(np.float64),
        )

    def project(self, activations: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Projector is not fitted")
        design = np.concatenate([activations.astype(np.float64), np.ones((len(activations), 1))], axis=1)
        return (design @ self.weights).astype(np.float32)


@dataclass(frozen=True)
class ReasoningEntity:
    position: np.ndarray
    schema: str
    polarity: float
    confidence: float
    source: str
    state_id: str


@dataclass
class FieldResult:
    scores: Dict[str, float]
    nearest_distance: float
    confidence: float


class SpatialField:
    def __init__(self, entities: Sequence[ReasoningEntity], k: int = 24) -> None:
        if not entities:
            raise ValueError("Spatial field requires at least one entity")
        self.entities = list(entities)
        self.k = k
        self.positions = np.stack([entity.position for entity in entities]).astype(np.float32)

    @staticmethod
    def _parts(schema: str) -> Tuple[str, str]:
        pieces = schema.split(":")
        return pieces[0], ":".join(pieces[1:3])

    def query(
        self,
        position: np.ndarray,
        dynamic: bool = True,
        exclude_state_id: str | None = None,
    ) -> FieldResult:
        distances = np.linalg.norm(self.positions - position[None, :], axis=1)
        order = np.argsort(distances)
        if exclude_state_id is not None:
            order = np.asarray(
                [index for index in order if self.entities[int(index)].state_id != exclude_state_id],
                dtype=int,
            )
        indices = order[: min(self.k, len(order))]
        if len(indices) == 0:
            return FieldResult(scores={}, nearest_distance=float("inf"), confidence=0.0)
        local_distances = distances[indices]
        scale = max(float(np.median(local_distances)), 0.05)
        weights = np.exp(-0.5 * (local_distances / scale) ** 2)
        scores: Dict[str, float] = {}
        provenance: Dict[str, set[str]] = {}
        for weight, index in zip(weights, indices):
            entity = self.entities[int(index)]
            contribution = float(weight) * entity.polarity * entity.confidence
            scores[entity.schema] = scores.get(entity.schema, 0.0) + contribution
            provenance.setdefault(entity.schema, set()).add(entity.source)
        if dynamic and scores:
            # Three rounds of lightweight relational dynamics: identical
            # operators and operand-rank relations exchange support, while
            # negative entities continue to inhibit their exact schema.
            for _ in range(3):
                updated = dict(scores)
                for schema, value in scores.items():
                    operation, ranks = self._parts(schema)
                    neighbor_signal = 0.0
                    for other, other_value in scores.items():
                        if other == schema:
                            continue
                        other_operation, other_ranks = self._parts(other)
                        if operation == other_operation:
                            neighbor_signal += 0.055 * other_value
                        if ranks == other_ranks:
                            neighbor_signal += 0.035 * other_value
                    diversity = len(provenance.get(schema, set()))
                    updated[schema] = 0.82 * value + neighbor_signal + 0.04 * math.log1p(diversity)
                scores = updated
        magnitudes = sorted((abs(value) for value in scores.values()), reverse=True)
        margin = magnitudes[0] - magnitudes[1] if len(magnitudes) > 1 else (magnitudes[0] if magnitudes else 0.0)
        confidence = margin / (1.0 + (magnitudes[0] if magnitudes else 0.0))
        return FieldResult(scores=scores, nearest_distance=float(local_distances[0]), confidence=float(confidence))


@dataclass
class EvaluationResult:
    metrics: Dict[str, float]
    paired_comparisons: Dict[str, Dict[str, float | int | List[float]]]
    projector_rmse: Dict[str, Dict[str, float]]
    entity_count: int
    positive_entities: int
    negative_entities: int
    gate_distance: float
    beta_static: float
    beta_dynamic: float


def _artifact_rows(artifact: CaptureArtifact) -> Dict[str, int]:
    return {state_id: index for index, state_id in enumerate(artifact.state_ids)}


def _fit_projector(
    records_by_id: Mapping[str, GroundedState], artifact: CaptureArtifact
) -> Tuple[RidgeProjector, Dict[str, np.ndarray], Dict[str, float]]:
    rows = _artifact_rows(artifact)
    train_ids = [
        state_id
        for state_id in artifact.state_ids
        if state_id in records_by_id and records_by_id[state_id].split == "train"
    ]
    if len(train_ids) < 8:
        raise ValueError(f"{artifact.model_id} has only {len(train_ids)} grounded training states")
    indices = [rows[state_id] for state_id in train_ids]
    targets = np.asarray([state_features(records_by_id[state_id]) for state_id in train_ids], dtype=np.float32)
    projector = RidgeProjector()
    projector.fit(artifact.activations[indices], targets)
    all_positions = projector.project(artifact.activations)
    positions = {state_id: all_positions[index] for index, state_id in enumerate(artifact.state_ids)}
    fitted = projector.project(artifact.activations[indices])
    train_rmse = float(np.sqrt(np.mean(np.sum((fitted - targets) ** 2, axis=1))))
    test_ids = [
        state_id
        for state_id in artifact.state_ids
        if state_id in records_by_id and records_by_id[state_id].split == "test"
    ]
    if test_ids:
        test_indices = [rows[state_id] for state_id in test_ids]
        test_targets = np.asarray(
            [state_features(records_by_id[state_id]) for state_id in test_ids],
            dtype=np.float32,
        )
        test_fitted = projector.project(artifact.activations[test_indices])
        test_rmse = float(np.sqrt(np.mean(np.sum((test_fitted - test_targets) ** 2, axis=1))))
    else:
        test_rmse = float("nan")
    return projector, positions, {"train": train_rmse, "test": test_rmse}


def build_entities(
    records_by_id: Mapping[str, GroundedState],
    artifact: CaptureArtifact,
    positions: Mapping[str, np.ndarray],
) -> List[ReasoningEntity]:
    entities: List[ReasoningEntity] = []
    for state_id, scores in zip(artifact.state_ids, artifact.action_scores):
        record = records_by_id.get(state_id)
        if record is None or record.split != "train" or state_id not in positions:
            continue
        if len(scores) != len(record.candidates) or not scores:
            continue
        raw = np.asarray(scores, dtype=float)
        preference = np.exp(raw - np.max(raw))
        preference /= max(float(preference.sum()), 1e-12)
        relative = preference / max(float(preference.max()), 1e-12)
        for candidate, confidence in zip(record.candidates, relative):
            entities.append(
                ReasoningEntity(
                    position=positions[state_id],
                    schema=candidate.schema,
                    polarity=1.0 if candidate.good else -1.0,
                    # A scored candidate is an observed experience even when
                    # its wording received low model likelihood. Preserve a
                    # grounded evidence floor; preference modulates, rather
                    # than erases, the validator outcome.
                    confidence=float(0.15 + 0.85 * confidence),
                    source=artifact.model_id,
                    state_id=state_id,
                )
            )
    return entities


def _schema_permutation(schemas: Iterable[str], seed: int = 17) -> Dict[str, str]:
    unique = sorted(set(schemas))
    if len(unique) < 2:
        return {schema: schema for schema in unique}
    digest = hashlib.sha256(str(seed).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    shuffled = unique.copy()
    while True:
        rng.shuffle(shuffled)
        if any(a != b for a, b in zip(unique, shuffled)):
            break
    return dict(zip(unique, shuffled))


def _choose(
    record: GroundedState,
    target_scores: Sequence[float],
    field: FieldResult | None,
    beta: float,
    gate_distance: float,
    permutation: Mapping[str, str] | None = None,
) -> int:
    combined = np.asarray(target_scores, dtype=float).copy()
    if field is not None and field.nearest_distance <= gate_distance and field.confidence >= 0.002:
        field_scores = field.scores
        if permutation:
            field_scores = {permutation.get(schema, schema): value for schema, value in field_scores.items()}
        normalizer = max(max((abs(value) for value in field_scores.values()), default=0.0), 1e-6)
        for index, candidate in enumerate(record.candidates):
            combined[index] += beta * field_scores.get(candidate.schema, 0.0) / normalizer
    return int(np.argmax(combined))


def _outcomes(
    records: Sequence[GroundedState],
    target: CaptureArtifact,
    positions: Mapping[str, np.ndarray],
    field: SpatialField | None,
    beta: float,
    gate_distance: float,
    dynamic: bool,
    split: str,
    permutation: Mapping[str, str] | None = None,
) -> List[int]:
    by_id = {record.state_id: record for record in records}
    outcomes: List[int] = []
    for state_id, scores in zip(target.state_ids, target.action_scores):
        record = by_id.get(state_id)
        if record is None or record.split != split or state_id not in positions:
            continue
        result = (
            field.query(
                positions[state_id],
                dynamic=dynamic,
                exclude_state_id=state_id if split == "train" else None,
            )
            if field
            else None
        )
        chosen = _choose(record, scores, result, beta, gate_distance, permutation)
        outcomes.append(int(record.candidates[chosen].good))
    return outcomes


def _accuracy(
    records: Sequence[GroundedState],
    target: CaptureArtifact,
    positions: Mapping[str, np.ndarray],
    field: SpatialField | None,
    beta: float,
    gate_distance: float,
    dynamic: bool,
    split: str,
    permutation: Mapping[str, str] | None = None,
) -> float:
    outcomes = _outcomes(
        records,
        target,
        positions,
        field,
        beta,
        gate_distance,
        dynamic,
        split,
        permutation,
    )
    return float(np.mean(outcomes)) if outcomes else 0.0


def _paired_comparison(baseline: Sequence[int], guided: Sequence[int], seed: int = 17) -> Dict[str, float | int | List[float]]:
    if len(baseline) != len(guided):
        raise ValueError("Paired outcomes have different lengths")
    baseline_array = np.asarray(baseline, dtype=float)
    guided_array = np.asarray(guided, dtype=float)
    deltas = guided_array - baseline_array
    helped = int(np.sum(deltas > 0))
    harmed = int(np.sum(deltas < 0))
    unchanged = int(np.sum(deltas == 0))
    rng = np.random.default_rng(seed)
    if len(deltas):
        samples = rng.choice(deltas, size=(5000, len(deltas)), replace=True).mean(axis=1)
        interval = [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
    else:
        interval = [0.0, 0.0]
    discordant = helped + harmed
    if discordant:
        tail = sum(math.comb(discordant, k) for k in range(min(helped, harmed) + 1)) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    else:
        p_value = 1.0
    return {
        "states": len(deltas),
        "absolute_delta": float(deltas.mean()) if len(deltas) else 0.0,
        "bootstrap_95_interval": interval,
        "helped": helped,
        "harmed": harmed,
        "unchanged": unchanged,
        "mcnemar_exact_p": float(p_value),
    }


def evaluate(
    records: Sequence[GroundedState],
    sources: Sequence[CaptureArtifact],
    target: CaptureArtifact,
) -> EvaluationResult:
    records_by_id = {record.state_id: record for record in records}
    projector_rmse: Dict[str, Dict[str, float]] = {}
    all_entities: List[ReasoningEntity] = []
    for source in sources:
        _, positions, rmse = _fit_projector(records_by_id, source)
        projector_rmse[source.model_id] = rmse
        all_entities.extend(build_entities(records_by_id, source, positions))
    _, target_positions, target_rmse = _fit_projector(records_by_id, target)
    projector_rmse[target.model_id] = target_rmse
    field = SpatialField(all_entities)

    train_target_ids = [
        state_id
        for state_id in target.state_ids
        if state_id in target_positions
        and state_id in records_by_id
        and records_by_id[state_id].split == "train"
    ]
    nearest = [
        field.query(target_positions[state_id], dynamic=False, exclude_state_id=state_id).nearest_distance
        for state_id in train_target_ids
    ]
    gate_distance = float(np.quantile(nearest, 0.90)) if nearest else float("inf")
    beta_grid = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    beta_static = max(
        beta_grid,
        key=lambda beta: _accuracy(records, target, target_positions, field, beta, gate_distance, False, "train"),
    )
    beta_dynamic = max(
        beta_grid,
        key=lambda beta: _accuracy(records, target, target_positions, field, beta, gate_distance, True, "train"),
    )
    permutation = _schema_permutation(entity.schema for entity in all_entities)
    outcome_sets = {
        "target_baseline": _outcomes(records, target, target_positions, None, 0.0, gate_distance, False, "test"),
        "static_substrate": _outcomes(records, target, target_positions, field, beta_static, gate_distance, False, "test"),
        "dynamic_substrate": _outcomes(records, target, target_positions, field, beta_dynamic, gate_distance, True, "test"),
        "shuffled_control": _outcomes(
            records,
            target,
            target_positions,
            field,
            beta_dynamic,
            gate_distance,
            True,
            "test",
            permutation,
        ),
    }
    metrics = {name: float(np.mean(values)) if values else 0.0 for name, values in outcome_sets.items()}
    paired_comparisons = {
        name: _paired_comparison(outcome_sets["target_baseline"], values)
        for name, values in outcome_sets.items()
        if name != "target_baseline"
    }
    return EvaluationResult(
        metrics=metrics,
        paired_comparisons=paired_comparisons,
        projector_rmse=projector_rmse,
        entity_count=len(all_entities),
        positive_entities=sum(entity.polarity > 0 for entity in all_entities),
        negative_entities=sum(entity.polarity < 0 for entity in all_entities),
        gate_distance=gate_distance,
        beta_static=beta_static,
        beta_dynamic=beta_dynamic,
    )
