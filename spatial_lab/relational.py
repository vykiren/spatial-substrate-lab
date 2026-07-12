from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Sequence

import numpy as np

from .capture import CaptureArtifact
from .domain import GroundedState
from .substrate import RidgeProjector


OPERATIONS = ("add", "subtract", "multiply", "divide")
RANK_PAIRS = tuple((left, right) for left in range(4) for right in range(left + 1, 4))
AFFORDANCE_SLOTS = tuple((operation, pair) for operation in OPERATIONS for pair in RANK_PAIRS)


def signed_log_ratio(value: float, reference: float) -> float:
    """Bound a multiplicative relation to [-1, 1] without an absolute scale."""
    value = max(float(value), 1e-6)
    reference = max(float(reference), 1e-6)
    return float(math.tanh(0.5 * math.log(value / reference)))


def global_relational_features(state: GroundedState) -> np.ndarray:
    """Describe a state through ratios, ranks, and normalized separations."""
    values = list(sorted(state.numbers))[:4]
    padded = values + [0] * (4 - len(values))
    maximum = max(max(values, default=1), 1)
    target = max(state.target, 1)
    present = [value for value in padded if value > 0]
    features = [value / maximum for value in padded]
    features.extend(signed_log_ratio(value, target) if value > 0 else 0.0 for value in padded)
    features.extend(
        [
            len(values) / 4.0,
            float(state.target in state.numbers),
            signed_log_ratio(target, maximum),
            (sum(present) / max(len(present), 1)) / maximum,
            min(present, default=0) / maximum,
            float(np.std(present)) / maximum if present else 0.0,
        ]
    )
    for left, right in RANK_PAIRS:
        a, b = padded[left], padded[right]
        features.append(abs(a - b) / maximum if a > 0 and b > 0 else 0.0)
    for left, right in RANK_PAIRS:
        a, b = padded[left], padded[right]
        features.append(min(a, b) / max(a, b) if a > 0 and b > 0 else 0.0)
    return np.asarray(features, dtype=np.float32)


def _candidate_slot(candidate_schema: str) -> tuple[str, tuple[int, int]] | None:
    pieces = candidate_schema.split(":")
    if len(pieces) < 3 or pieces[0] not in OPERATIONS:
        return None
    try:
        pair = tuple(sorted((int(pieces[1][1:]), int(pieces[2][1:]))))
    except (ValueError, IndexError):
        return None
    if pair not in RANK_PAIRS:
        return None
    return pieces[0], pair  # type: ignore[return-value]


def affordance_relational_features(state: GroundedState) -> np.ndarray:
    """Add validator-free operation affordances to the normalized state geometry.

    Each operation/rank pair receives an availability bit and a bounded signed
    log relation between its immediate result and the target. No candidate's
    `good` label is read, so test-time coordinates do not solve the puzzle.
    """
    availability = np.zeros(len(AFFORDANCE_SLOTS), dtype=np.float32)
    relation = np.zeros(len(AFFORDANCE_SLOTS), dtype=np.float32)
    best_distance = np.full(len(AFFORDANCE_SLOTS), np.inf, dtype=np.float32)
    slot_index = {slot: index for index, slot in enumerate(AFFORDANCE_SLOTS)}
    for candidate in state.candidates:
        slot = _candidate_slot(candidate.schema)
        if slot is None:
            continue
        index = slot_index[slot]
        value = signed_log_ratio(candidate.result, state.target)
        if abs(value) < best_distance[index]:
            availability[index] = 1.0
            relation[index] = value
            best_distance[index] = abs(value)
    return np.concatenate([global_relational_features(state), availability, relation]).astype(np.float32)


FEATURES: Mapping[str, Callable[[GroundedState], np.ndarray]] = {
    "global": global_relational_features,
    "affordance": affordance_relational_features,
}


@dataclass(frozen=True)
class RelationalNormalizer:
    mean: np.ndarray
    scale: np.ndarray
    clip: float = 6.0

    @classmethod
    def fit(
        cls,
        states: Sequence[GroundedState],
        feature_function: Callable[[GroundedState], np.ndarray],
    ) -> "RelationalNormalizer":
        matrix = np.stack([feature_function(state) for state in states]).astype(np.float32)
        return cls(matrix.mean(axis=0), np.maximum(matrix.std(axis=0), 0.10))

    def transform(self, values: np.ndarray) -> np.ndarray:
        normalized = (values.astype(np.float32) - self.mean) / self.scale
        return np.clip(normalized, -self.clip, self.clip).astype(np.float32)


def fit_normalizer(
    records: Sequence[GroundedState], kind: str
) -> tuple[Callable[[GroundedState], np.ndarray], RelationalNormalizer]:
    feature_function = FEATURES[kind]
    train = [record for record in records if record.split == "train"]
    if not train:
        raise ValueError("relational normalizer requires training states")
    return feature_function, RelationalNormalizer.fit(train, feature_function)


def exact_relational_positions(
    records: Mapping[str, GroundedState],
    artifact: CaptureArtifact,
    feature_function: Callable[[GroundedState], np.ndarray],
    normalizer: RelationalNormalizer,
) -> Dict[str, np.ndarray]:
    return {
        state_id: normalizer.transform(feature_function(records[state_id]))
        for state_id in artifact.state_ids
        if state_id in records
    }


def activation_relational_positions(
    records: Mapping[str, GroundedState],
    artifact: CaptureArtifact,
    feature_function: Callable[[GroundedState], np.ndarray],
    normalizer: RelationalNormalizer,
) -> tuple[Dict[str, np.ndarray], Dict[str, float]]:
    rows = {state_id: index for index, state_id in enumerate(artifact.state_ids)}
    train_ids = [
        state_id
        for state_id in artifact.state_ids
        if state_id in records and records[state_id].split == "train"
    ]
    if len(train_ids) < 8:
        raise ValueError(f"{artifact.model_id} has only {len(train_ids)} relational anchors")
    train_indices = [rows[state_id] for state_id in train_ids]
    targets = np.stack(
        [normalizer.transform(feature_function(records[state_id])) for state_id in train_ids]
    )
    projector = RidgeProjector()
    projector.fit(artifact.activations[train_indices], targets)
    projected = projector.project(artifact.activations)
    positions = {state_id: projected[index] for index, state_id in enumerate(artifact.state_ids)}
    rmse: Dict[str, float] = {}
    for split in ("train", "test"):
        ids = [
            state_id
            for state_id in artifact.state_ids
            if state_id in records and records[state_id].split == split
        ]
        if not ids:
            rmse[split] = float("nan")
            continue
        observed = np.stack([positions[state_id] for state_id in ids])
        expected = np.stack(
            [normalizer.transform(feature_function(records[state_id])) for state_id in ids]
        )
        rmse[split] = float(np.sqrt(np.mean(np.sum((observed - expected) ** 2, axis=1))))
    return positions, rmse
