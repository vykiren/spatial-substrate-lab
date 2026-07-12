from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .domain import GroundedState, Numbers, canonical_numbers, labeled_candidates
from .relational import RelationalNormalizer, global_relational_features


@lru_cache(maxsize=None)
def shortest_steps(numbers: Numbers, target: int) -> int | None:
    numbers = canonical_numbers(numbers)
    if target in numbers:
        return 0
    if len(numbers) <= 1:
        return None
    distances = [shortest_steps(candidate.next_numbers, target) for candidate in labeled_candidates(numbers, target)]
    reachable = [distance for distance in distances if distance is not None]
    return 1 + min(reachable) if reachable else None


def state_for_numbers(
    numbers: Numbers,
    target: int,
    state_id: str,
    problem_id: str,
    split: str,
    depth: int,
) -> GroundedState:
    numbers = canonical_numbers(numbers)
    candidates = () if target in numbers or len(numbers) <= 1 else labeled_candidates(numbers, target)
    return GroundedState(state_id, problem_id, split, numbers, target, depth, candidates)


def reachable_graph(initial: GroundedState) -> List[GroundedState]:
    """Enumerate the finite arithmetic DAG rooted at one four-number state."""
    seen = {initial.numbers}
    queue = deque([(initial.numbers, 0)])
    output: List[GroundedState] = []
    while queue:
        numbers, depth = queue.popleft()
        digest = hashlib.sha1(f"{initial.problem_id}|{numbers}|{initial.target}".encode()).hexdigest()[:12]
        state = state_for_numbers(
            numbers,
            initial.target,
            f"graph-{initial.problem_id}-{digest}",
            initial.problem_id,
            "train",
            depth,
        )
        output.append(state)
        for candidate in state.candidates:
            if candidate.next_numbers not in seen:
                seen.add(candidate.next_numbers)
                queue.append((candidate.next_numbers, depth + 1))
    return output


@dataclass(frozen=True)
class SuccessorEstimate:
    potential: float
    solvability: float
    nearest_distance: float
    support: float


class SuccessorValueField:
    """An indexed spatial field over counterfactual successor states."""

    def __init__(
        self,
        states: Sequence[GroundedState],
        normalizer: RelationalNormalizer,
        k: int = 48,
        shuffle_values: bool = False,
        seed: int = 17,
    ) -> None:
        if not states:
            raise ValueError("successor field requires training states")
        self.normalizer = normalizer
        self.k = min(k, len(states))
        self.positions = np.stack(
            [normalizer.transform(global_relational_features(state)) for state in states]
        ).astype(np.float32)
        potentials = []
        solvability = []
        for state in states:
            distance = shortest_steps(state.numbers, state.target)
            if distance is None:
                potentials.append(-1.0)
                solvability.append(0.0)
            else:
                potentials.append(0.78**distance)
                solvability.append(1.0)
        self.potentials = np.asarray(potentials, dtype=np.float32)
        self.solvability = np.asarray(solvability, dtype=np.float32)
        if shuffle_values:
            rng = np.random.default_rng(seed)
            permutation = rng.permutation(len(states))
            self.potentials = self.potentials[permutation]
            self.solvability = self.solvability[permutation]
        self.tree = cKDTree(self.positions)

    def position(self, state: GroundedState) -> np.ndarray:
        return self.normalizer.transform(global_relational_features(state))

    def query(self, state: GroundedState) -> SuccessorEstimate:
        position = self.position(state)
        distances, indices = self.tree.query(position, k=self.k)
        distances = np.atleast_1d(distances).astype(np.float64)
        indices = np.atleast_1d(indices).astype(int)
        scale = max(float(np.median(distances)), 0.10)
        weights = np.exp(-0.5 * (distances / scale) ** 2)
        total = max(float(weights.sum()), 1e-12)
        potential = float(np.dot(weights, self.potentials[indices]) / total)
        solvability = float(np.dot(weights, self.solvability[indices]) / total)
        support = float(total / len(weights))
        return SuccessorEstimate(potential, solvability, float(distances[0]), support)

    def candidate_estimates(self, state: GroundedState) -> List[SuccessorEstimate]:
        estimates = []
        for index, candidate in enumerate(state.candidates):
            successor = state_for_numbers(
                candidate.next_numbers,
                state.target,
                f"{state.state_id}:candidate-{index}",
                state.problem_id,
                state.split,
                state.depth + 1,
            )
            if state.target in successor.numbers:
                estimates.append(SuccessorEstimate(1.0, 1.0, 0.0, 1.0))
            else:
                estimates.append(self.query(successor))
        return estimates


def expanded_training_memory(records: Sequence[GroundedState]) -> List[GroundedState]:
    initials = [record for record in records if record.split == "train" and record.depth == 0]
    unique: Dict[Tuple[Numbers, int], GroundedState] = {}
    for initial in initials:
        for state in reachable_graph(initial):
            unique.setdefault((state.numbers, state.target), state)
    return list(unique.values())
