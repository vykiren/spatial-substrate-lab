from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


State = Tuple[int, int]
Action = str

ACTIONS: Mapping[Action, State] = {
    "N": (0, -1),
    "S": (0, 1),
    "W": (-1, 0),
    "E": (1, 0),
}


class Maze:
    width = 19
    height = 15
    goal: State = (17, 7)

    def __init__(self) -> None:
        walls = set()
        walls.update((6, y) for y in range(self.height) if y not in {2, 12})
        walls.update((12, y) for y in range(self.height) if y != 7)
        # Leave (11, 7) open so the gap at (12, 7) is reachable from the left.
        walls.update((x, 7) for x in range(1, 11) if x not in {3, 9})
        self.walls = walls

    def free(self, state: State) -> bool:
        x, y = state
        return (
            0 <= x < self.width
            and 0 <= y < self.height
            and state not in self.walls
        )

    def step(self, state: State, action: Action) -> Tuple[State, bool]:
        dx, dy = ACTIONS[action]
        nxt = (state[0] + dx, state[1] + dy)
        if not self.free(nxt):
            return state, False
        return nxt, True

    def states(self) -> List[State]:
        return [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if self.free((x, y))
        ]

    def shortest_path(
        self, start: State, action_order: Sequence[Action]
    ) -> Optional[List[Tuple[State, Action, State]]]:
        queue = deque([start])
        parent: Dict[State, Tuple[State, Action]] = {}
        seen = {start}
        while queue:
            state = queue.popleft()
            if state == self.goal:
                break
            for action in action_order:
                nxt, valid = self.step(state, action)
                if valid and nxt not in seen:
                    seen.add(nxt)
                    parent[nxt] = (state, action)
                    queue.append(nxt)
        if self.goal not in seen:
            return None
        path: List[Tuple[State, Action, State]] = []
        cursor = self.goal
        while cursor != start:
            previous, action = parent[cursor]
            path.append((previous, action, cursor))
            cursor = previous
        path.reverse()
        return path


class SyntheticModelSpace:
    """A nonlinear, model-specific latent coordinate system."""

    def __init__(self, rng: np.random.Generator, latent_dim: int = 10) -> None:
        # The spaces are independently rotated and mildly nonlinear, but still
        # alignable by a lightweight projector in this first toy experiment.
        self.matrix = rng.normal(0.0, 0.45, size=(7, latent_dim))
        self.bias = rng.normal(0.0, 0.10, size=(latent_dim,))
        self.rng = rng

    @staticmethod
    def features(state: State) -> np.ndarray:
        x = state[0] / 18.0
        y = state[1] / 14.0
        return np.asarray([x, y, x * y, x * x, y * y, math.sin(math.pi * x), 1.0])

    def encode(self, state: State, noise: float = 0.006) -> np.ndarray:
        raw = np.tanh(self.features(state) @ self.matrix + self.bias)
        return raw + self.rng.normal(0.0, noise, size=raw.shape)


class GroundedProjector:
    """Ridge projection from a model-specific latent into shared XY space."""

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge
        self.weights: Optional[np.ndarray] = None

    def fit(self, latent: np.ndarray, states: Sequence[State]) -> None:
        design = np.concatenate([latent, np.ones((latent.shape[0], 1))], axis=1)
        targets = np.asarray(states, dtype=float)
        eye = np.eye(design.shape[1])
        eye[-1, -1] = 0.0
        self.weights = np.linalg.solve(
            design.T @ design + self.ridge * eye,
            design.T @ targets,
        )

    def project(self, latent: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Projector has not been fitted")
        design = np.concatenate([latent, np.ones((latent.shape[0], 1))], axis=1)
        return design @ self.weights


@dataclass
class TransitionEntity:
    position: np.ndarray
    state: State
    action: Action
    next_state: State
    source: str
    success: float = 1.0


@dataclass
class FailureEntity:
    position: np.ndarray
    state: State
    action: Action
    source: str
    penalty: float = 1.0


class SpatialSubstrate:
    def __init__(self, maze: Maze) -> None:
        self.maze = maze
        self.transitions: List[TransitionEntity] = []
        self.failures: List[FailureEntity] = []
        self.edges: Dict[State, Dict[Action, Dict[State, float]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(float))
        )
        self.failure_weight: Dict[Tuple[State, Action], float] = defaultdict(float)
        self.source_support: Dict[Tuple[State, Action], set[str]] = defaultdict(set)
        self.node_position_sum: Dict[State, np.ndarray] = defaultdict(
            lambda: np.zeros(2, dtype=float)
        )
        self.node_position_count: Dict[State, int] = defaultdict(int)
        self.values: Dict[State, float] = {}

    def ingest_transition(self, entity: TransitionEntity) -> None:
        self.transitions.append(entity)
        self.edges[entity.state][entity.action][entity.next_state] += entity.success
        self.source_support[(entity.state, entity.action)].add(entity.source)
        self.node_position_sum[entity.state] += entity.position
        self.node_position_count[entity.state] += 1

    def ingest_failure(self, entity: FailureEntity) -> None:
        self.failures.append(entity)
        self.failure_weight[(entity.state, entity.action)] += entity.penalty
        self.node_position_sum[entity.state] += entity.position
        self.node_position_count[entity.state] += 1

    def node_position(self, state: State) -> np.ndarray:
        count = self.node_position_count[state]
        if count == 0:
            return np.asarray(state, dtype=float)
        return self.node_position_sum[state] / count

    def nearest_node(self, query: np.ndarray) -> Optional[State]:
        nodes = list(self.node_position_count)
        if not nodes:
            return None
        return min(nodes, key=lambda state: float(np.linalg.norm(self.node_position(state) - query)))

    def nearest_node_distance(self, query: np.ndarray) -> float:
        node = self.nearest_node(query)
        if node is None:
            return float("inf")
        return float(np.linalg.norm(self.node_position(node) - query))

    def propagate(self, rounds: int = 100, discount: float = 0.97) -> None:
        nodes = set(self.node_position_count) | {self.maze.goal}
        values = {node: 0.0 for node in nodes}
        values[self.maze.goal] = 1.0
        for _ in range(rounds):
            updated = dict(values)
            max_delta = 0.0
            for state in nodes:
                if state == self.maze.goal:
                    continue
                candidates = []
                for action, destinations in self.edges.get(state, {}).items():
                    total = sum(destinations.values())
                    expected = sum(
                        weight * values.get(nxt, 0.0)
                        for nxt, weight in destinations.items()
                    ) / max(total, 1e-9)
                    penalty = self.failure_weight[(state, action)]
                    confidence = total / (total + penalty + 1.0)
                    candidates.append(discount * expected * confidence)
                updated[state] = max(candidates, default=0.0)
                max_delta = max(max_delta, abs(updated[state] - values[state]))
            values = updated
            if max_delta < 1e-8:
                break
        self.values = values

    def static_action(self, query: np.ndarray, k: int = 7) -> Optional[Action]:
        if not self.transitions:
            return None
        nearest = sorted(
            self.transitions,
            key=lambda entity: float(np.linalg.norm(entity.position - query)),
        )[:k]
        votes: Dict[Action, float] = defaultdict(float)
        for entity in nearest:
            distance = float(np.linalg.norm(entity.position - query))
            votes[entity.action] += entity.success / (0.2 + distance)
        return max(votes, key=votes.get, default=None)

    def dynamic_action(self, query: np.ndarray) -> Optional[Action]:
        state = self.nearest_node(query)
        if state is None:
            return None
        candidates: List[Tuple[float, Action]] = []
        for action, destinations in self.edges.get(state, {}).items():
            support = sum(destinations.values())
            expected = sum(
                weight * self.values.get(nxt, 0.0)
                for nxt, weight in destinations.items()
            ) / max(support, 1e-9)
            failures = self.failure_weight[(state, action)]
            diversity = len(self.source_support[(state, action)])
            score = expected + 0.025 * math.log1p(support) + 0.02 * diversity - 0.12 * failures
            candidates.append((score, action))
        return max(candidates, default=(0.0, None))[1]


def fit_projector(
    model: SyntheticModelSpace,
    anchors: Sequence[State],
) -> GroundedProjector:
    latent = np.stack([model.encode(state) for state in anchors])
    projector = GroundedProjector()
    projector.fit(latent, anchors)
    return projector


def projector_rmse(
    model: SyntheticModelSpace,
    projector: GroundedProjector,
    states: Sequence[State],
) -> float:
    latent = np.stack([model.encode(state) for state in states])
    prediction = projector.project(latent)
    target = np.asarray(states, dtype=float)
    return float(np.sqrt(np.mean(np.sum((prediction - target) ** 2, axis=1))))


def build_source_substrate(
    maze: Maze,
    model: SyntheticModelSpace,
    projector: GroundedProjector,
    starts: Sequence[State],
    source_name: str,
    action_order: Sequence[Action],
) -> SpatialSubstrate:
    substrate = SpatialSubstrate(maze)
    for start in starts:
        path = maze.shortest_path(start, action_order)
        if path is None:
            continue
        for state, action, nxt in path:
            position = projector.project(model.encode(state)[None, :])[0]
            substrate.ingest_transition(
                TransitionEntity(position, state, action, nxt, source_name)
            )
            for blocked_action in ACTIONS:
                _, valid = maze.step(state, blocked_action)
                if not valid:
                    substrate.ingest_failure(
                        FailureEntity(position, state, blocked_action, source_name)
                    )
    substrate.propagate()
    return substrate


def merge_substrates(maze: Maze, parts: Iterable[SpatialSubstrate]) -> SpatialSubstrate:
    merged = SpatialSubstrate(maze)
    for part in parts:
        for entity in part.transitions:
            merged.ingest_transition(entity)
        for entity in part.failures:
            merged.ingest_failure(entity)
    merged.propagate()
    return merged


def local_greedy_action(maze: Maze, state: State) -> Optional[Action]:
    current = abs(state[0] - maze.goal[0]) + abs(state[1] - maze.goal[1])
    improving: List[Tuple[int, Action]] = []
    for action in ACTIONS:
        nxt, valid = maze.step(state, action)
        if not valid:
            continue
        distance = abs(nxt[0] - maze.goal[0]) + abs(nxt[1] - maze.goal[1])
        if distance < current:
            improving.append((distance, action))
    return min(improving, default=(0, None))[1]


def run_agent(
    maze: Maze,
    start: State,
    controller: str,
    target_model: SyntheticModelSpace,
    target_projector: GroundedProjector,
    substrate: Optional[SpatialSubstrate],
    action_permutation: Optional[Mapping[Action, Action]] = None,
    max_steps: int = 80,
) -> Tuple[bool, int]:
    state = start
    visited: Dict[State, int] = defaultdict(int)
    for step in range(max_steps):
        if state == maze.goal:
            return True, step
        if controller == "greedy":
            action = local_greedy_action(maze, state)
        else:
            assert substrate is not None
            query = target_projector.project(target_model.encode(state)[None, :])[0]
            # The substrate is advisory. When the target is not close to a
            # grounded entity, its native policy retains control.
            gate_open = substrate.nearest_node_distance(query) <= 0.72
            if controller == "static":
                action = substrate.static_action(query) if gate_open else local_greedy_action(maze, state)
            elif controller in {"dynamic", "shuffled"}:
                action = substrate.dynamic_action(query) if gate_open else local_greedy_action(maze, state)
                if controller == "shuffled" and action is not None:
                    assert action_permutation is not None
                    action = action_permutation[action]
            else:
                raise ValueError(controller)
        if action is None:
            return False, step + 1
        nxt, valid = maze.step(state, action)
        if not valid and controller != "greedy":
            # A validator-backed target can reject an incompatible hint and
            # fall back without committing to the substrate's proposal.
            fallback = local_greedy_action(maze, state)
            if fallback is not None:
                action = fallback
                nxt, valid = maze.step(state, action)
        if not valid:
            return False, step + 1
        state = nxt
        visited[state] += 1
        if visited[state] > 4:
            return False, step + 1
    return state == maze.goal, max_steps


@dataclass
class Metrics:
    successes: int = 0
    episodes: int = 0
    steps_on_success: int = 0

    def add(self, success: bool, steps: int) -> None:
        self.episodes += 1
        if success:
            self.successes += 1
            self.steps_on_success += steps

    @property
    def rate(self) -> float:
        return self.successes / max(self.episodes, 1)

    @property
    def mean_steps(self) -> float:
        if not self.successes:
            return float("nan")
        return self.steps_on_success / self.successes


@dataclass
class TrialResult:
    rates: Dict[str, float]
    steps: Dict[str, float]
    projector_rmse: float
    transitions: int
    failures: int


def run_trial(seed: int) -> TrialResult:
    py_rng = random.Random(seed)
    maze = Maze()
    states = [state for state in maze.states() if state != maze.goal]
    py_rng.shuffle(states)

    source_a_model = SyntheticModelSpace(np.random.default_rng(seed + 101))
    source_b_model = SyntheticModelSpace(np.random.default_rng(seed + 202))
    target_model = SyntheticModelSpace(np.random.default_rng(seed + 303))

    anchors = states[:90]
    held_out = states[90:]
    source_a_projector = fit_projector(source_a_model, anchors)
    source_b_projector = fit_projector(source_b_model, anchors)
    target_projector = fit_projector(target_model, anchors)

    # Each source sees a different slice of the world and uses different path ties.
    source_a_starts = [state for state in held_out if state[1] <= 8][::3][:48]
    source_b_starts = [state for state in held_out if state[1] >= 5][1::3][:48]
    source_a = build_source_substrate(
        maze,
        source_a_model,
        source_a_projector,
        source_a_starts,
        "source-a",
        ("E", "N", "S", "W"),
    )
    source_b = build_source_substrate(
        maze,
        source_b_model,
        source_b_projector,
        source_b_starts,
        "source-b",
        ("S", "E", "N", "W"),
    )
    combined = merge_substrates(maze, (source_a, source_b))

    evaluation_starts = held_out[-90:]
    controllers = {
        "greedy": ("greedy", None),
        "static-combined": ("static", combined),
        "dynamic-source-a": ("dynamic", source_a),
        "dynamic-source-b": ("dynamic", source_b),
        "dynamic-combined": ("dynamic", combined),
        "shuffled-control": ("shuffled", combined),
    }
    shuffled_actions = list(ACTIONS)
    while True:
        py_rng.shuffle(shuffled_actions)
        permutation = dict(zip(ACTIONS, shuffled_actions))
        if any(permutation[action] != action for action in ACTIONS):
            break

    metrics = {name: Metrics() for name in controllers}
    for start in evaluation_starts:
        for name, (controller, substrate) in controllers.items():
            success, steps = run_agent(
                maze,
                start,
                controller,
                target_model,
                target_projector,
                substrate,
                permutation,
            )
            metrics[name].add(success, steps)

    rmse_states = held_out[:80]
    rmse = projector_rmse(target_model, target_projector, rmse_states)
    return TrialResult(
        rates={name: value.rate for name, value in metrics.items()},
        steps={name: value.mean_steps for name, value in metrics.items()},
        projector_rmse=rmse,
        transitions=len(combined.transitions),
        failures=len(combined.failures),
    )


def summarize(results: Sequence[TrialResult]) -> None:
    names = list(results[0].rates)
    print("Spatial substrate toy simulation")
    print(f"Trials: {len(results)}")
    print(
        "Target projector RMSE: "
        f"{np.mean([r.projector_rmse for r in results]):.3f} +/- "
        f"{np.std([r.projector_rmse for r in results]):.3f} grid cells"
    )
    print(
        "Entities per trial: "
        f"{np.mean([r.transitions for r in results]):.0f} transitions, "
        f"{np.mean([r.failures for r in results]):.0f} failure barriers"
    )
    print()
    print(f"{'Controller':<24} {'Success':>12} {'Steps when solved':>20}")
    print("-" * 60)
    for name in names:
        rates = np.asarray([result.rates[name] for result in results])
        steps = np.asarray([result.steps[name] for result in results])
        print(
            f"{name:<24} "
            f"{rates.mean():>7.1%} +/- {rates.std():>4.1%} "
            f"{np.nanmean(steps):>12.2f}"
        )


def validate(results: Sequence[TrialResult]) -> None:
    mean = {
        name: float(np.mean([result.rates[name] for result in results]))
        for name in results[0].rates
    }
    checks = {
        "adapter alignment is usable": np.mean([r.projector_rmse for r in results]) < 1.25,
        "dynamic substrate beats local greed": mean["dynamic-combined"] > mean["greedy"] + 0.15,
        "dynamic substrate beats shuffled geometry": mean["dynamic-combined"] > mean["shuffled-control"] + 0.20,
        "combined sources are no worse than the best single source": mean["dynamic-combined"] + 0.02
        >= max(mean["dynamic-source-a"], mean["dynamic-source-b"]),
    }
    print()
    print("Pre-registered toy checks")
    for label, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {label}")
    if not all(checks.values()):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    results = [run_trial(args.seed + index) for index in range(args.trials)]
    summarize(results)
    validate(results)


if __name__ == "__main__":
    main()
