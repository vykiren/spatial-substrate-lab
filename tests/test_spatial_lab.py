from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from spatial_lab.capture import CaptureArtifact, synthetic_capture
from spatial_lab.domain import generate_dataset, load_dataset, save_dataset
from spatial_lab.substrate import evaluate
from spatial_lab.relational import (
    affordance_relational_features,
    fit_normalizer,
    global_relational_features,
)
from spatial_lab.successor import (
    SuccessorValueField,
    expanded_training_memory,
    reachable_graph,
    shortest_steps,
)


class SpatialLabTests(unittest.TestCase):
    def test_dataset_round_trip_and_grounding(self) -> None:
        records = generate_dataset(12, seed=7)
        self.assertGreater(len(records), 12)
        self.assertTrue(all(any(candidate.good for candidate in record.candidates) for record in records))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            save_dataset(records, path)
            loaded = load_dataset(path)
        self.assertEqual(records, loaded)

    def test_capture_round_trip(self) -> None:
        records = generate_dataset(10, seed=11)
        capture = synthetic_capture(records, "source-a", seed=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture"
            capture.save(path)
            loaded = CaptureArtifact.load(path)
        self.assertEqual(capture.model_id, loaded.model_id)
        self.assertEqual(capture.state_ids, loaded.state_ids)
        self.assertEqual(capture.activations.shape, loaded.activations.shape)

    def test_end_to_end_outcome_controls(self) -> None:
        records = generate_dataset(50, seed=17)
        sources = [
            synthetic_capture(records, "source-a", seed=101, competence=0.80),
            synthetic_capture(records, "source-b", seed=202, competence=0.72),
        ]
        target = synthetic_capture(records, "target", seed=303, competence=0.48)
        result = evaluate(records, sources, target)
        self.assertGreater(result.entity_count, 50)
        self.assertGreater(result.positive_entities, 0)
        self.assertGreater(result.negative_entities, 0)
        self.assertGreaterEqual(result.metrics["dynamic_substrate"], result.metrics["target_baseline"] - 0.05)
        self.assertLessEqual(result.metrics["shuffled_control"], result.metrics["dynamic_substrate"] + 0.20)

    def test_global_relational_features_are_scale_normalized(self) -> None:
        state = generate_dataset(10, seed=29)[0]
        scaled = replace(
            state,
            numbers=tuple(value * 3 for value in state.numbers),
            target=state.target * 3,
        )
        first = global_relational_features(state)
        second = global_relational_features(scaled)
        self.assertEqual(first.shape, (26,))
        self.assertTrue((abs(first - second) < 1e-6).all())

    def test_affordance_coordinates_do_not_read_validator_labels(self) -> None:
        state = generate_dataset(10, seed=31)[0]
        inverted = replace(
            state,
            candidates=tuple(replace(candidate, good=not candidate.good) for candidate in state.candidates),
        )
        first = affordance_relational_features(state)
        second = affordance_relational_features(inverted)
        self.assertEqual(first.shape, (74,))
        self.assertTrue((first == second).all())
        self.assertTrue((abs(first) <= 1.0).all())

    def test_relational_normalizer_is_train_fitted_and_bounded(self) -> None:
        records = generate_dataset(20, seed=37)
        function, normalizer = fit_normalizer(records, "affordance")
        transformed = normalizer.transform(function(records[-1]) * 1000.0)
        self.assertEqual(transformed.shape, (74,))
        self.assertTrue((abs(transformed) <= 6.0).all())

    def test_shortest_steps_distinguishes_solution_and_dead_end(self) -> None:
        self.assertEqual(shortest_steps((1, 2), 3), 1)
        self.assertIsNone(shortest_steps((1, 1), 3))

    def test_reachable_graph_contains_counterfactual_and_terminal_states(self) -> None:
        initial = generate_dataset(10, seed=41)[0]
        graph = reachable_graph(initial)
        self.assertGreater(len(graph), len(initial.candidates))
        self.assertTrue(any(initial.target in state.numbers for state in graph))
        self.assertTrue(any(shortest_steps(state.numbers, state.target) is None for state in graph))

    def test_successor_field_assigns_exact_terminal_potential(self) -> None:
        records = generate_dataset(20, seed=43)
        expanded = expanded_training_memory(records)
        _, normalizer = fit_normalizer(expanded, "global")
        field = SuccessorValueField(expanded, normalizer, k=16)
        state = next(record for record in records if any(record.target in c.next_numbers for c in record.candidates))
        estimates = field.candidate_estimates(state)
        for candidate, estimate in zip(state.candidates, estimates):
            if state.target in candidate.next_numbers:
                self.assertEqual(estimate.potential, 1.0)
                self.assertEqual(estimate.solvability, 1.0)


if __name__ == "__main__":
    unittest.main()
