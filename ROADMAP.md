# Roadmap

The roadmap is ordered by scientific dependency, not novelty.

## Near term

- Replace exact training-graph values with observed transition outcomes and calibrated evidence.
- Add Bellman-style temporal backups and uncertainty intervals.
- Publish a one-command reduced reproduction that does not require the original private artifact directory.
- Add a second domain with grounded transitions and validators.
- Benchmark approximate-nearest-neighbor indexes at larger memory scales.

## Candidate next domain

Software repair is the leading candidate:

- state: repository, diagnostics, tests, and constraints;
- action: patch or command;
- successor: modified repository state;
- validator: build, tests, static analysis, and runtime behavior;
- value: probability of a correct regression-free solution.

## Medium term

- Train invariant state encoders from scale, permutation, paraphrase, and cross-model equivalence classes.
- Add hierarchical domain/task/state/transition spaces.
- Add provenance-aware memory maintenance, contradiction detection, and poisoned-memory quarantine.
- Compare field-only planning, model reranking, and model-native planning across several model families.
- Add active exploration in safe simulators.

## Long term

- Integrate a relational world-state stream into a model trained from scratch.
- Distill stable spatial policies into model weights while retaining external verified memory.
- Evaluate continuous and partially observed environments.
- Establish causal activation alignment before any cross-model residual intervention claim.
