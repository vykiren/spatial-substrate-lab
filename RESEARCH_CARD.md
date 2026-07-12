# Research Card

## Intended use

Spatial Substrate Lab is intended for research on grounded planning, relational representations, case-based reasoning, model-action reranking, and falsifiable evaluation of cross-model geometry claims.

## Out-of-scope use

- safety-critical autonomous decisions;
- medical, legal, financial, or weapons decision support;
- claims of general intelligence or universal reasoning geometry;
- evaluating people;
- ingesting untrusted model artifacts without sandboxing.

## Primary evidence

The strongest experiment evaluates complete three-step arithmetic trajectories over 200 problems in each of two number ranges. Successor-state fields outperform frozen-target, current-state, terminal-only, and shuffled-value controls.

## Central limitation

Training-state recoverability and shortest path come from an exact arithmetic validator. The system is therefore a solver-verified nonparametric planner. Model likelihood contributes little once the field is available.

## Additional limitations

- one small deterministic domain;
- short horizons;
- a limited set of open-weight model families;
- no human-subject or real-world safety evaluation;
- no production latency, concurrency, or adversarial-memory benchmark;
- activation alignment does not reliably extrapolate OOD.

## Data and privacy

Generated arithmetic states contain no personal data. Contributors must not submit private prompts, credentials, or proprietary model artifacts.

## Environmental considerations

Full activation experiments require local model inference and storage. Reduced tests should be used during development; model recapture should occur only when the changed hypothesis requires it.
