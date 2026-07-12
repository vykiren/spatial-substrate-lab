# Deploying the Spatial Successor Substrate

## Current evidence

The system's strongest verified mechanism is not residual-stream transfer or current-state message passing. It is closed-loop successor evaluation:

1. Convert the current situation into a normalized relational state.
2. Ask a model or domain adapter for candidate actions.
3. Apply each action through a transition function to create candidate successor states.
4. Place those successors in a shared relational space.
5. Estimate destination recoverability, cost-to-go, uncertainty, and provenance from verified experience.
6. Select a destination, observe the result, and repeat.

This mechanism should remain the architectural center of future iterations.

## Recommended next iterations

### 1. Replace exact validators with calibrated outcome evidence

The arithmetic prototype uses an exact solver to label training-state reachability. A general deployment needs a hierarchy of evidence:

- deterministic tests, simulators, and tool results;
- environment success/failure signals;
- agreement among independent verifiers;
- human review for high-impact or ambiguous outcomes;
- model-estimated value only when calibrated and explicitly marked uncertain.

Every stored value should include provenance, confidence, validator version, and an expiration or reassessment policy. Unverified model opinion should never be silently promoted to verified spatial truth.

### 2. Learn value by temporal backup

Store observed transitions `(state, action, successor, outcome)` and update destination value through Bellman-style or successor-representation backups. This creates gradients across multiple steps instead of depending on a complete exact search graph.

Maintain separate estimates for:

- probability of eventual success;
- expected cost or steps remaining;
- risk of irreversible failure;
- uncertainty and local support;
- disagreement among sources.

### 3. Use typed, hierarchical relational spaces

A single vector space will eventually collapse unrelated notions of similarity. Use a hierarchy:

- domain space: coding, mathematics, planning, dialogue, robotics;
- task space: the active objective and constraints;
- state space: current entities and relations;
- transition space: action effects and reversibility;
- outcome space: success, risk, cost, and evidence.

Candidate retrieval should first select a compatible domain/task region, then perform local successor evaluation.

### 4. Train an invariant state encoder

The exact normalized encoder extrapolates; the activation projector does not. Train the encoder using equivalence classes rather than ordinary regression alone:

- scaled or permuted versions of the same problem;
- paraphrases with identical relational structure;
- different models observing the same grounded state;
- positive pairs with equivalent affordances;
- hard negatives that look similar lexically but have different transitions.

Use contrastive/equivariant objectives, coordinate distillation, and an uncertainty head. If activation-derived and explicit-state coordinates disagree, the system should abstain or fall back to explicit parsing.

### 5. Add active exploration and memory maintenance

When multiple destinations have similar estimated value but high uncertainty, deliberately test informative actions in safe environments. Merge duplicates, decay stale evidence, detect contradictory transitions, and quarantine poisoned or low-provenance memories.

## Deployment into an existing AI model

### Recommended: model-agnostic sidecar

Deploy the substrate as an external planning service. The model does not need weight changes.

```text
User/environment input
        ↓
State adapter → normalized relational state
        ↓
Model proposes candidate actions
        ↓
Transition adapter creates successor states
        ↓
Spatial value service evaluates destinations
        ↓
Policy controller selects or reranks an action
        ↓
Action executes; verified outcome returns to memory
```

Minimal service contract:

- `encode_state(observation) -> state, uncertainty`
- `propose_actions(state, model_output) -> actions`
- `predict_successor(state, action) -> successor, uncertainty`
- `evaluate_successors(successors) -> value, risk, support, provenance`
- `commit_transition(state, action, observed_successor, outcome_evidence)`

This is the best first deployment because it is auditable, reversible, model-independent, and consistent with the experimental result that model likelihood contributed little after a reliable successor field was available.

### White-box model integration

When hidden activations are accessible, attach a small adapter that predicts the canonical relational state and uncertainty. Keep the explicit sidecar as the source of truth. Planner guidance can return through:

- tool results or structured context;
- logit bias over candidate actions;
- a planning prefix or adapter token stream;
- a gated residual adapter only after causal intervention tests pass.

Do not directly write retrieved activations into another model until the activation encoder works across transformations and passes patching, shuffled-geometry, and OOD controls.

## Building a model from scratch

Use two cooperating streams rather than asking one token stream to perform every function:

1. **Language/perception stream** — interprets observations and proposes actions.
2. **Relational world-state stream** — maintains entities, constraints, transitions, uncertainty, and destination value.

A native architecture would include:

- a typed state/graph encoder with equivariance objectives;
- an action proposal head;
- a transition model that predicts successor states and uncertainty;
- an external verified experience index;
- a value/recoverability head trained from observed trajectories;
- a controller that performs batched successor evaluation;
- an outcome verifier and memory-write gate.

Training sequence:

1. Learn state extraction and relational invariances.
2. Learn grounded transition prediction.
3. Train destination value from verified trajectories.
4. Train closed-loop action selection with imitation and safe exploration.
5. Distill frequently used spatial policies into the model while retaining the external memory for updates, provenance, and rare cases.

## Scaling and operations

- Replace the prototype's `cKDTree` with a sharded approximate-nearest-neighbor index when memory reaches millions of states.
- Batch all candidate-destination queries from one decision.
- Cache state encodings and repeated transitions.
- Version coordinate encoders and never mix incompatible spaces without migration.
- Record every selected action with retrieved neighbors, value components, uncertainty, and provenance.
- Use conformal or empirically calibrated gates for unsupported regions.
- Separate read-only validated memory from provisional experience awaiting verification.

## Practical recommendation

Build the next system as a sidecar planner around one existing model and one domain with reliable transition/outcome feedback—software repair is a strong candidate because tests provide grounded validation. Demonstrate improved end-to-end task completion, recovery after failed actions, and safe abstention. Only then generalize the relational ontology or integrate the planner natively into model training.
