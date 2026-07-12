# Architecture

## System boundary

Spatial Substrate Lab separates five functions that language-model applications often collapse into one prompt:

1. state construction;
2. action proposal or scoring;
3. transition application;
4. destination-value retrieval;
5. outcome validation and memory update.

The separation allows each claim to be ablated independently.

## Components

### Grounded domain — `spatial_lab/domain.py`

Defines canonical arithmetic states, legal operations, deterministic transitions, exact solvability, dataset generation, and train/test splits.

### Model capture — `spatial_lab/capture.py`

Scores candidate action text under a causal language model and optionally stores one residual-stream activation per state. Captures checkpoint to `.partial` directories and can resume.

### Current-state field — `spatial_lab/substrate.py`

Projects source and target activations to a shared handcrafted state representation, constructs positive and negative entities, and compares static, dynamic, and shuffled guidance.

This was the original hypothesis path. Later ablations showed that exact relational coordinates and successor destinations are more useful.

### Relational representation — `spatial_lab/relational.py`

Provides:

- a 26-dimensional normalized global representation based on ranks, bounded ratios, and separations;
- a 74-dimensional operation-affordance representation.

The global representation is invariant when all current values and the target are multiplied by the same positive scale. Normalization is fit on training states only.

### Successor field — `spatial_lab/successor.py`

Expands training problems into a finite reachable DAG. Every state receives solver-verified recoverability and cost-to-go. A `cKDTree` indexes normalized successor coordinates for local value retrieval.

At inference time, every legal action is applied first. The field scores the destination, not the current state.

## Closed-loop control

`closed_loop_round.py` maintains independent trajectories for:

- target-only likelihood;
- current-state voting;
- terminal-only guidance;
- successor potential;
- successor solvability;
- shuffled successor values;
- successor value without target likelihood;
- shortest-path oracle.

Only states actually visited by score-dependent controllers are captured. This adaptive protocol avoids scoring the complete test DAG while preserving closed-loop behavior.

## Data flow

```text
Grounded state
   ↓
Candidate operations ─────── Model action scores
   ↓                                  │
Deterministic successor states        │
   ↓                                  │
Normalized relational coordinates     │
   ↓                                  │
Indexed verified experience field     │
   ↓                                  │
Destination values ───────────────────┘
   ↓
Controller selects action
   ↓
Observed next state and outcome
```

## Leakage boundaries

- Test `candidate.good` labels are used for evaluation, not coordinates or field construction.
- The affordance representation ignores `candidate.good`; a unit test inverts all labels and verifies identical coordinates.
- Normalizers fit on training states only.
- Shuffled-value controls preserve field structure while destroying the position/value mapping.
- Oracle controllers are named explicitly and excluded from treatment claims.

## Portability and storage

`spatial_lab/paths.py` resolves storage in this order:

1. explicit environment variables;
2. a consolidated suite directory when present;
3. `.spatial-substrate/` inside a normal source checkout.

Model weights, captures, generated datasets, and caches are excluded from Git.
