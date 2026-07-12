# Results

## Experimental scope

- Five independent seeds: 41, 43, 47, 53, and 59.
- 200 complete closed-loop problems per distribution.
- Three-action maximum horizon from four starting numbers.
- In-distribution numbers: 1–9.
- OOD numbers: 10–20.
- Frozen target: Qwen3-0.6B.
- Problem-level paired outcomes and exact McNemar tests.

## Closed-loop solve rates

| Controller | ID solved | ID rate | OOD solved | OOD rate |
|---|---:|---:|---:|---:|
| Target only | 24 | 12.0% | 44 | 22.0% |
| Current-state voting | 46 | 23.0% | 59 | 29.5% |
| Terminal only | 103 | 51.5% | 113 | 56.5% |
| Shuffled successor values | 93 | 46.5% | 93 | 46.5% |
| Successor potential | 130 | 65.0% | 142 | 71.0% |
| Successor solvability | **133** | **66.5%** | 147 | 73.5% |
| Successor field only | 131 | 65.5% | **148** | **74.0%** |
| Exact oracle | 200 | 100% | 200 | 100% |

## Direct paired controls

### In-distribution

- Successor solvability versus terminal-only: +15.0 points; 38 paired wins, 8 losses; p = 9.25e-6.
- Successor solvability versus shuffled values: +20.0 points; 44 wins, 4 losses; p = 1.51e-9.
- Successor solvability versus current-state voting: +43.5 points; 93 wins, 6 losses; p = 3.77e-21.
- Successor solvability versus successor-only: +1.0 point; 6 wins, 4 losses; p = 0.754.

### OOD number range

- Successor solvability versus terminal-only: +17.0 points; 41 paired wins, 7 losses; p = 6.24e-7.
- Successor solvability versus shuffled values: +27.0 points; 63 wins, 9 losses; p = 4.18e-11.
- Successor solvability versus successor-only: -0.5 points; 2 wins, 3 losses; p = 1.0.

Every successor-versus-terminal and successor-versus-shuffled delta is positive on all five seeds.

## Interpretation

The results support the claim that correctly located destination values improve closed-loop solution rates in this domain. They do not support the stronger claim that language-model activations supply a universal transferable reasoning geometry.

The successor field without target-model scores performs as well as the combined controller. Therefore most observed capability comes from normalized relational case-based planning backed by exact training labels.

## Earlier ablations

Earlier experiments established:

- exact symbolic coordinates outperform activation-decoded coordinates;
- dynamic schema message passing does not reliably beat static retrieval;
- model preference without validator grounding does not improve action accuracy;
- normalized global coordinates repair the tested number-range extrapolation failure;
- activation-to-coordinate projection remains unreliable OOD.

Aggregate machine-readable summaries are in `results/`.

## Limitations

- Exact arithmetic solver labels the training graph.
- Deterministic finite domain and short horizon.
- No second semantic domain yet.
- No adversarial memory, concurrency, or production latency evaluation.
- Model revisions were not pinned in the initial run.
- Reported p-values address paired outcomes in this experiment; they do not establish external validity.
