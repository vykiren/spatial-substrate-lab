# Spatial Substrate Lab

An experimental, falsification-oriented laboratory for treating reasoning actions as movements through a normalized relational state space.

> **Research status:** alpha prototype. The reported results are reproducible within a small deterministic arithmetic domain. This repository does **not** establish universal reasoning geometry, general-purpose planning, or production readiness.

## Core idea

Instead of asking a model to select an action only from its current token-level preferences, the successor substrate:

1. encodes the current problem as a normalized relational state;
2. generates legal candidate actions;
3. applies each candidate to construct a successor state;
4. places each successor in a shared relational space;
5. retrieves verified recoverability or cost-to-go evidence near each destination;
6. selects a destination and repeats in a closed loop.

```text
current state
   ├── action A → successor A ─┐
   ├── action B → successor B ─┼→ spatial value field → choose → repeat
   └── action C → successor C ─┘
```

The strongest result is not activation transfer. It is destination-state evaluation backed by verified experience.

## Headline results

Five seeds and 200 complete problems were evaluated in each distribution.

| Controller | Numbers 1–9 | Unseen numbers 10–20 |
|---|---:|---:|
| Frozen Qwen3-0.6B target | 12.0% | 22.0% |
| Current-state retrieval | 23.0% | 29.5% |
| Immediate-terminal recognition | 51.5% | 56.5% |
| Shuffled successor values | 46.5% | 46.5% |
| Successor solvability field | **66.5%** | **73.5%** |
| Successor field without target scores | 65.5% | **74.0%** |
| Exact shortest-path oracle | 100% | 100% |

The successor field beats terminal-only guidance by 15 points in-distribution and 17 points OOD. It beats shuffled destination values by 20 and 27 points. Every paired improvement is positive across all five seeds.

See [docs/RESULTS.md](docs/RESULTS.md) for statistics, controls, and limitations.

## What this project demonstrates

- normalized relational coordinates can extrapolate across the tested number-range shift;
- successor destinations are more useful than voting over schemas at the current state;
- closed-loop evaluation exposes behavior that isolated next-action accuracy misses;
- verified experience can provide a spatial recoverability field for a frozen model;
- shuffled-value and terminal-only controls separate topology from trivial goal recognition.

## What it does not demonstrate

- model activations contain a universal reasoning geometry;
- raw residual states can safely transfer reasoning between arbitrary models;
- the planner works outside the arithmetic domain;
- model-generated values can replace the exact training validator;
- the system is ready for safety-critical or production use.

Training-graph values currently come from an exact arithmetic solver. The resulting system is best described as a normalized relational, nonparametric planner backed by solver-verified experience.

## Quick start: no model download

```bash
git clone https://github.com/vykiren/spatial-substrate-lab.git
cd spatial-substrate-lab
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install and test:

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python simulate.py --trials 30
```

The unit tests and synthetic maze simulation do not require model weights.

## Optional Hugging Face experiments

```bash
python -m pip install -e ".[ml]"
spatial-lab doctor
spatial-lab generate --problems 80 --seed 17
```

By default, generated data and caches are placed under `.spatial-substrate/`. Override them with:

```bash
export SPATIAL_LAB_HOME=/path/to/data
export HF_HOME=/path/to/huggingface-cache
export PIP_CACHE_DIR=/path/to/pip-cache
```

On PowerShell, use `$env:VARIABLE = "value"`.

Capturing a model:

```bash
spatial-lab capture \
  --dataset .spatial-substrate/data/datasets/countdown-80-seed-17.jsonl \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct
```

Model weights, activation arrays, generated datasets, and local caches are deliberately excluded from Git. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Repository map

```text
spatial_lab/
  capture.py       Hugging Face scoring and residual capture
  domain.py        Grounded arithmetic domain and exact validator
  relational.py    Normalized global and affordance representations
  substrate.py     Current-state spatial field and controls
  successor.py     Indexed successor-state value field
tests/              Unit and integrity tests
docs/               Architecture, results, data, and research documentation
results/            Lightweight aggregate result summaries
```

Top-level experiment harnesses reproduce the historical ablations and closed-loop runs. They are intentionally explicit rather than hidden behind a single opaque `reason()` API.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Results and statistical controls](docs/RESULTS.md)
- [Reproducibility](REPRODUCIBILITY.md)
- [Research claims and limitations](RESEARCH_CARD.md)
- [Roadmap](ROADMAP.md)
- [Deployment patterns](DEPLOYMENT_ARCHITECTURE.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Privacy and household-information policy](PRIVACY.md)

## Citation

Citation metadata for Benjamin Everson is provided in [CITATION.cff](CITATION.cff).

Project homepage: <https://github.com/vykiren/spatial-substrate-lab>

## License

Apache License 2.0. See [LICENSE](LICENSE).
