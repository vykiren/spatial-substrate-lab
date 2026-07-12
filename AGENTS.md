# Spatial Substrate Lab

## Project snapshot

Single-package Python research repository. Core code lives in `spatial_lab/`, tests in `tests/`, explicit experiment harnesses at the root, and public evidence in `docs/` plus `results/`.

## Setup and checks

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
python -m compileall spatial_lab
python -m unittest discover -s tests -v
```

Install `.[ml]` only for Hugging Face capture work.

## Universal conventions

- Treat claims as falsifiable hypotheses; include negative controls.
- Use complete problems as independent units for closed-loop statistics.
- Keep test labels out of coordinates and retrieval memory.
- Route paths through `spatial_lab.paths`; never hardcode machine roots.
- Seed stochastic controls deterministically.
- Preserve checkpoint/resume behavior for long captures.
- Do not commit datasets, tensors, weights, caches, credentials, or local runtimes.
- Update `docs/RESULTS.md` and `CHANGELOG.md` when claims change.

## Security and secrets

Model repositories and artifacts are untrusted inputs. Do not enable remote code casually. Never log or commit API tokens. See `SECURITY.md`.

## JIT index

- Domain and validator: `spatial_lab/domain.py`
- Representations: `spatial_lab/relational.py`
- Current-state field: `spatial_lab/substrate.py`
- Successor field: `spatial_lab/successor.py`
- Model capture: `spatial_lab/capture.py`
- CLI and paths: `spatial_lab/cli.py`, `spatial_lab/paths.py`
- Closed-loop harness: `closed_loop_round.py`
- Package guidance: `spatial_lab/AGENTS.md`
- Test guidance: `tests/AGENTS.md`

## Quick find

```bash
rg -n "class .*Field|def evaluate|def run" spatial_lab *.py
rg -n "good|split == \"test\"|oracle" spatial_lab tests *.py
rg -n "Path\(|SPATIAL_.*HOME|HF_HOME" spatial_lab *.py
```

## Definition of done

Compilation and all unit tests pass, no test-label leakage is introduced, controls match the claim, documentation is updated, and no large/generated artifacts are tracked.
