# Contributing

Thank you for helping move Spatial Substrate Lab forward. Contributions are welcome in code, experiments, documentation, domain adapters, statistical review, and negative results.

## Before opening a pull request

1. Search existing issues and discussions.
2. For substantial architectural changes, open a proposal issue first.
3. Keep one scientific claim or implementation concern per pull request.
4. Do not commit model weights, activation arrays, generated datasets, credentials, or proprietary inputs.
5. Follow `PRIVACY.md`; household, workstation, and local-network fingerprints are prohibited.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python scripts/privacy_scan.py
```

Install `.[ml]` only when working on Hugging Face capture experiments.

## Scientific contribution requirements

Experimental pull requests should include:

- a falsifiable hypothesis;
- treatment and control conditions;
- independent experimental units;
- seeds and split construction;
- metrics selected before inspecting test outcomes;
- machine-readable aggregate results;
- negative or mixed findings, not only favorable metrics;
- a statement of what the experiment does and does not establish.

Do not describe intermediate states from one problem as statistically independent. Closed-loop solve rates should use complete problems as the unit of analysis.

## Code conventions

- Python 3.10 or newer.
- Type hints for public functions and experiment configuration.
- Deterministic seeds for stochastic controls.
- Portable paths through `spatial_lab.paths`; never add machine-specific roots.
- Atomic/checkpointed writes for long captures.
- Validator labels must not enter test-time coordinates unless the condition is explicitly named as an oracle.

## Definition of done

```bash
python -m compileall spatial_lab
python -m unittest discover -s tests -v
```

Update documentation and `CHANGELOG.md` when behavior or claims change.

## Pull requests

The pull request template asks for claim scope, controls, validation, and data provenance. Maintainers may request additional ablations before merging a new empirical claim.

By submitting a contribution, you agree that it is licensed under Apache-2.0.
