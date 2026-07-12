# Test Guidance

## Scope

Tests use `unittest` and should remain CPU-only, deterministic, and independent of downloaded models.

## Required coverage

- dataset generation and serialization;
- capture serialization;
- representation invariance and boundedness;
- explicit proof that affordance coordinates ignore validator labels;
- successor graph terminal/dead-end behavior;
- portable path defaults when practical.

## Conventions

- Use small generated datasets and fixed seeds.
- Do not rely on the consolidated local suite or existing captures.
- Prefer structural assertions over exact random metrics.
- Any bug involving leakage or train/test boundaries requires a regression test.

## Pre-PR check

```bash
python -m unittest discover -s tests -v
```
