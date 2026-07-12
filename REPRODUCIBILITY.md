# Reproducibility

## Reproduction levels

### Level 1: unit and synthetic tests

No model downloads or GPU required.

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python simulate.py --trials 30
```

### Level 2: reduced Hugging Face experiment

Install ML dependencies and a compatible PyTorch build:

```bash
python -m pip install -e ".[ml]"
spatial-lab doctor
spatial-lab generate --problems 80 --seed 17
```

Capture source and target models using `spatial-lab capture`, then evaluate with `spatial-lab evaluate`. Model downloads and runtime requirements vary by platform.

### Level 3: reported full experiments

The reported runs used:

- seeds `41 43 47 53 59`;
- 400 generated problems per seed for the main state-level experiment;
- 40 complete test problems per seed for closed-loop evaluation;
- SmolLM2-135M-Instruct, SmolLM2-360M-Instruct, Qwen3-1.7B, and Qwen3-0.6B;
- a mid/late residual layer selected at fraction `0.65`;
- exact problem-level paired controls;
- a separate OOD generator using input numbers 10–20.

Historical harnesses:

```bash
python batch_validation.py --seeds 41 43 47 53 59 --problems 400
python relational_round.py
python closed_loop_round.py --problems 40 --output-root <output-directory>
python closed_loop_round.py --problems 40 --ood --output-root <output-directory>
```

These full runs require substantial disk space and model inference time. Paths are controlled through:

- `SPATIAL_SUBSTRATE_SUITE_ROOT`
- `SPATIAL_LAB_HOME`
- `SPATIAL_LAB_PYTHON`
- `HF_HOME`
- `PIP_CACHE_DIR`

## Evidence included in Git

`results/` contains lightweight aggregate JSON summaries and no model weights, activation tensors, generated prompts, or caches.

## Statistical unit

For closed-loop tests, one complete arithmetic problem is one independent unit. Exact McNemar tests use paired problem outcomes. State-level results are reported separately and are not treated as independent problem replications.

## Known reproducibility constraints

- GPU kernels and library versions may introduce small score differences.
- Model repositories may change unless revisions are pinned.
- Full artifact hashes and exact model revisions should be added before a formal archival release.
- Hugging Face licenses apply independently; this repository does not redistribute their weights.
