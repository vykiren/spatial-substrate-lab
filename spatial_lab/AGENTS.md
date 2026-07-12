# Core Package Guidance

## Package identity

`spatial_lab` contains the grounded domain, capture format, representations, fields, and portable CLI. Keep modules explicit and independently testable.

## Patterns

- Immutable domain records use dataclasses from `domain.py`.
- Coordinates are NumPy `float32` arrays.
- Train-fitted transforms expose fit and transform separately; see `relational.py`.
- Capture artifacts pair `metadata.json` with `activations.npy`; see `capture.py`.
- Exact/oracle information must be named and isolated from deployable inference paths.
- Indexed retrieval belongs in field classes, not CLI functions.
- Environment defaults belong only in `paths.py`.

## Gotchas

- `candidate.good` is valid for training labels and evaluation, not ordinary test-time features.
- State IDs are identifiers, not semantic keys. Canonical numbers plus target define arithmetic state identity.
- Hidden width usually exceeds anchor count; `RidgeProjector` uses a dual solution deliberately.
- A positive synthetic result proves plumbing, not a real-model claim.

## Key checks

```bash
python -m compileall spatial_lab
python -m unittest discover -s tests -v
```

Search leakage boundaries with:

```bash
rg -n "candidate\.good|split == \"test\"|shortest_steps" spatial_lab
```
