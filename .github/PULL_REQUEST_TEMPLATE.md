## Summary

What changes, and why?

## Claim scope

- [ ] Code/documentation only; no empirical claim changes
- [ ] Reproduces an existing claim
- [ ] Adds or changes an empirical claim

For empirical changes, state the falsifiable hypothesis and what the result does **not** establish.

## Controls and data boundaries

Describe treatment, controls, seeds, independent units, train/test boundaries, validator use, and any oracle information.

## Validation

- [ ] `python -m compileall spatial_lab`
- [ ] `python -m unittest discover -s tests -v`
- [ ] No model weights, tensors, datasets, caches, credentials, or machine-specific paths added
- [ ] Documentation and changelog updated

## Results

Link machine-readable summaries and report negative or mixed outcomes.
