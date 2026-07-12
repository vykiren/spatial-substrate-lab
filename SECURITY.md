# Security Policy

## Supported status

This repository is an experimental research prototype. It is not approved for safety-critical, autonomous production, or untrusted multi-tenant deployment.

Security fixes are applied to the latest `main` branch. No stable release line exists yet.

## Reporting a vulnerability

Do not open a public issue for vulnerabilities involving arbitrary code execution, unsafe model loading, path traversal, credential exposure, cache poisoning, or malicious experiment artifacts.

Use the repository's [private GitHub security advisory](https://github.com/vykiren/spatial-substrate-lab/security/advisories/new). If private reporting is unavailable, contact the maintainer through the private contact method listed on their GitHub profile.

Include:

- affected revision;
- reproduction steps;
- expected impact;
- whether untrusted models, datasets, or artifacts are required;
- suggested mitigation, if available.

## Threat model notes

- Hugging Face model code and artifacts should be treated as untrusted inputs.
- Do not enable remote model code without reviewing it.
- Pickle-like model formats may execute code; prefer `safetensors` where possible.
- Experiment memory can be poisoned by incorrect validators or fabricated outcomes.
- Never commit API tokens, local caches, model weights, or private datasets.
