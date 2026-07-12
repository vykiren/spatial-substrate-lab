# Data and Artifacts

## Included in Git

- source code;
- tests;
- experiment harnesses;
- aggregate JSON summaries;
- documentation and statistical interpretation.

## Excluded from Git

- Hugging Face model weights;
- residual activation arrays;
- generated dataset files;
- checkpoint directories;
- local Python runtimes;
- package and model caches;
- document-review intermediates;
- per-machine status and logs.

These exclusions keep the repository legally and operationally manageable. Model weights remain governed by their upstream licenses.

## Local layout

A normal checkout defaults to:

```text
.spatial-substrate/
├── data/
│   ├── datasets/
│   ├── captures/
│   ├── results/
│   └── status/
└── cache/
    ├── huggingface/
    └── pip/
```

Use environment variables described in `REPRODUCIBILITY.md` to place large artifacts on another volume.

## Publishing additional results

Contributors should publish aggregate summaries and generation code. Large artifacts should use a versioned external dataset/archive service with hashes, model revisions, licenses, and a data card. Do not attach proprietary or private prompts to issues.
