from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import sys
from pathlib import Path
from typing import Sequence

from .capture import CaptureArtifact, capture_accuracy, capture_huggingface, synthetic_capture
from .domain import generate_dataset, load_dataset, save_dataset
from .paths import DATA_HOME, HF_CACHE
from .substrate import evaluate


DEFAULT_HOME = DATA_HOME


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "--", value).strip("-")


def write_completion(home: Path, operation: str, payload: dict) -> None:
    status_dir = home / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    result = {"operation": operation, "complete": True, **payload}
    (status_dir / f"{safe_name(operation)}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def command_doctor(args: argparse.Namespace) -> None:
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "home": str(args.home),
    }
    try:
        import torch
        import transformers

        result.update(
            {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except Exception as exc:  # doctor must report, not crash before explaining
        result["ml_runtime_error"] = repr(exc)
    print(json.dumps(result, indent=2))
    write_completion(args.home, "doctor", result)


def command_generate(args: argparse.Namespace) -> None:
    records = generate_dataset(
        args.problems,
        args.seed,
        args.train_fraction,
        args.number_min,
        args.number_max,
        args.id_prefix,
    )
    path = args.output or args.home / "datasets" / f"countdown-{args.problems}-seed-{args.seed}.jsonl"
    save_dataset(records, path)
    summary = {
        "path": str(path),
        "problems": len({record.problem_id for record in records}),
        "states": len(records),
        "train_states": sum(record.split == "train" for record in records),
        "test_states": sum(record.split == "test" for record in records),
    }
    print(json.dumps(summary, indent=2))
    write_completion(args.home, "generate", summary)


def command_synthetic_capture(args: argparse.Namespace) -> None:
    records = load_dataset(args.dataset)
    artifact = synthetic_capture(records, args.model_id, args.seed, args.hidden_size, args.competence)
    output = args.output or args.home / "captures" / safe_name(args.model_id)
    artifact.save(output)
    summary = {
        "path": str(output),
        "model_id": args.model_id,
        "states": len(artifact.state_ids),
        "hidden_size": artifact.activations.shape[1],
        "grounded_action_accuracy": capture_accuracy(records, artifact),
    }
    print(json.dumps(summary, indent=2))
    write_completion(args.home, f"synthetic-capture-{safe_name(args.model_id)}", summary)


def command_capture(args: argparse.Namespace) -> None:
    records = load_dataset(args.dataset)
    output = args.output or args.home / "captures" / safe_name(args.model_id)
    progress = args.home / "status" / f"capture-{safe_name(args.model_id)}-progress.json"
    artifact = capture_huggingface(
        records,
        args.model_id,
        args.cache_dir,
        args.device,
        args.layer_fraction,
        args.limit,
        progress,
        output / ".partial",
    )
    artifact.save(output)
    partial = output / ".partial"
    if partial.exists():
        shutil.rmtree(partial)
    summary = {
        "path": str(output),
        "model_id": args.model_id,
        "states": len(artifact.state_ids),
        "hidden_size": artifact.activations.shape[1],
        "layer_index": artifact.layer_index,
        "grounded_action_accuracy": capture_accuracy(records, artifact),
    }
    print(json.dumps(summary, indent=2))
    write_completion(args.home, f"capture-{safe_name(args.model_id)}", summary)


def command_evaluate(args: argparse.Namespace) -> None:
    records = load_dataset(args.dataset)
    sources = [CaptureArtifact.load(path) for path in args.sources]
    target = CaptureArtifact.load(args.target)
    result = evaluate(records, sources, target)
    payload = {
        "metrics": result.metrics,
        "paired_comparisons": result.paired_comparisons,
        "projector_rmse": result.projector_rmse,
        "entities": {
            "total": result.entity_count,
            "positive": result.positive_entities,
            "negative": result.negative_entities,
        },
        "gate_distance": result.gate_distance,
        "beta_static": result.beta_static,
        "beta_dynamic": result.beta_dynamic,
        "dataset": str(args.dataset),
        "sources": [str(path) for path in args.sources],
        "target": str(args.target),
    }
    print(json.dumps(payload, indent=2))
    output = args.output or args.home / "results" / "latest-evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_completion(args.home, "evaluate", {"result": str(output), **payload})


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Grounded cross-model spatial substrate laboratory")
    root.add_argument("--home", type=Path, default=DEFAULT_HOME)
    sub = root.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor")
    doctor.set_defaults(func=command_doctor)

    generate = sub.add_parser("generate")
    generate.add_argument("--problems", type=int, default=80)
    generate.add_argument("--seed", type=int, default=17)
    generate.add_argument("--train-fraction", type=float, default=0.75)
    generate.add_argument("--number-min", type=int, default=1)
    generate.add_argument("--number-max", type=int, default=9)
    generate.add_argument("--id-prefix", default="")
    generate.add_argument("--output", type=Path)
    generate.set_defaults(func=command_generate)

    synthetic = sub.add_parser("synthetic-capture")
    synthetic.add_argument("--dataset", type=Path, required=True)
    synthetic.add_argument("--model-id", required=True)
    synthetic.add_argument("--seed", type=int, required=True)
    synthetic.add_argument("--hidden-size", type=int, default=96)
    synthetic.add_argument("--competence", type=float, default=0.7)
    synthetic.add_argument("--output", type=Path)
    synthetic.set_defaults(func=command_synthetic_capture)

    capture = sub.add_parser("capture")
    capture.add_argument("--dataset", type=Path, required=True)
    capture.add_argument("--model-id", required=True)
    capture.add_argument("--cache-dir", type=Path, default=HF_CACHE)
    capture.add_argument("--device", default="cuda")
    capture.add_argument("--layer-fraction", type=float, default=0.65)
    capture.add_argument("--limit", type=int)
    capture.add_argument("--output", type=Path)
    capture.set_defaults(func=command_capture)

    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--dataset", type=Path, required=True)
    evaluate_parser.add_argument("--sources", type=Path, nargs="+", required=True)
    evaluate_parser.add_argument("--target", type=Path, required=True)
    evaluate_parser.add_argument("--output", type=Path)
    evaluate_parser.set_defaults(func=command_evaluate)
    return root


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.home.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
