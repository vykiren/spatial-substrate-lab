from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from spatial_lab.paths import DATA_HOME, HF_CACHE, PIP_CACHE, PROJECT_ROOT, runtime_python


PROJECT = PROJECT_ROOT
RUNTIME = runtime_python()
HOME = DATA_HOME

SOURCE_MODELS = (
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen3-1.7B",
)
TARGET_MODEL = "Qwen/Qwen3-0.6B"


def safe_name(value: str) -> str:
    return value.replace("/", "--")


class BatchRun:
    def __init__(self, seeds: Sequence[int], problems: int, run_root: Path) -> None:
        self.seeds = list(seeds)
        self.problems = problems
        self.run_root = run_root
        self.status_path = run_root / "status.json"
        self.log_path = run_root / "events.jsonl"
        self.summary_path = run_root / "summary.json"
        self.state: Dict[str, Any] = {
            "status": "running",
            "pid": os.getpid(),
            "started_at": time.time(),
            "problems_per_seed": problems,
            "seeds": {str(seed): {"status": "pending", "stages": {}} for seed in seeds},
        }
        run_root.mkdir(parents=True, exist_ok=True)
        self._save()

    def _save(self) -> None:
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        temporary.replace(self.status_path)

    def event(self, event: str, **payload: Any) -> None:
        record = {"time": time.time(), "event": event, **payload}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def set_stage(self, seed: int, stage: str, status: str, **payload: Any) -> None:
        self.state["seeds"][str(seed)]["stages"][stage] = {"status": status, **payload}
        self.state["seeds"][str(seed)]["status"] = "in_progress" if status == "running" else self.state["seeds"][str(seed)]["status"]
        self._save()
        self.event("stage", seed=seed, stage=stage, status=status, **payload)

    @staticmethod
    def environment() -> Dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "SPATIAL_LAB_HOME": str(HOME),
                "HF_HOME": str(HF_CACHE),
                "HUGGINGFACE_HUB_CACHE": str(HF_CACHE / "hub"),
                "PIP_CACHE_DIR": str(PIP_CACHE),
                "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        return env

    def invoke(self, seed: int, stage: str, arguments: Sequence[str]) -> None:
        self.set_stage(seed, stage, "running", command=list(arguments))
        started = time.time()
        completed = subprocess.run(
            [str(RUNTIME), "-u", "-m", "spatial_lab.cli", *arguments],
            cwd=PROJECT,
            env=self.environment(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        output_path = self.run_root / f"seed-{seed}-{safe_name(stage)}.log"
        output_path.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            self.set_stage(
                seed,
                stage,
                "failed",
                returncode=completed.returncode,
                elapsed_seconds=time.time() - started,
                log=str(output_path),
            )
            raise RuntimeError(f"Seed {seed} stage {stage} failed; see {output_path}")
        self.set_stage(
            seed,
            stage,
            "completed",
            elapsed_seconds=time.time() - started,
            log=str(output_path),
        )

    def run_seed(self, seed: int) -> Path:
        dataset = HOME / "datasets" / f"countdown-{self.problems}-seed-{seed}.jsonl"
        result = HOME / "results" / f"batch-{self.problems}-seed-{seed}.json"
        capture_root = HOME / "captures" / f"batch-{self.problems}-seed-{seed}"

        if not dataset.exists():
            self.invoke(seed, "generate", ["generate", "--problems", str(self.problems), "--seed", str(seed)])
        else:
            self.set_stage(seed, "generate", "completed", skipped_existing=True, path=str(dataset))

        captures: List[Path] = []
        for model_id in (*SOURCE_MODELS, TARGET_MODEL):
            output = capture_root / safe_name(model_id)
            captures.append(output)
            metadata = output / "metadata.json"
            if metadata.exists():
                self.set_stage(seed, f"capture-{safe_name(model_id)}", "completed", skipped_existing=True, path=str(output))
                continue
            self.invoke(
                seed,
                f"capture-{safe_name(model_id)}",
                [
                    "capture",
                    "--dataset",
                    str(dataset),
                    "--model-id",
                    model_id,
                    "--output",
                    str(output),
                ],
            )

        if not result.exists():
            self.invoke(
                seed,
                "evaluate",
                [
                    "evaluate",
                    "--dataset",
                    str(dataset),
                    "--sources",
                    *(str(path) for path in captures[:-1]),
                    "--target",
                    str(captures[-1]),
                    "--output",
                    str(result),
                ],
            )
        else:
            self.set_stage(seed, "evaluate", "completed", skipped_existing=True, path=str(result))
        self.state["seeds"][str(seed)]["status"] = "completed"
        self.state["seeds"][str(seed)]["result"] = str(result)
        self._save()
        self.event("seed_complete", seed=seed, result=str(result))
        return result

    def aggregate(self, results: Sequence[Path]) -> Dict[str, Any]:
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in results]
        controllers = ("target_baseline", "static_substrate", "dynamic_substrate", "shuffled_control")
        per_seed = [
            {
                "seed": seed,
                "states": payload["paired_comparisons"]["dynamic_substrate"]["states"],
                **payload["metrics"],
                "dynamic_delta": payload["paired_comparisons"]["dynamic_substrate"]["absolute_delta"],
            }
            for seed, payload in zip(self.seeds, payloads)
        ]
        total_states = sum(item["states"] for item in per_seed)
        weighted = {
            controller: sum(item[controller] * item["states"] for item in per_seed) / max(total_states, 1)
            for controller in controllers
        }
        helped = sum(payload["paired_comparisons"]["dynamic_substrate"]["helped"] for payload in payloads)
        harmed = sum(payload["paired_comparisons"]["dynamic_substrate"]["harmed"] for payload in payloads)
        discordant = helped + harmed
        if discordant:
            tail = sum(math.comb(discordant, k) for k in range(min(helped, harmed) + 1)) / (2**discordant)
            pooled_p = min(1.0, 2.0 * tail)
        else:
            pooled_p = 1.0
        deltas = [item["dynamic_delta"] for item in per_seed]
        summary = {
            "complete": True,
            "seeds": self.seeds,
            "problems_per_seed": self.problems,
            "held_out_states": total_states,
            "weighted_metrics": weighted,
            "dynamic_absolute_delta": weighted["dynamic_substrate"] - weighted["target_baseline"],
            "dynamic_helped": helped,
            "dynamic_harmed": harmed,
            "pooled_mcnemar_exact_p": pooled_p,
            "seed_deltas": deltas,
            "all_seed_deltas_positive": all(delta > 0 for delta in deltas),
            "dynamic_beats_static": weighted["dynamic_substrate"] > weighted["static_substrate"],
            "per_seed": per_seed,
            "finished_at": time.time(),
        }
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def run(self) -> None:
        results: List[Path] = []
        try:
            for seed in self.seeds:
                results.append(self.run_seed(seed))
            summary = self.aggregate(results)
            self.state["status"] = "completed"
            self.state["finished_at"] = time.time()
            self.state["summary"] = str(self.summary_path)
            self._save()
            self.event("complete_task", status="success", summary=summary)
        except Exception as exc:
            self.state["status"] = "failed"
            self.state["error"] = repr(exc)
            self.state["finished_at"] = time.time()
            self._save()
            self.event("complete_task", status="failed", error=repr(exc))
            raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 43, 47, 53, 59])
    parser.add_argument("--problems", type=int, default=400)
    parser.add_argument("--run-root", type=Path, default=HOME / "batch-runs" / "five-seed-400")
    args = parser.parse_args()
    BatchRun(args.seeds, args.problems, args.run_root).run()


if __name__ == "__main__":
    main()
