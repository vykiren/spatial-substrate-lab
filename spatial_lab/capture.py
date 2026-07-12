from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .domain import GroundedState, prompt_for_state, state_features


@dataclass
class CaptureArtifact:
    model_id: str
    layer_index: int
    state_ids: List[str]
    activations: np.ndarray
    action_scores: List[List[float]]
    chosen_indices: List[int]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "activations.npy", self.activations.astype(np.float32))
        metadata = {
            "model_id": self.model_id,
            "layer_index": self.layer_index,
            "state_ids": self.state_ids,
            "action_scores": self.action_scores,
            "chosen_indices": self.chosen_indices,
            "shape": list(self.activations.shape),
        }
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "CaptureArtifact":
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        return cls(
            model_id=metadata["model_id"],
            layer_index=metadata["layer_index"],
            state_ids=list(metadata["state_ids"]),
            activations=np.load(directory / "activations.npy"),
            action_scores=[list(map(float, row)) for row in metadata["action_scores"]],
            chosen_indices=list(map(int, metadata["chosen_indices"])),
        )


def synthetic_capture(
    records: Sequence[GroundedState],
    model_id: str,
    seed: int,
    hidden_size: int = 96,
    competence: float = 0.70,
) -> CaptureArtifact:
    rng = np.random.default_rng(seed)
    grounded = np.asarray([state_features(record) for record in records], dtype=np.float32)
    transform = rng.normal(0.0, 0.8, size=(grounded.shape[1], hidden_size))
    activations = np.tanh(grounded @ transform + rng.normal(0.0, 0.05, size=(len(records), hidden_size)))
    action_scores: List[List[float]] = []
    chosen_indices: List[int] = []
    for record in records:
        scores = rng.gumbel(0.0, 0.8, size=len(record.candidates))
        for index, candidate in enumerate(record.candidates):
            scores[index] += competence if candidate.good else -competence * 0.35
            if candidate.operation == "multiply":
                scores[index] += rng.normal(0.10, 0.03)
        action_scores.append(scores.astype(float).tolist())
        chosen_indices.append(int(np.argmax(scores)))
    return CaptureArtifact(model_id, -1, [record.state_id for record in records], activations, action_scores, chosen_indices)


def _candidate_log_scores(model, tokenizer, prompt_ids, candidate_texts, device) -> List[float]:
    import torch

    sequences = []
    candidate_lengths = []
    for text in candidate_texts:
        candidate_ids = tokenizer.encode(" " + text, add_special_tokens=False)
        sequences.append(prompt_ids + candidate_ids)
        candidate_lengths.append(len(candidate_ids))
    max_length = max(len(sequence) for sequence in sequences)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    input_ids = torch.full((len(sequences), max_length), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for row, sequence in enumerate(sequences):
        tensor = torch.tensor(sequence, dtype=torch.long, device=device)
        input_ids[row, : len(sequence)] = tensor
        attention_mask[row, : len(sequence)] = 1
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()
        log_probs = torch.log_softmax(logits, dim=-1)
    scores: List[float] = []
    prompt_length = len(prompt_ids)
    for row, candidate_length in enumerate(candidate_lengths):
        total = 0.0
        for offset in range(candidate_length):
            token_position = prompt_length + offset
            token_id = int(input_ids[row, token_position])
            total += float(log_probs[row, token_position - 1, token_id].item())
        scores.append(total / max(candidate_length, 1))
    return scores


def capture_huggingface(
    records: Sequence[GroundedState],
    model_id: str,
    cache_dir: Path,
    device: str = "cuda",
    layer_fraction: float = 0.65,
    limit: Optional[int] = None,
    progress_path: Optional[Path] = None,
    checkpoint_dir: Optional[Path] = None,
) -> CaptureArtifact:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    selected = list(records[:limit] if limit else records)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=str(cache_dir))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            cache_dir=str(cache_dir),
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
    except TypeError:
        # Transformers 4.x used torch_dtype; 5.x renamed it to dtype.
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            cache_dir=str(cache_dir),
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
    model.eval()
    state_ids: List[str] = []
    activations: List[np.ndarray] = []
    action_scores: List[List[float]] = []
    chosen_indices: List[int] = []
    layer_index: Optional[int] = None

    if checkpoint_dir is not None and (checkpoint_dir / "metadata.json").exists():
        previous = CaptureArtifact.load(checkpoint_dir)
        if previous.model_id != model_id:
            raise ValueError(
                f"Checkpoint model mismatch: expected {model_id}, found {previous.model_id}"
            )
        state_ids.extend(previous.state_ids)
        activations.extend(previous.activations)
        action_scores.extend(previous.action_scores)
        chosen_indices.extend(previous.chosen_indices)
        layer_index = previous.layer_index
        completed = set(previous.state_ids)
        selected = [record for record in selected if record.state_id not in completed]

    for index, record in enumerate(selected):
        prompt = prompt_for_state(record)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        hidden_states = output.hidden_states
        if layer_index is None:
            layer_index = min(max(1, round((len(hidden_states) - 1) * layer_fraction)), len(hidden_states) - 1)
        activation = hidden_states[layer_index][0, -1].float().cpu().numpy()
        scores = _candidate_log_scores(
            model,
            tokenizer,
            prompt_ids,
            [candidate.text for candidate in record.candidates],
            device,
        )
        state_ids.append(record.state_id)
        activations.append(activation)
        action_scores.append(scores)
        chosen_indices.append(int(np.argmax(scores)))
        if progress_path is not None and ((index + 1) % 5 == 0 or index + 1 == len(selected)):
            progress_path.parent.mkdir(parents=True, exist_ok=True)
            progress_path.write_text(
                json.dumps(
                    {
                        "model_id": model_id,
                        "completed": len(state_ids),
                        "remaining": len(selected) - index - 1,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if checkpoint_dir is not None:
                CaptureArtifact(
                    model_id=model_id,
                    layer_index=int(layer_index or 0),
                    state_ids=list(state_ids),
                    activations=np.stack(activations),
                    action_scores=list(action_scores),
                    chosen_indices=list(chosen_indices),
                ).save(checkpoint_dir)
    if not activations:
        raise RuntimeError("No activation records were captured")
    return CaptureArtifact(
        model_id=model_id,
        layer_index=int(layer_index or 0),
        state_ids=state_ids,
        activations=np.stack(activations),
        action_scores=action_scores,
        chosen_indices=chosen_indices,
    )


def capture_accuracy(records: Sequence[GroundedState], artifact: CaptureArtifact) -> float:
    by_id: Dict[str, GroundedState] = {record.state_id: record for record in records}
    correct = 0
    total = 0
    for state_id, chosen in zip(artifact.state_ids, artifact.chosen_indices):
        record = by_id[state_id]
        if 0 <= chosen < len(record.candidates):
            correct += int(record.candidates[chosen].good)
            total += 1
    return correct / max(total, 1)
