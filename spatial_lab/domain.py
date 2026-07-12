from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


Numbers = Tuple[int, ...]


@dataclass(frozen=True)
class Candidate:
    left: int
    right: int
    operation: str
    result: int
    next_numbers: Numbers
    schema: str
    text: str
    good: bool


@dataclass(frozen=True)
class GroundedState:
    state_id: str
    problem_id: str
    split: str
    numbers: Numbers
    target: int
    depth: int
    candidates: Tuple[Candidate, ...]


def canonical_numbers(values: Iterable[int]) -> Numbers:
    return tuple(sorted(int(value) for value in values))


def state_key(numbers: Numbers, target: int) -> Tuple[Numbers, int]:
    return canonical_numbers(numbers), int(target)


def _schema(numbers: Numbers, i: int, j: int, operation: str) -> str:
    ordered = sorted((value, index) for index, value in enumerate(numbers))
    rank = {original: position for position, (_, original) in enumerate(ordered)}
    a, b = sorted((rank[i], rank[j]))
    return f"{operation}:r{a}:r{b}:n{len(numbers)}"


def raw_candidates(numbers: Numbers) -> List[Tuple[int, int, str, int, Numbers, str, str]]:
    numbers = canonical_numbers(numbers)
    candidates: List[Tuple[int, int, str, int, Numbers, str, str]] = []
    seen = set()
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            left, right = numbers[i], numbers[j]
            operations = [
                ("add", left + right, f"add {left} and {right}"),
                ("multiply", left * right, f"multiply {left} and {right}"),
            ]
            difference = abs(left - right)
            if difference > 0:
                operations.append(("subtract", difference, f"subtract {min(left, right)} from {max(left, right)}"))
            larger, smaller = max(left, right), min(left, right)
            if smaller != 0 and larger % smaller == 0:
                operations.append(("divide", larger // smaller, f"divide {larger} by {smaller}"))
            remaining = [value for index, value in enumerate(numbers) if index not in {i, j}]
            for operation, result, text in operations:
                if result <= 0 or result > 200:
                    continue
                nxt = canonical_numbers((*remaining, result))
                signature = (nxt, operation, left, right)
                if signature in seen:
                    continue
                seen.add(signature)
                candidates.append((left, right, operation, result, nxt, _schema(numbers, i, j, operation), text))
    return candidates


@lru_cache(maxsize=None)
def solvable(numbers: Numbers, target: int) -> bool:
    numbers = canonical_numbers(numbers)
    if target in numbers:
        return True
    if len(numbers) <= 1:
        return False
    return any(solvable(candidate[4], target) for candidate in raw_candidates(numbers))


def labeled_candidates(numbers: Numbers, target: int) -> Tuple[Candidate, ...]:
    output = []
    for left, right, operation, result, nxt, schema, text in raw_candidates(numbers):
        output.append(
            Candidate(
                left=left,
                right=right,
                operation=operation,
                result=result,
                next_numbers=nxt,
                schema=schema,
                text=text,
                good=solvable(nxt, target),
            )
        )
    return tuple(output)


def choose_solution_step(numbers: Numbers, target: int) -> Optional[Candidate]:
    good = [candidate for candidate in labeled_candidates(numbers, target) if candidate.good]
    if not good:
        return None
    good.sort(key=lambda item: (target not in item.next_numbers, len(item.next_numbers), item.operation, item.text))
    return good[0]


def make_target(rng: random.Random, numbers: Numbers) -> Optional[int]:
    current = list(numbers)
    while len(current) > 1:
        i, j = sorted(rng.sample(range(len(current)), 2), reverse=True)
        left, right = current.pop(i), current.pop(j)
        options = [left + right, left * right, abs(left - right)]
        larger, smaller = max(left, right), min(left, right)
        if smaller and larger % smaller == 0:
            options.append(larger // smaller)
        options = [value for value in options if 1 <= value <= 100]
        if not options:
            return None
        current.append(rng.choice(options))
    target = current[0]
    return target if target > 1 else None


def generate_dataset(
    problems: int,
    seed: int = 17,
    train_fraction: float = 0.75,
    number_min: int = 1,
    number_max: int = 9,
    id_prefix: str = "",
) -> List[GroundedState]:
    if number_min < 1 or number_max < number_min:
        raise ValueError("number range must satisfy 1 <= number_min <= number_max")
    rng = random.Random(seed)
    records: List[GroundedState] = []
    seen_problems = set()
    attempts = 0
    while len(seen_problems) < problems and attempts < problems * 100:
        attempts += 1
        numbers = canonical_numbers(rng.randint(number_min, number_max) for _ in range(4))
        target = make_target(rng, numbers)
        key = (numbers, target)
        if target is None or key in seen_problems or target in numbers or not solvable(numbers, target):
            continue
        seen_problems.add(key)
        problem_index = len(seen_problems) - 1
        problem_id = f"{id_prefix}p{problem_index:05d}"
        split = "train" if problem_index < int(problems * train_fraction) else "test"
        state_numbers = numbers
        depth = 0
        while target not in state_numbers and len(state_numbers) > 1:
            candidates = labeled_candidates(state_numbers, target)
            if not candidates or not any(candidate.good for candidate in candidates):
                break
            state_id = f"{problem_id}:d{depth}"
            records.append(
                GroundedState(
                    state_id=state_id,
                    problem_id=problem_id,
                    split=split,
                    numbers=state_numbers,
                    target=target,
                    depth=depth,
                    candidates=candidates,
                )
            )
            chosen = choose_solution_step(state_numbers, target)
            if chosen is None:
                break
            state_numbers = chosen.next_numbers
            depth += 1
    if len(seen_problems) < problems:
        raise RuntimeError(f"Generated only {len(seen_problems)} of {problems} requested problems")
    return records


def save_dataset(records: Sequence[GroundedState], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = asdict(record)
            payload["numbers"] = list(record.numbers)
            payload["candidates"] = [asdict(candidate) for candidate in record.candidates]
            for candidate in payload["candidates"]:
                candidate["next_numbers"] = list(candidate["next_numbers"])
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def load_dataset(path: Path) -> List[GroundedState]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            candidates = tuple(
                Candidate(
                    **{
                        **candidate,
                        "next_numbers": tuple(candidate["next_numbers"]),
                    }
                )
                for candidate in payload["candidates"]
            )
            records.append(
                GroundedState(
                    state_id=payload["state_id"],
                    problem_id=payload["problem_id"],
                    split=payload["split"],
                    numbers=tuple(payload["numbers"]),
                    target=payload["target"],
                    depth=payload["depth"],
                    candidates=candidates,
                )
            )
    return records


def state_features(state: GroundedState, width: int = 24) -> List[float]:
    numbers = list(state.numbers)
    padded = numbers + [0] * (4 - len(numbers))
    target = max(state.target, 1)
    features = [value / 100.0 for value in padded]
    features.extend([
        state.target / 100.0,
        len(numbers) / 4.0,
        sum(numbers) / 200.0,
        max(numbers) / 100.0,
        min(numbers) / 100.0,
        float(state.target in numbers),
    ])
    for left in range(4):
        for right in range(left + 1, 4):
            a, b = padded[left], padded[right]
            features.extend([(a + b) / 200.0, abs(a - b) / 100.0])
    features.append(sum(abs(value - target) for value in numbers) / 400.0)
    return (features + [0.0] * width)[:width]


def prompt_for_state(state: GroundedState) -> str:
    options = "; ".join(candidate.text for candidate in state.candidates)
    return (
        "You are solving a grounded arithmetic puzzle. "
        f"Current numbers: {', '.join(map(str, state.numbers))}. Target: {state.target}. "
        f"Choose exactly one next operation from: {options}.\nNext operation:"
    )
