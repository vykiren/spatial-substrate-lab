"""Fail when tracked text appears to contain credentials or household fingerprints."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "absolute Windows path": re.compile(r"(?i)\b[A-Z]:[\\/]"),
    "Unix home path": re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "IPv4 address": re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"),
    "MAC address": re.compile(r"(?i)\b(?:[0-9A-F]{2}[:-]){5}[0-9A-F]{2}\b"),
    "UUID": re.compile(r"(?i)\b[0-9A-F]{8}-[0-9A-F]{4}-[1-5][0-9A-F]{3}-[89AB][0-9A-F]{3}-[0-9A-F]{12}\b"),
    "common API token": re.compile(r"\b(?:ghp_|github_pat_|hf_|sk-)[A-Za-z0-9_-]{16,}\b"),
}

HARDWARE_MARKERS = tuple(
    "".join(parts)
    for parts in (
        ("NVI", "DIA"),
        ("Ge", "Force"),
        ("R", "TX"),
        ("Ra", "deon"),
        ("Apple ", "M"),
    )
)

# Explicitly approved public attribution. These values may appear in citation,
# package, and repository metadata even if they overlap a local account name.
PUBLIC_IDENTIFIERS = (
    "benjamin everson",
    "vykiren",
    "0009-0008-2980-2388",
)


def tracked_files() -> list[Path]:
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [ROOT / item.decode() for item in completed.stdout.split(b"\0") if item]


def environment_fingerprints() -> set[str]:
    names = ("USERNAME", "USER", "COMPUTERNAME", "HOSTNAME", "USERPROFILE", "HOME", "HOMEPATH")
    return {
        value
        for name in names
        if (value := os.environ.get(name)) and len(value) >= 4 and value.lower() not in {"runner", "root"}
    }


def main() -> int:
    findings: list[str] = []
    fingerprints = environment_fingerprints()
    for path in tracked_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        relative = path.relative_to(ROOT)
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                if label == "IPv4 address" and match.group() in {"0.0.0.0", "127.0.0.1"}:
                    continue
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{relative}:{line}: {label}")
        lowered = text.lower()
        for marker in HARDWARE_MARKERS:
            if marker.lower() in lowered:
                findings.append(f"{relative}: hardware identifier ({marker})")
        fingerprint_text = lowered
        for identifier in PUBLIC_IDENTIFIERS:
            fingerprint_text = fingerprint_text.replace(identifier, "")
        for fingerprint in fingerprints:
            if fingerprint.lower() in fingerprint_text:
                findings.append(f"{relative}: local environment fingerprint")
    if findings:
        print("Privacy scan failed:", file=sys.stderr)
        print("\n".join(sorted(set(findings))), file=sys.stderr)
        return 1
    print("Privacy scan passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
