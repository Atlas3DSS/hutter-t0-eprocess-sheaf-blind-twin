#!/usr/bin/env python3
"""Deterministic verifier for hutter-t0-eprocess-sheaf-blind-twin."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_LEAKS = [
    r"/home/orwel",
    r"atlas-mtd2x2",
    r"atlas-mirror-twin-darkly",
    r"exp3h",
    r"EXPERIMENT_3H",
    r"slp-auslan-voice",
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tracked_files() -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if rel.parts[0] == ".git" or rel.name == "SHA256SUMS.txt" or "__pycache__" in rel.parts:
            continue
        out.append(p)
    return out


def write_sums() -> None:
    lines = [f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}" for p in tracked_files()]
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-sums", action="store_true")
    args = ap.parse_args()
    if args.write_sums:
        write_sums()

    errors: list[str] = []
    for pc in ROOT.rglob("__pycache__"):
        errors.append(f"PYCACHE_FOUND: {pc.relative_to(ROOT)}")

    priors = json.loads((ROOT / "prereg/PRIORS_T0.json").read_text(encoding="utf-8"))
    prereg = json.loads((ROOT / "prereg/PREREG_HUTTER_T0_BLIND_EXP.json").read_text(encoding="utf-8"))
    if priors.get("certifies_zero_unknowns") is not False:
        errors.append("PRIORS_T0 certifies_zero_unknowns must be false")
    if prereg.get("certifies_zero_unknowns") is not False:
        errors.append("PREREG certifies_zero_unknowns must be false")

    for p in tracked_files():
        rel = p.relative_to(ROOT).as_posix()
        txt = p.read_text(encoding="utf-8")
        if rel != "scripts/verify_hutter_repo.py":
            for pat in FORBIDDEN_LEAKS:
                if re.search(pat, txt):
                    errors.append(f"FORBIDDEN_LEAK ({pat}) in {rel}")

    res = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-p", "test_*.py"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        errors.append(f"UNITTESTS_FAILED: {res.stdout}\n{res.stderr}")

    sums_path = ROOT / "SHA256SUMS.txt"
    if not sums_path.exists():
        errors.append("MISSING_SHA256SUMS")
    else:
        rec = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, rel = line.split("  ", 1)
                rec[rel] = h
        cur = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in tracked_files()}
        if rec != cur:
            errors.append("SHA256SUMS_MISMATCH")

    if errors:
        print("VERIFY_HUTTER_REPO: FAIL")
        for e in errors:
            print("  -", e)
        return 1

    print(f"VERIFY_HUTTER_REPO: PASS (tracked_files={len(tracked_files())}, sha256sums=OK, leaks=0, tests=OK)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
