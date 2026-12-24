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

# Generic local-path guard + SHA-256 digests of forbidden internal identifiers
# (avoids embedding plaintext private codenames inside public verifier scripts).
FORBIDDEN_PATH_RE = re.compile(r"/(?:home|mnt)/[A-Za-z0-9_.-]+/")
FORBIDDEN_TOKEN_SHA256 = {
    "7a36bf07519a231935185e0827c1641117d1c7f0d41bf87e617509412d2ac1ee",
    "2c7a92cb7e394033f87f2e2367e787e997111ac5c2cbf8fd6fb1531f92e1be53",
    "43c46b916752862339fe327bcea970271a9e3270d10a3dcb02f479c407bab1d1",
    "25fcc7018bc44681e7e339a8a37fdd6c51d40c24a7745bf52b2afb63f391afe8",
    "6761bca9dc5f33039ad51ec949d1f3d96f5b07902eec1a977eab6ca512f40200",
}
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{4,}")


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
            if FORBIDDEN_PATH_RE.search(txt):
                errors.append(f"FORBIDDEN_LOCAL_PATH in {rel}")
            for tok in set(TOKEN_RE.findall(txt)):
                if hashlib.sha256(tok.lower().encode("utf-8")).hexdigest() in FORBIDDEN_TOKEN_SHA256:
                    errors.append(f"FORBIDDEN_INTERNAL_TOKEN in {rel}")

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
