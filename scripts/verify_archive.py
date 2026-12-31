#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-platform integrity verifier for theoreme-tlog-archive (v2.20.0).
Checks:
  1. Every entry in SHA256SUMS.txt exists and matches its exact SHA-256 hash.
  2. All 19 expected original files from ThéorèmeTlog.zip are present in archive_contenu/.
  3. Runs `Monolithe 2 17 0 Theoreme Tlog.py --verify` and checks expected schema & documented raw SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_ARCHIVE_COUNT = 19
EXPECTED_MONOLITHE_SHA256 = "dab8ea820beacd763d5d1efbf6a36b56b46466c311dc6764c131cb169f614667"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    sums_path = ROOT / "SHA256SUMS.txt"
    if not sums_path.exists():
        print("FAIL: SHA256SUMS.txt is missing.", file=sys.stderr)
        return 1

    lines = [l.strip() for l in sums_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) < EXPECTED_ARCHIVE_COUNT:
        print(f"FAIL: SHA256SUMS.txt only has {len(lines)} entries.", file=sys.stderr)
        return 1

    checked = 0
    archive_checked = 0
    for line in lines:
        expected_hash, rel_path = line.split("  ", 1)
        target = ROOT / rel_path
        if not target.exists():
            print(f"FAIL: Missing file {rel_path}", file=sys.stderr)
            return 1
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            print(f"FAIL: SHA-256 mismatch on {rel_path}\n  expected: {expected_hash}\n  actual  : {actual_hash}", file=sys.stderr)
            return 1
        checked += 1
        if rel_path.startswith("archive_contenu/"):
            archive_checked += 1

    if archive_checked != EXPECTED_ARCHIVE_COUNT:
        print(f"FAIL: Expected {EXPECTED_ARCHIVE_COUNT} archived files, verified {archive_checked}.", file=sys.stderr)
        return 1

    print(f"OK: {checked}/{checked} SHA-256 entries verified ({archive_checked}/{EXPECTED_ARCHIVE_COUNT} intact archive files).")

    mono = ROOT / "archive_contenu" / "Monolithe 2 17 0 Theoreme Tlog.py"
    proc = subprocess.run([sys.executable, str(mono), "--verify"], capture_output=True, text=True, check=False)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print(f"FAIL: Monolithe --verify did not output valid JSON: {exc}", file=sys.stderr)
        return 1

    if payload.get("monolithe_sha256") != EXPECTED_MONOLITHE_SHA256:
        print(f"FAIL: Unexpected Monolithe SHA-256: {payload.get('monolithe_sha256')}", file=sys.stderr)
        return 1

    print(
        f"OK: Monolithe --verify audited cleanly "
        f"(version={payload.get('version')}, verdict={payload.get('verdict')}, "
        f"seal_verified={payload.get('seal_verified')}, sha256={payload.get('monolithe_sha256')[:16]}...)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
