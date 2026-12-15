#!/usr/bin/env python3
"""Run all exact finite verification suites for Papers 1 and 2 in isolated mode."""
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ("Paper 1 — Symmetric Free-Fermion Telescoping & Theorems 1–9", "verify_paper1.py"),
    ("Paper 1 — Matching gamma = 1/2 Impossibility Barriers", "verify_beyond_half.py"),
    ("Paper 2 — Elementary Spectrum-Free P Lower Bound (7 Suites)", "verify_paper2.py"),
]


def main() -> int:
    t0 = time.perf_counter()
    for label, name in SCRIPTS:
        path = ROOT / name
        print(f"==> Running {label} ({name}) ...")
        s0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-B", "-W", "error", str(path)], check=False)
        dt = time.perf_counter() - s0
        if proc.returncode != 0:
            print(f"FAIL: {name} exited with code {proc.returncode} after {dt:.2f}s", file=sys.stderr)
            return proc.returncode
        print(f"PASS: {name} ({dt:.2f}s)\n")
    print(f"ALL {len(SCRIPTS)} VERIFICATION SUITES PASSED ({time.perf_counter() - t0:.2f}s total).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
