#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lock and verify the exact NexArm runtime used for real-arm runs.

This tool is deliberately read-only unless ``freeze`` is requested.  It does
not open a serial port and never moves hardware.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import platform
import sys
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
REPO = WORKSPACE / "nexarm"
RUNTIME = WORKSPACE / "_merged_src"
MIRROR = REPO / "pipeline_v6"
BASELINE = REPO / "configs" / "runtime_baseline.json"

CRITICAL_FILES = (
    "pipeline6.py",
    "he_capture.py",
    "arm_look.py",
    "live_view.py",
    "pull_file.py",
    "tag_detect.py",
    "camera_intrinsics.npz",
    "camera_intrinsics.json",
    "gravity_model.py",
    "sag_model.json",
    "zero_offset.json",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(root: Path) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for name in CRITICAL_FILES:
        path = root / name
        result[name] = {
            "present": path.is_file(),
            "sha256": sha256(path) if path.is_file() else None,
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    return result


def snapshot() -> dict[str, object]:
    runtime = inventory(RUNTIME)
    mirror = inventory(MIRROR)
    different = [
        name for name in CRITICAL_FILES
        if runtime[name]["sha256"] != mirror[name]["sha256"]
    ]
    return {
        "schema_version": 1,
        "recorded_at": _dt.datetime.now().astimezone().isoformat(),
        "workspace": str(WORKSPACE),
        "runtime_dir": str(RUNTIME),
        "mirror_dir": str(MIRROR),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "runtime": runtime,
        "mirror": mirror,
        "runtime_mirror_differences": different,
    }


def print_status(snap: dict[str, object]) -> None:
    print("NexArm runtime guard")
    print("  runtime:", snap["runtime_dir"])
    print("  mirror :", snap["mirror_dir"])
    print("  python :", snap["python_executable"])
    print()
    print("  file                         runtime       mirror        equal")
    for name in CRITICAL_FILES:
        r = snap["runtime"][name]  # type: ignore[index]
        m = snap["mirror"][name]   # type: ignore[index]
        rh = (r["sha256"] or "MISSING")[:12]  # type: ignore[index]
        mh = (m["sha256"] or "MISSING")[:12]  # type: ignore[index]
        print(f"  {name:28s} {rh:12s}  {mh:12s}  {rh == mh}")


def freeze() -> int:
    snap = snapshot()
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(
        json.dumps(snap, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print_status(snap)
    print("\n[OK] baseline written:", BASELINE)
    if snap["runtime_mirror_differences"]:
        print("[WARN] runtime and mirror differ; the difference is now explicit,")
        print("       but must be reconciled before declaring the mirror deployable.")
    return 0


def check(strict_mirror: bool = False) -> int:
    if not BASELINE.is_file():
        print("[X] runtime baseline is missing:", BASELINE)
        print("    Run: runtime_guard.py freeze")
        return 2
    expected = json.loads(BASELINE.read_text(encoding="utf-8-sig"))
    current = snapshot()
    changed: list[str] = []
    for side in ("runtime", "mirror"):
        for name in CRITICAL_FILES:
            old = expected[side][name]["sha256"]
            new = current[side][name]["sha256"]  # type: ignore[index]
            if old != new:
                changed.append(f"{side}:{name}")
    print_status(current)
    if changed:
        print("\n[X] baseline drift detected:")
        for item in changed:
            print("   ", item)
        print("    Inspect the diff; freeze a new baseline only after review.")
        return 3
    differences = current["runtime_mirror_differences"]
    if differences:
        print("\n[WARN] known runtime/mirror differences:")
        for name in differences:  # type: ignore[union-attr]
            print("   ", name)
        if strict_mirror:
            print("[X] --strict-mirror requires byte-identical critical files")
            return 4
    print("\n[OK] runtime matches the frozen baseline")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show current hashes; do not compare or write")
    sub.add_parser("freeze", help="write the reviewed current state as baseline")
    p_check = sub.add_parser("check", help="fail if either tree drifted")
    p_check.add_argument("--strict-mirror", action="store_true")
    args = ap.parse_args()
    if args.command == "status":
        print_status(snapshot())
        return 0
    if args.command == "freeze":
        return freeze()
    return check(args.strict_mirror)


if __name__ == "__main__":
    raise SystemExit(main())
