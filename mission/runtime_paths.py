"""Resolve the validated runtime layout on workstation and deployed Orin."""
from __future__ import annotations

import os
from pathlib import Path


def resolve_runtime(root: Path) -> Path:
    override = os.environ.get("NEXARM_RUNTIME_DIR")
    candidates = ([Path(override)] if override else []) + [
        root.parent / "_merged_src",   # workstation authoritative runtime
        root / "pipeline_v6",          # repository / Orin package layout
    ]
    for candidate in candidates:
        if (candidate / "pipeline6.py").is_file():
            return candidate.resolve()
    raise FileNotFoundError("no NexArm runtime found: %s" % candidates)


def workstation_guard_required(root: Path, runtime: Path) -> bool:
    return runtime.resolve() == (root.parent / "_merged_src").resolve()
