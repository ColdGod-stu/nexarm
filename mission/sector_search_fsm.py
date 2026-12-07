#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Search one registered tag in the measured ±30° sector; never grasp."""
from __future__ import annotations

import argparse
import enum
import json
import subprocess
import sys
import time
from pathlib import Path

from .runtime_paths import resolve_runtime, workstation_guard_required
from .target_registry_fsm import DEFAULT_REGISTRY, load_registry


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = resolve_runtime(ROOT)
GUARD = ROOT / "scripts" / "runtime_guard.py"
PLAN = ROOT / "configs" / "search_sector_measure_plan.json"


class State(str, enum.Enum):
    PREFLIGHT = "PREFLIGHT"
    CONNECT_CAMERA = "CONNECT_CAMERA"
    CONNECT_ARM = "CONNECT_ARM"
    SCAN_POSE = "SCAN_POSE"
    CANDIDATE = "CANDIDATE"
    FOUND = "FOUND"
    NOT_FOUND = "NOT_FOUND"
    RESET = "RESET"
    RESET_DONE = "RESET_DONE"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


def _selected_poses(plan: dict, wide_scan: bool) -> list[dict]:
    if wide_scan:
        return list(plan["poses"])
    return [pose for pose in plan["poses"]
            if abs(float(pose["planned_azimuth_deg"])) <= 15.0]


def dry_plan(tag_id: int, registry_path: Path, wide_scan: bool = False) -> dict:
    registry = load_registry(registry_path)
    item = registry["targets"].get(str(tag_id))
    if item is None or item.get("enabled") is not True:
        raise ValueError("target ID%d is not enabled" % tag_id)
    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    return {
        "ok": True,
        "state": "DRY_PLAN",
        "target": {"tag_id": tag_id, "object_type": item["object_type"],
                   "tag_mm": float(item["tag_mm"])},
        "search_mode": "wide_15_pose" if wide_scan else "demo_9_pose",
        "poses": [p["command"] for p in _selected_poses(plan, wide_scan)],
        "hardware_touched": False,
    }


def execute(tag_id: int, registry_path: Path, frames_per_pose: int = 5,
            wide_scan: bool = False, *, simulation=None) -> dict:
    dry = dry_plan(tag_id, registry_path, wide_scan)
    target = dry["target"]
    events = [{"state": State.PREFLIGHT.value, "target": target}]
    if simulation is None and workstation_guard_required(ROOT, RUNTIME):
        if subprocess.run([sys.executable, str(GUARD), "check"],
                          check=False).returncode:
            return {"ok": False, "state": State.FAILED.value,
                    "error": "runtime_guard_failed", "events": events}
    sys.path.insert(0, str(RUNTIME))
    import numpy as np
    from tag_detect import detect_tag

    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    if simulation is None:
        import arm_look
        import live_view as LV
        from he_capture import Arm, find_arm_port
        intr = np.load(str(RUNTIME / "camera_intrinsics.npz"))
        K, D = intr["K"], intr["D"]
    else:
        K, D = simulation.intrinsics()
    arm = None
    sp = None
    found = None
    best_score = float("inf")
    try:
        events.append({"state": State.CONNECT_CAMERA.value})
        if simulation is None:
            sp = arm_look.cam_open()
            if sp is None:
                raise RuntimeError("camera_open_failed")
            port = find_arm_port()
            if not port:
                raise RuntimeError("arm_port_not_found")
            events.append({"state": State.CONNECT_ARM.value, "port": port})
            arm = Arm(port)
        else:
            events.append({"state": State.CONNECT_ARM.value, "backend": "gazebo"})
            arm = simulation
        poses = _selected_poses(plan, wide_scan)
        for index, pose in enumerate(poses, 1):
            command = [float(v) for v in pose["command"]]
            events.append({"state": State.SCAN_POSE.value,
                           "index": index, "name": pose["name"],
                           "command": command})
            print("[SCAN %d/%d] %s %s" %
                  (index, len(poses), pose["name"], command), flush=True)
            arm.move(*command, ms=1800)
            time.sleep(2.2)
            actual = arm.pose(1.0)
            streak = 0
            last = None
            for frame_index in range(frames_per_pose):
                image = LV.grab_frame(sp) if simulation is None else simulation.grab()
                detection = (detect_tag(image, target["tag_mm"], K, D,
                                        target_id=tag_id)
                             if image is not None else None)
                if detection is None:
                    streak = 0
                else:
                    streak += 1
                    last = detection
                    if streak >= 3:
                        break
                time.sleep(0.15)
            if streak >= 3 and last is not None:
                u, v = (float(last["pixel"][0]), float(last["pixel"][1]))
                offset = ((u - 310.0) ** 2 + (v - 240.0) ** 2) ** 0.5
                small_penalty = max(0.0, 70.0 - float(last["side_px"])) * 4.0
                score = offset + 0.15 * command[2] + small_penalty
                candidate = {
                    "pose_name": pose["name"],
                    "command": command,
                    "actual_reported_pose": actual,
                    "pixel": [u, v],
                    "pixel_offset": offset,
                    "selection_score": score,
                    "t_cam_mm": [float(v) for v in last["t_cam"]],
                    "side_px": float(last["side_px"]),
                    "consecutive_hits": streak,
                }
                events.append({"state": State.CANDIDATE.value, **candidate})
                print("[CANDIDATE] ID%d at %s pixel=(%.1f,%.1f) off=%.1f streak=%d" %
                      (tag_id, pose["name"], u, v, offset, streak), flush=True)
                if score < best_score:
                    best_score, found = score, candidate
                if offset < 150.0:
                    print("[EARLY_ACCEPT] offset %.1f < 150px" % offset, flush=True)
                    break
                continue
            print("[MISS] ID%d at %s" % (tag_id, pose["name"]), flush=True)
        terminal = State.FOUND if found else State.NOT_FOUND
        if found is not None:
            events.append({"state": State.FOUND.value, **found})
            print("[FOUND] ID%d best=%s pixel=(%.1f,%.1f) off=%.1f" %
                  (tag_id, found["pose_name"], found["pixel"][0],
                   found["pixel"][1], found["pixel_offset"]), flush=True)
        else:
            events.append({"state": State.NOT_FOUND.value})
        return {"ok": found is not None, "state": terminal.value,
                "target": target, "found": found, "events": events}
    except Exception as exc:
        events.append({"state": State.FAILED.value, "error": str(exc)})
        return {"ok": False, "state": State.FAILED.value,
                "target": target, "error": str(exc), "events": events}
    finally:
        if arm is not None and simulation is None:
            events.append({"state": State.RESET.value})
            arm.reset()
            pose = arm.pose(1.0)
            if pose is not None:
                arm.move(pose["x"], pose["y"], pose["z"], pose["pitch"],
                         0, -95, ms=1600)
                time.sleep(2.0)
            events.append({"state": State.RESET_DONE.value})
            arm.close()
        if sp is not None:
            arm_look.cam_close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag_id", type=int)
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--wide-scan", action="store_true",
                    help="include the measured ±30° boundary poses (15 instead of 9)")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    if not args.execute:
        result = dry_plan(args.tag_id, args.registry, args.wide_scan)
    elif not args.yes:
        print("[X] real search requires --execute --yes")
        return 9
    else:
        result = execute(args.tag_id, args.registry, args.frames, args.wide_scan)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else (3 if result["state"] == "NOT_FOUND" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
