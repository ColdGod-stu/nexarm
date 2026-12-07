#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Resolve and order requested targets without touching hardware."""
from __future__ import annotations

import argparse
import enum
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "configs" / "target_registry.json"
VALID_TYPES = {"bottle", "bag"}
VALID_PLACE_CORNERS = {"左后", "右后", "左前", "右前"}


class State(str, enum.Enum):
    LOAD_REGISTRY = "LOAD_REGISTRY"
    VALIDATE_REGISTRY = "VALIDATE_REGISTRY"
    VALIDATE_REQUEST = "VALIDATE_REQUEST"
    SORT_TARGETS = "SORT_TARGETS"
    READY = "READY"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class TargetRequest:
    tag_id: int
    object_type: str


class RegistryError(ValueError):
    pass


def _event(state: State, detail: str) -> dict:
    return {"state": state.value, "detail": detail}


def load_registry(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema_version") != 1:
        raise RegistryError("unsupported registry schema")
    locked = data.get("locked_target_ids")
    if not isinstance(locked, list) or not locked:
        raise RegistryError("locked_target_ids must be a non-empty list")
    if len(locked) != len(set(locked)) or not all(isinstance(v, int) for v in locked):
        raise RegistryError("locked_target_ids must contain unique integers")
    targets = data.get("targets")
    if not isinstance(targets, dict):
        raise RegistryError("targets must be an object")
    if set(targets) != {str(v) for v in locked}:
        raise RegistryError("targets must exactly match locked_target_ids")
    for tag_id in locked:
        item = targets[str(tag_id)]
        if item.get("object_type") not in VALID_TYPES:
            raise RegistryError("invalid object_type for ID%d" % tag_id)
        size = item.get("tag_mm")
        if not isinstance(size, (int, float)) or not 5.0 <= float(size) <= 200.0:
            raise RegistryError("invalid tag_mm for ID%d" % tag_id)
        if not item.get("grasp_profile"):
            raise RegistryError("missing grasp_profile for ID%d" % tag_id)
        if item.get("place_corner") not in VALID_PLACE_CORNERS:
            raise RegistryError("invalid place_corner for ID%d" % tag_id)
        if item.get("enabled") is not True:
            raise RegistryError("locked target ID%d is not enabled" % tag_id)
    return data


def resolve_requests(registry: dict, requests: Iterable[TargetRequest]) -> list[dict]:
    requested = list(requests)
    if not requested:
        raise RegistryError("request is empty")
    ids = [r.tag_id for r in requested]
    if len(ids) != len(set(ids)):
        raise RegistryError("duplicate target ID in request")
    locked = set(registry["locked_target_ids"])
    unknown = sorted(set(ids) - locked)
    if unknown:
        raise RegistryError("target IDs are not locked: %s" % unknown)
    resolved = []
    for request in requested:
        if request.object_type not in VALID_TYPES:
            raise RegistryError("invalid requested type: %s" % request.object_type)
        item = registry["targets"][str(request.tag_id)]
        if item["object_type"] != request.object_type:
            raise RegistryError(
                "type mismatch for ID%d: requested %s, registry %s" %
                (request.tag_id, request.object_type, item["object_type"]))
        resolved.append({
            "tag_id": request.tag_id,
            "object_type": item["object_type"],
            "tag_mm": float(item["tag_mm"]),
            "grasp_profile": item["grasp_profile"],
            "place_corner": item["place_corner"],
        })
    return sorted(resolved, key=lambda item: item["tag_id"])


def run_fsm(path: Path, requests: Iterable[TargetRequest]) -> dict:
    events = [_event(State.LOAD_REGISTRY, str(path))]
    try:
        registry = load_registry(path)
        events.append(_event(State.VALIDATE_REGISTRY, "registry valid"))
        events.append(_event(State.VALIDATE_REQUEST, "validating request"))
        targets = resolve_requests(registry, requests)
        events.append(_event(State.SORT_TARGETS, "ascending numeric tag ID"))
        events.append(_event(State.READY, "%d targets ready" % len(targets)))
        return {"ok": True, "state": State.READY.value,
                "targets": targets, "events": events}
    except (OSError, json.JSONDecodeError, RegistryError) as exc:
        events.append(_event(State.REJECTED, str(exc)))
        return {"ok": False, "state": State.REJECTED.value,
                "error": str(exc), "targets": [], "events": events}


def _parse_request(value: str) -> TargetRequest:
    try:
        type_name, id_text = value.split(":", 1)
        return TargetRequest(int(id_text), type_name.lower())
    except Exception as exc:
        raise argparse.ArgumentTypeError("use TYPE:ID, e.g. bottle:190") from exc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--target", action="append", type=_parse_request,
                    help="repeatable TYPE:ID; default is every locked target")
    args = ap.parse_args()
    if args.target:
        requests = args.target
    else:
        registry = load_registry(args.registry)
        requests = [TargetRequest(tag_id, registry["targets"][str(tag_id)]["object_type"])
                    for tag_id in registry["locked_target_ids"]]
    result = run_fsm(args.registry, requests)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
