#!/usr/bin/env python3
"""Gate-driven stage controller for the SemCity reproduction.

This controller never marks a gate as passed without an existing evidence file
and never advances while a gate is blocked or missing.  It updates only the
machine-readable reproduction state; the active Codex goal/plan mirrors it.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
STAGES_PATH = ROOT / "repro" / "stages.yaml"
STATE_PATH = ROOT / "repro" / "state" / "state.json"


def load() -> tuple[dict, dict]:
    stages = yaml.safe_load(STAGES_PATH.read_text(encoding="utf-8"))["stages"]
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {stage["id"]: stage for stage in stages}, state


def save(state: dict) -> None:
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def current(stages: dict, state: dict) -> dict:
    return stages[state["current_stage"]]


def show(stages: dict, state: dict) -> None:
    stage = current(stages, state)
    passed = set(state.get("passed_gates", []))
    blocked = set(state.get("blocked_gates", []))
    print(f"stage={stage['id']} name={stage['name']} status={state['status']}")
    print(f"goal={stage['goal']}")
    for gate in stage["gates"]:
        mark = "PASS" if gate in passed else "BLOCKED" if gate in blocked else "PENDING"
        print(f"{mark:7} {gate}")


def pass_gate(stages: dict, state: dict, gate: str, evidence: str) -> None:
    stage = current(stages, state)
    if gate not in stage["gates"]:
        raise SystemExit(f"gate {gate!r} does not belong to stage {stage['id']}")
    evidence_path = Path(evidence).resolve()
    if not evidence_path.is_file():
        raise SystemExit(f"evidence file does not exist: {evidence_path}")
    passed = set(state.get("passed_gates", []))
    blocked = set(state.get("blocked_gates", []))
    passed.add(gate)
    blocked.discard(gate)
    state["passed_gates"] = sorted(passed)
    state["blocked_gates"] = sorted(blocked)
    state.setdefault("evidence", {})[gate] = str(evidence_path)
    state["status"] = "in_progress"
    save(state)


def block_gate(stages: dict, state: dict, gate: str, reason: str) -> None:
    stage = current(stages, state)
    if gate not in stage["gates"]:
        raise SystemExit(f"gate {gate!r} does not belong to stage {stage['id']}")
    blocked = set(state.get("blocked_gates", []))
    blocked.add(gate)
    state["blocked_gates"] = sorted(blocked)
    state.setdefault("block_reasons", {})[gate] = reason
    state["status"] = "blocked"
    save(state)


def advance(stages: dict, state: dict) -> None:
    stage = current(stages, state)
    missing = sorted(set(stage["gates"]) - set(state.get("passed_gates", [])))
    if missing:
        raise SystemExit("cannot advance; gates not passed: " + ", ".join(missing))
    next_id = stage["id"] + 1
    if next_id not in stages:
        state["status"] = "complete"
        save(state)
        return
    next_stage = stages[next_id]
    state.update(
        current_stage=next_id,
        current_goal=next_stage["goal"],
        status="in_progress",
        passed_gates=[],
        blocked_gates=[],
        evidence={},
        block_reasons={},
        notes=[],
    )
    save(state)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    passed = sub.add_parser("pass")
    passed.add_argument("gate")
    passed.add_argument("--evidence", required=True)
    blocked = sub.add_parser("block")
    blocked.add_argument("gate")
    blocked.add_argument("--reason", required=True)
    sub.add_parser("advance")
    args = parser.parse_args()
    stages, state = load()
    if args.command == "status":
        show(stages, state)
    elif args.command == "pass":
        pass_gate(stages, state, args.gate, args.evidence)
        show(stages, state)
    elif args.command == "block":
        block_gate(stages, state, args.gate, args.reason)
        show(stages, state)
    elif args.command == "advance":
        advance(stages, state)
        show(stages, state)


if __name__ == "__main__":
    main()
