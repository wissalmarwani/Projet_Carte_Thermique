#!/usr/bin/env python3
"""
Example 6: Validate Run Output
==============================
Checks processed output JSON files and prints READY only when key counts are non-zero.

Usage:
    python examples/06_validate_run_output.py --run-dir test_run_output/test_video
"""

import argparse
import json
import sys
from pathlib import Path


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _count_detected_persons(detections_data: dict) -> int:
    total = 0
    for frame_data in detections_data.values():
        persons = frame_data.get("persons", {})
        total += len(persons)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate Hetmaps run output and print READY only for non-zero key metrics"
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Path to processed run directory (contains detections/tracking/stop/interaction JSON files)",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    required_files = {
        "detections": run_dir / "detections.json",
        "tracking": run_dir / "tracking_data.json",
        "stop_events": run_dir / "stop_events.json",
        "interaction_events": run_dir / "interaction_events.json",
    }

    missing = [name for name, path in required_files.items() if not path.exists()]
    if missing:
        print("NOT READY")
        print(f"Missing files: {', '.join(missing)}")
        return 2

    detections = _load_json(required_files["detections"])
    tracking = _load_json(required_files["tracking"])
    stop_events = _load_json(required_files["stop_events"])
    interaction_events = _load_json(required_files["interaction_events"])

    total_frames = len(detections)
    person_detections = _count_detected_persons(detections)

    tracking_stats = tracking.get("tracking_stats", {}) if isinstance(tracking, dict) else {}
    total_tracks = int(tracking_stats.get("total_tracks", 0))

    stop_count = len(stop_events) if isinstance(stop_events, list) else 0
    interaction_count = len(interaction_events) if isinstance(interaction_events, list) else 0

    print("Validation metrics:")
    print(f"- frames_in_detections: {total_frames}")
    print(f"- person_detections: {person_detections}")
    print(f"- total_tracks: {total_tracks}")
    print(f"- stop_events: {stop_count}")
    print(f"- interaction_events: {interaction_count}")

    checks = {
        "person_detections > 0": person_detections > 0,
        "total_tracks > 0": total_tracks > 0,
        "stop_events > 0": stop_count > 0,
        "interaction_events > 0": interaction_count > 0,
    }

    failed_checks = [name for name, ok in checks.items() if not ok]
    if failed_checks:
        print("NOT READY")
        print("Failed checks:")
        for check in failed_checks:
            print(f"- {check}")
        return 1

    print("READY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
