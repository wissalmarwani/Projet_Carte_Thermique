#!/usr/bin/env python3
"""
Example 7: Live Heatmap Overlay Processing
==========================================
Runs the video processor with a real-time heatmap feed and live overlay windows.

Usage:
    python examples/07_live_heatmap_overlay.py --video path/to/video.mp4 --calibration calibrations/cam_01.json --floor-plan path/to/floor_plan.png
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hetmaps_cv import RealtimeHeatmap, VideoStopEventProcessor
from hetmaps_cv.paths import DEFAULT_FLOOR_PLAN_PATH, DEFAULT_LIVE_HEATMAP_OUTPUT_DIR, DEFAULT_MODEL_PATH


def _load_spatial_zones(calibration_path: Path):
    with calibration_path.open("r", encoding="utf-8") as file_handle:
        calibration_data = json.load(file_handle)

    spatial_zones = []
    for zone in calibration_data.get("linked_zones", []):
        video_points = zone.get("video_points", [])
        floor_points = zone.get("floor_points", [])
        if len(video_points) >= 3 and len(floor_points) >= 3:
            spatial_zones.append(
                {
                    "id": zone["id"],
                    "name": zone.get("name", zone["id"]),
                    "polygon": np.array(video_points, dtype=np.float32),
                    "floor_polygon": np.array(floor_points, dtype=np.float32),
                }
            )
    return spatial_zones


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live overlay processing with heatmap feed")
    parser.add_argument("--video", type=str, required=True, help="Input video path")
    parser.add_argument("--calibration", type=str, required=True, help="Calibration JSON path")
    parser.add_argument("--floor-plan", type=str, default=str(DEFAULT_FLOOR_PLAN_PATH), help="Floor plan image path")
    parser.add_argument("--output", type=str, default=str(DEFAULT_LIVE_HEATMAP_OUTPUT_DIR), help="Output directory")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="YOLO pose model path")
    parser.add_argument("--save-video", action="store_true", help="Save annotated overlay video")
    args = parser.parse_args()

    video_path = Path(args.video)
    calibration_path = Path(args.calibration)
    floor_plan_path = Path(args.floor_plan)
    output_dir = Path(args.output)

    if not video_path.exists():
        print(f"❌ Video not found: {video_path}")
        return 2
    if not calibration_path.exists():
        print(f"❌ Calibration not found: {calibration_path}")
        return 2
    if not floor_plan_path.exists():
        print(f"❌ Floor plan not found: {floor_plan_path}")
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)

    spatial_zones = _load_spatial_zones(calibration_path)
    if not spatial_zones:
        print("❌ No usable zones found in calibration file")
        return 2

    realtime_heatmap = RealtimeHeatmap(
        floor_plan_path=str(floor_plan_path),
        grid_cols=115,
        grid_rows=78,
        floor_width_m=57.5,
        floor_height_m=38.9,
        decay_rate=0.97,
        blur_sigma=3.0,
        alpha=0.55,
    )

    processor = VideoStopEventProcessor(
        pose_model_path=args.model,
        realtime_heatmap=realtime_heatmap,
        spatial_zones=spatial_zones,
        headless=False,
    )

    results = processor.process_video(
        video_path=str(video_path),
        output_dir=str(output_dir),
        save_annotated_video=args.save_video,
        show_live=True,
    )

    stats = results["tracking_stats"]
    print("\nFinal status:")
    print(f"- total_tracks: {stats['total_tracks']}")
    print(f"- stop_events: {len(results['stop_events'])}")
    print(f"- interactions: {stats['total_interactions']}")
    print(f"- outputs: {results['output_paths']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
