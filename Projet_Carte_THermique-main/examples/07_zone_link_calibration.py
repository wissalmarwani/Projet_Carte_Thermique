#!/usr/bin/env python3
"""Example entry point for the interactive zone linking tool."""

from hetmaps_cv.tools.zone_link_calibration import run_zone_link_calibration
from hetmaps_cv.paths import DEFAULT_CALIBRATION_PATH, DEFAULT_FLOOR_PLAN_PATH, DEFAULT_LIVE_OUTPUT_DIR, DEFAULT_MODEL_PATH


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Interactive zone linking calibration")
    parser.add_argument("--video", required=True, help="Path to the input video")
    parser.add_argument("--floor-plan", default=str(DEFAULT_FLOOR_PLAN_PATH), help="Path to the floor plan image")
    parser.add_argument("--output", default=str(DEFAULT_CALIBRATION_PATH), help="Output JSON path")
    parser.add_argument("--camera-id", default=None, help="Camera identifier")
    parser.add_argument("--camera-position", default="Unknown", help="Camera position label")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Pose model path used when pressing Start")
    parser.add_argument("--overlay-output-dir", default=str(DEFAULT_LIVE_OUTPUT_DIR), help="Output directory used when pressing Start")
    args = parser.parse_args()

    run_zone_link_calibration(
        video_path=args.video,
        floor_plan_path=args.floor_plan,
        output_path=args.output,
        camera_id=args.camera_id,
        camera_position=args.camera_position,
        model_path=args.model,
        overlay_output_dir=args.overlay_output_dir,
    )
