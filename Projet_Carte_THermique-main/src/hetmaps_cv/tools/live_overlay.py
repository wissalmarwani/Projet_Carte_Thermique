#!/usr/bin/env python3
"""
Live overlay runner for the Hetmaps CV Core pipeline.

This opens a live processing view similar to the old interface:
- camera frame with zones, boxes, wrists, and HUD
- real-time floor heatmap window
- optional annotated video recording
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from hetmaps_cv.calibration.homography_mapper import HomographyMapper
from hetmaps_cv.heatmaps.realtime_heatmap import RealtimeHeatmap
from hetmaps_cv.paths import DEFAULT_FLOOR_PLAN_PATH, DEFAULT_LIVE_OUTPUT_DIR, DEFAULT_MODEL_PATH, resolve_project_path
from hetmaps_cv.processors.video_processor import VideoStopEventProcessor


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class LiveOverlayRunner:
    def __init__(
        self,
        video_path: str,
        calibration_path: str,
        model_path: str = str(DEFAULT_MODEL_PATH),
        floor_plan_path: Optional[str] = None,
        output_dir: str = str(DEFAULT_LIVE_OUTPUT_DIR),
        save_video: bool = True,
    ) -> None:
        self.video_path = Path(video_path)
        self.calibration_path = Path(calibration_path)
        self.model_path = Path(model_path)
        self.floor_plan_path = Path(floor_plan_path) if floor_plan_path else None
        self.output_dir = Path(output_dir)
        self.save_video = save_video

        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")
        if not self.calibration_path.exists():
            raise FileNotFoundError(f"Calibration not found: {self.calibration_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Pose model not found: {self.model_path}")

        self.calibration = _load_json(self.calibration_path)
        self.spatial_zones = self._build_spatial_zones(self.calibration)
        self.homography_mapper = self._build_homography_mapper(self.calibration)
        self.floor_plan_path = self._resolve_floor_plan_path()
        self.realtime_heatmap = RealtimeHeatmap(floor_plan_path=str(self.floor_plan_path))

        self.processor = VideoStopEventProcessor(
            pose_model_path=str(self.model_path),
            spatial_zones=self.spatial_zones,
            homography_mapper=self.homography_mapper,
            realtime_heatmap=self.realtime_heatmap,
            headless=True,
        )

    def _resolve_floor_plan_path(self) -> Path:
        if self.floor_plan_path and self.floor_plan_path.exists():
            return self.floor_plan_path
        stored = self.calibration.get("floor_plan_path")
        if stored:
            candidate = resolve_project_path(stored)
            if candidate.exists():
                return candidate
        candidate = DEFAULT_FLOOR_PLAN_PATH
        if candidate.exists():
            return candidate
        raise FileNotFoundError("Floor plan image not found")

    @staticmethod
    def _build_spatial_zones(calibration: Dict) -> List[Dict]:
        zones = []
        for zone in calibration.get("linked_zones", []):
            zones.append(
                {
                    "id": zone["id"],
                    "name": zone.get("name", zone["id"]),
                    "polygon": zone.get("video_points", []),
                    "floor_polygon": zone.get("floor_points", []),
                }
            )
        return zones

    @staticmethod
    def _build_homography_mapper(calibration: Dict) -> Optional[HomographyMapper]:
        if calibration.get("image_points") and calibration.get("floor_points"):
            try:
                return HomographyMapper.from_dict(calibration)
            except Exception:
                return None
        return None

    def run(self) -> Path:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {self.video_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        video_name = self.video_path.stem
        run_dir = self.output_dir / video_name
        run_dir.mkdir(parents=True, exist_ok=True)

        self.processor.video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.processor.video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.processor.video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.processor.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not self.processor.product_zones:
            self.processor.product_zones = []

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = None
        output_video_path = run_dir / "tracked_video.mp4"
        if self.save_video:
            writer = cv2.VideoWriter(
                str(output_video_path),
                fourcc,
                self.processor.video_fps,
                (self.processor.video_width, self.processor.video_height),
            )

        detections_by_frame: Dict[str, Dict] = {}
        frame_number = 0
        live_window = "Live Overlay"
        heatmap_window = "Real-time Heatmap"

        cv2.namedWindow(live_window, cv2.WINDOW_NORMAL)
        cv2.namedWindow(heatmap_window, cv2.WINDOW_NORMAL)

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                tracked_persons = self.processor.detect_and_track_persons(frame, frame_number)
                self.processor.update_person_tracking(tracked_persons, frame, frame_number)

                display = self.processor._draw_overlay(frame, tracked_persons, frame_number)
                heatmap_view = self.processor.realtime_heatmap.render_cv2()

                if writer is not None:
                    writer.write(display)

                fkey = str(frame_number)
                detections_by_frame[fkey] = {"persons": {}, "objects": []}
                for tid, tracker in self.processor.person_trackers.items():
                    if tracker.track_state == "active" and tracker.last_seen_frame == frame_number:
                        detections_by_frame[fkey]["persons"][str(tid)] = {
                            "bbox": [int(v) for v in tracker.current_bbox] if tracker.current_bbox else None,
                            "center": list(tracker.current_position) if tracker.current_position else None,
                            "confidence": float(tracker.confidence_history[-1]) if tracker.confidence_history else 0.0,
                            "is_stopped": bool(tracker.is_stopped),
                        }

                cv2.imshow(live_window, display)
                cv2.imshow(heatmap_window, heatmap_view)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                frame_number += 1

        finally:
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

        for tracker in self.processor.person_trackers.values():
            if tracker.is_stopped:
                self.processor.finalize_stop_event(tracker, frame_number)

        stop_path = run_dir / "stop_events.json"
        tracking_path = run_dir / "tracking_data.json"
        det_path = run_dir / "detections.json"
        interactions_path = run_dir / "interaction_events.json"
        heatmap_path = run_dir / "heatmap_data.json"

        self.processor.save_stop_events(str(stop_path))
        self.processor.save_tracking_data(str(tracking_path))
        with det_path.open("w", encoding="utf-8") as f:
            json.dump(detections_by_frame, f, indent=2)
        self.processor.save_interaction_events(str(interactions_path))
        self.processor.save_heatmap_data(str(heatmap_path))

        return run_dir


def run_live_overlay(
    video_path: str,
    calibration_path: str,
    model_path: str = str(DEFAULT_MODEL_PATH),
    floor_plan_path: Optional[str] = None,
    output_dir: str = str(DEFAULT_LIVE_OUTPUT_DIR),
    save_video: bool = True,
) -> Path:
    runner = LiveOverlayRunner(
        video_path=video_path,
        calibration_path=calibration_path,
        model_path=model_path,
        floor_plan_path=floor_plan_path,
        output_dir=output_dir,
        save_video=save_video,
    )
    return runner.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the live Hetmaps overlay")
    parser.add_argument("--video", required=True, help="Path to the input video")
    parser.add_argument("--calibration", required=True, help="Path to the linked-zone calibration JSON")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to the YOLO pose model")
    parser.add_argument("--floor-plan", default=None, help="Optional floor plan image path")
    parser.add_argument("--output-dir", default=str(DEFAULT_LIVE_OUTPUT_DIR), help="Output directory")
    parser.add_argument("--no-save-video", action="store_true", help="Do not write tracked_video.mp4")
    args = parser.parse_args()

    run_live_overlay(
        video_path=args.video,
        calibration_path=args.calibration,
        model_path=args.model,
        floor_plan_path=args.floor_plan,
        output_dir=args.output_dir,
        save_video=not args.no_save_video,
    )
