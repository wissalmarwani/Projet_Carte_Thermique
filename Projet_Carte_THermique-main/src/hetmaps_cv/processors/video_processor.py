"""
VideoStopEventProcessor v2 — Spatial Proximity Logic
=====================================================
Replaces the old ResNet-based interaction detection with a pure
YOLOv8-Pose approach:
  • Keypoints 9 (left wrist) and 10 (right wrist) are extracted from
    every tracked person.
  • A list of rectangular Product ROI zones is checked each frame.
  • If either wrist stays inside a zone for longer than
    `interaction_dwell_seconds` (default 1.5 s) → an InteractionEvent
    is recorded.
No external model weights are required beyond yolov8n-pose.pt.
"""

import os
import cv2
import json
import tempfile
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
from collections import deque
from scipy.spatial.distance import euclidean
from ultralytics import YOLO

from hetmaps_cv.paths import DEFAULT_MODEL_PATH


# ────────────────────────────────────────────────────────────
# Data classes
# ────────────────────────────────────────────────────────────

@dataclass
class InteractionEvent:
    """Represents a product-zone interaction event."""
    frame_number: int
    person_id: int
    interaction_type: str          # 'zone_interaction'
    hand_position: Tuple[int, int]
    hand_state: str                # 'in_zone'
    behavior_class: str            # zone label
    confidence: float
    duration_frames: int = 0


@dataclass
class StopEvent:
    """Represents a customer stop event at a specific location."""
    person_id: int
    start_frame: int
    end_frame: int
    duration_frames: int
    position: Tuple[int, int]
    average_position: Optional[Tuple[int, int]] = None
    movement_variance: float = 0.0
    tracking_confidence: float = 1.0
    bbox_stability: float = 1.0


@dataclass
class PersonTracker:
    """Tracks a single person through video frames."""
    id: int
    positions: deque = field(default_factory=lambda: deque(maxlen=100))
    current_position: Optional[Tuple[int, int]] = None
    current_bbox: Optional[Tuple[int, int, int, int]] = None
    last_seen_frame: int = -1
    total_frames_tracked: int = 0
    is_stopped: bool = False
    stop_start_frame: int = -1
    stop_duration: int = 0
    movement_history: deque = field(default_factory=lambda: deque(maxlen=30))
    confidence_history: deque = field(default_factory=lambda: deque(maxlen=10))

    # Tracking state
    track_state: str = "active"
    age: int = 0
    hits: int = 0
    hit_streak: int = 0
    time_since_update: int = 0

    # Wrist-zone interaction tracking (NEW — replaces ResNet)
    left_wrist: Optional[Tuple[int, int]] = None
    right_wrist: Optional[Tuple[int, int]] = None
    # zone_id → consecutive frame count of wrist inside zone
    zone_dwell_frames: Dict[str, int] = field(default_factory=dict)
    interaction_events: List[InteractionEvent] = field(default_factory=list)


# ────────────────────────────────────────────────────────────
# Main processor
# ────────────────────────────────────────────────────────────

class VideoStopEventProcessor:
    """
    Processes retail-store video to detect:
      1. Customer traffic  (bounding-box centroids → density heatmap)
      2. Stop / dwell events (movement threshold)
      3. Product interactions (wrist keypoint inside ROI for ≥ N seconds)
    """

    def __init__(
        self,
        pose_model_path: str,
        person_confidence_threshold: float = 0.5,
        movement_threshold: float = 20.0,
        min_stop_duration: int = 30,
        confidence_threshold: float = 0.6,
        interaction_dwell_seconds: float = 1.5,
        product_zones: Optional[List[Dict]] = None,
        spatial_zones: Optional[List[Dict]] = None,
        homography_mapper=None,
        realtime_heatmap=None,
        headless: bool = False,
    ):
        """
        Args:
            pose_model_path:  Path to a YOLOv8-pose .pt model (REQUIRED)
            person_confidence_threshold: Min confidence for person det.
            movement_threshold: Speed (px / s) below which person is "stopped"
            min_stop_duration:  Minimum frames to count as stop
            confidence_threshold: High-confidence tracking threshold
            interaction_dwell_seconds: Seconds a wrist must stay inside a
                product zone to trigger an interaction event (default 1.5)
            product_zones: List of dicts defining rectangular zones, e.g.
                [{"id": "shelf_A", "x1": 100, "y1": 200, "x2": 400, "y2": 500}]
                If None, we auto-generate three shelf zones at process time.
        """
        if not os.path.exists(pose_model_path):
            raise FileNotFoundError(f"Pose model not found: {pose_model_path}")

        print(f"[INFO] Loading pose model: {pose_model_path}")
        self.pose_model = YOLO(pose_model_path)

        # Detection params
        self.person_confidence_threshold = person_confidence_threshold
        self.movement_threshold = movement_threshold
        self.min_stop_duration = min_stop_duration
        self.confidence_threshold = confidence_threshold
        self.interaction_dwell_seconds = interaction_dwell_seconds
        self.headless = headless  # Skip visualization if True

        # Product zones (will be auto-generated if empty)
        self.product_zones: List[Dict] = product_zones or []
        self.spatial_zones: List[Dict] = spatial_zones or []
        self.realtime_heatmap = realtime_heatmap

        # Tracking structures
        self.person_trackers: Dict[int, PersonTracker] = {}
        self.stop_events: List[StopEvent] = []
        self.interaction_events: List[InteractionEvent] = []

        # Optional real-time homography mapping of foot points
        self.homography_mapper = homography_mapper
        self.frame_positions: List[Tuple[int, int, float, float]] = []

        # Stats
        self.tracking_stats = {
            'total_tracks': 0,
            'lost_tracks': 0,
            'active_tracks': 0,
            'total_interactions': 0,
            'total_touched': 0,
            'total_bought': 0,
            'total_put_back': 0,
        }

        # Video props (set during processing)
        self.video_fps: float = 30.0
        self.video_width: int = 0
        self.video_height: int = 0
        self.total_frames: int = 0

        # Zone projection structures
        self.spatial_zones_floor: Dict[str, np.ndarray] = {}
        self.spatial_zones_video: Dict[str, np.ndarray] = {}
        self.zone_homographies: Dict[str, np.ndarray] = {}

        # Initialize zone projections if zones were provided
        if self.spatial_zones:
            self._project_zones_to_floor_plan()
            if self.realtime_heatmap and self.spatial_zones_floor:
                self.realtime_heatmap.set_zones(self.spatial_zones_floor)

        print("[INFO] VideoStopEventProcessor initialized (Spatial Proximity mode)")

    # ───────── Zone helpers ──────────────────────────────────
    
    def _project_zones_to_floor_plan(self):
        """
        Projects zone polygons from camera space to floor plan space.
        Uses explicit floor polygons if provided to bypass global homography errors.
        """
        self.spatial_zones_floor = {}
        self.spatial_zones_video = {}
        self.zone_homographies = {}
        
        for zone in self.spatial_zones:
            zid = zone['id']
            # If the zone defined an explicit floor polygon, use it directly!
            if zone.get('floor_polygon') and zone.get('polygon'):
                fpts = np.array(zone['floor_polygon'], dtype=np.float32)
                vpts = np.array(zone['polygon'], dtype=np.float32)
                
                if len(fpts) >= 3 and len(vpts) >= 3:
                    self.spatial_zones_floor[zid] = fpts
                    self.spatial_zones_video[zid] = vpts
                    
                    # Compute a private, local perspective matrix exclusively for this zone!
                    if len(fpts) >= 4 and len(vpts) >= 4:
                        H_z, _ = cv2.findHomography(vpts, fpts)
                        if H_z is not None:
                            self.zone_homographies[zid] = H_z
                            print(f"[VideoProcessor] Zone '{zid}' locked. Local perspective matrix generated.")
                    continue
            
            # Fallback for older formats
            if 'polygon' in zone:
                vpts = np.array(zone['polygon'], dtype=np.float32)
                self.spatial_zones_video[zid] = vpts
                # If we have a global homography mapper, project the points
                if self.homography_mapper is not None:
                    projected_pts = []
                    for px, py in vpts:
                        try:
                            fx, fy = self.homography_mapper.project(px, py)
                            projected_pts.append([fx, fy])
                        except: continue
                    if len(projected_pts) >= 3:
                        self.spatial_zones_floor[zid] = np.array(projected_pts, dtype=np.float32)

    def _auto_generate_zones(self):
        """Create three default shelf zones spanning the frame."""
        w, h = self.video_width, self.video_height
        third = w // 3
        self.product_zones = [
            {"id": "shelf_left",   "x1": 0,         "y1": int(h * 0.3), "x2": third,     "y2": int(h * 0.9)},
            {"id": "shelf_center", "x1": third,      "y1": int(h * 0.3), "x2": 2 * third, "y2": int(h * 0.9)},
            {"id": "shelf_right",  "x1": 2 * third,  "y1": int(h * 0.3), "x2": w,         "y2": int(h * 0.9)},
        ]
        print(f"[INFO] Auto-generated {len(self.product_zones)} product zones")

    @staticmethod
    def _point_in_rect(px: int, py: int, zone: Dict) -> bool:
        return zone["x1"] <= px <= zone["x2"] and zone["y1"] <= py <= zone["y2"]

    # ───────── Detection & Tracking ──────────────────────────

    def detect_and_track_persons(
        self, frame: np.ndarray, frame_number: int
    ) -> List[Dict]:
        """Run YOLO-pose tracking and extract boxes + wrist keypoints."""
        results = self.pose_model.track(
            frame,
            persist=True,
            tracker="botsort.yaml",
            classes=[0],
            conf=self.person_confidence_threshold,
            verbose=False,
        )

        tracked_persons: List[Dict] = []

        if not (results and results[0].boxes is not None and results[0].boxes.id is not None):
            return tracked_persons

        boxes = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()

        # Keypoints shape: (N, 17, 3)  → x, y, conf per keypoint
        keypoints = None
        if results[0].keypoints is not None:
            keypoints = results[0].keypoints.data.cpu().numpy()

        # Gather points for this entire frame to update heatmap at once!
        frame_active_pts = []

        for idx, (box, track_id, conf) in enumerate(zip(boxes, track_ids, confidences)):
            x_c, y_c, w, h = box
            x1 = int(x_c - w / 2)
            y1 = int(y_c - h / 2)
            x2 = int(x_c + w / 2)
            y2 = int(y_c + h / 2)

            person = {
                'track_id': track_id,
                'bbox': (x1, y1, x2, y2),
                'center': (int(x_c), int(y_c)),
                'confidence': float(conf),
                'frame_number': frame_number,
                'left_wrist': None,
                'right_wrist': None,
            }

            # Extract wrist keypoints (indices 9 = left wrist, 10 = right wrist)
            if keypoints is not None and idx < len(keypoints):
                kp = keypoints[idx]  # shape (17, 3)
                lw_x, lw_y, lw_conf = kp[9]
                rw_x, rw_y, rw_conf = kp[10]
                if lw_conf > 0.3:
                    person['left_wrist'] = (int(lw_x), int(lw_y))
                if rw_conf > 0.3:
                    person['right_wrist'] = (int(rw_x), int(rw_y))

            # Start entirely bypassed projection system strictly centered 
            # around exact box centroid coordinates
            cx, cy = float(x_c), float(y_c)
            mapped_successfully = False
            fx, fy = 0.0, 0.0
            matched_zone = None
            
            # Phase 1: Try Local Perspective Matrix Override First!
            for zone_id, video_poly in self.spatial_zones_video.items():
                if cv2.pointPolygonTest(video_poly, (cx, cy), False) >= 0:
                    H_z = self.zone_homographies.get(zone_id)
                    if H_z is not None:
                        # Map using local zone plane
                        src = np.array([[[cx, cy]]], dtype=np.float32)
                        dst = cv2.perspectiveTransform(src, H_z)
                        fx, fy = float(dst[0][0][0]), float(dst[0][0][1])
                        mapped_successfully = True
                        matched_zone = zone_id
                        break
                        
            # Phase 2: Fallback to global perspective
            if not mapped_successfully and self.homography_mapper is not None:
                try:
                    fx, fy = self.homography_mapper.project(cx, cy)
                    mapped_successfully = True
                except: pass
                    
            if mapped_successfully:
                valid_projection = True
                if self.realtime_heatmap is not None:
                    img_h, img_w = self.realtime_heatmap.floor_plan.shape[:2]
                    if not (0 <= fx < img_w and 0 <= fy < img_h):
                        valid_projection = False
                        
                if valid_projection:
                    self.frame_positions.append((frame_number, track_id, fx, fy))
                    if self.realtime_heatmap:
                        # Only update heatmap if in a zone
                        in_zone = False
                        if matched_zone:
                            in_zone = True
                            self.realtime_heatmap.update_zone_heat(matched_zone, increment=1.0)
                        else:
                            for zid, zpoly in self.spatial_zones_floor.items():
                                if cv2.pointPolygonTest(zpoly, (float(fx), float(fy)), False) >= 0:
                                    self.realtime_heatmap.update_zone_heat(zid, increment=1.0)
                                    in_zone = True
                                    break
                        if in_zone:
                            frame_active_pts.append((fx, fy))

            tracked_persons.append(person)

        if self.realtime_heatmap:
            self.realtime_heatmap.update(frame_active_pts)

        return tracked_persons

    def update_person_tracking(
        self,
        tracked_persons: List[Dict],
        frame: np.ndarray,
        frame_number: int,
    ):
        """Update trackers, detect stops, and check wrist-zone interactions."""
        current_track_ids: set = set()

        for person_data in tracked_persons:
            track_id = person_data['track_id']
            center = person_data['center']
            bbox = person_data['bbox']
            confidence = person_data['confidence']
            current_track_ids.add(track_id)

            if track_id not in self.person_trackers:
                new_tracker = PersonTracker(
                    id=track_id,
                    current_position=center,
                    current_bbox=bbox,
                    last_seen_frame=frame_number,
                )
                new_tracker.positions.append(center)
                new_tracker.confidence_history.append(confidence)
                new_tracker.total_frames_tracked = 1
                new_tracker.hits = 1
                new_tracker.hit_streak = 1
                new_tracker.age = 1
                self.person_trackers[track_id] = new_tracker
                self.tracking_stats['total_tracks'] += 1
            else:
                tracker = self.person_trackers[track_id]
                self.update_tracker(tracker, center, bbox, confidence, frame_number)

            # Update wrist positions on tracker
            tracker = self.person_trackers[track_id]
            tracker.left_wrist = person_data.get('left_wrist')
            tracker.right_wrist = person_data.get('right_wrist')

            # ── Zone interaction check ──
            self._check_zone_interactions(tracker, frame_number)

        # Handle lost tracks
        lost = set(self.person_trackers.keys()) - current_track_ids
        for tid in lost:
            t = self.person_trackers[tid]
            t.time_since_update += 1
            if t.time_since_update > 30:
                if t.is_stopped:
                    self.finalize_stop_event(t, frame_number)
                t.track_state = "lost"
                self.tracking_stats['lost_tracks'] += 1

        # Remove very old lost tracks
        to_remove = [
            tid for tid, t in self.person_trackers.items()
            if t.track_state == "lost" and t.time_since_update > 60
        ]
        for tid in to_remove:
            del self.person_trackers[tid]

        self.tracking_stats['active_tracks'] = len(
            [t for t in self.person_trackers.values() if t.track_state == "active"]
        )

    # ───────── Zone interaction logic ─────────────────────────

    def _check_zone_interactions(self, tracker: PersonTracker, frame_number: int):
        """Check if either wrist is inside a product zone."""
        dwell_threshold_frames = int(self.interaction_dwell_seconds * self.video_fps)

        for zone in self.product_zones:
            zid = zone["id"]
            in_zone = False
            wrist_pos: Optional[Tuple[int, int]] = None

            for wrist in (tracker.left_wrist, tracker.right_wrist):
                if wrist and self._point_in_rect(wrist[0], wrist[1], zone):
                    in_zone = True
                    wrist_pos = wrist
                    break

            if in_zone:
                tracker.zone_dwell_frames[zid] = tracker.zone_dwell_frames.get(zid, 0) + 1

                if tracker.zone_dwell_frames[zid] == dwell_threshold_frames:
                    # ── Trigger interaction event ──
                    event = InteractionEvent(
                        frame_number=frame_number,
                        person_id=tracker.id,
                        interaction_type="zone_interaction",
                        hand_position=wrist_pos,    # type: ignore
                        hand_state="in_zone",
                        behavior_class=zid,
                        confidence=1.0,
                        duration_frames=dwell_threshold_frames,
                    )
                    tracker.interaction_events.append(event)
                    self.interaction_events.append(event)
                    self.tracking_stats['total_interactions'] += 1
                    self.tracking_stats['total_touched'] += 1
                    print(f"[INTERACTION] Person {tracker.id} interacted with {zid} "
                          f"at frame {frame_number}")
            else:
                tracker.zone_dwell_frames[zid] = 0

    # ───────── Tracker update ─────────────────────────────────

    def update_tracker(
        self,
        tracker: PersonTracker,
        new_position: Tuple[int, int],
        new_bbox: Tuple[int, int, int, int],
        confidence: float,
        frame_number: int,
    ):
        old_position = tracker.current_position
        tracker.current_position = new_position
        tracker.current_bbox = new_bbox
        tracker.last_seen_frame = frame_number
        tracker.total_frames_tracked += 1
        tracker.positions.append(new_position)
        tracker.confidence_history.append(confidence)
        tracker.hits += 1
        tracker.hit_streak += 1
        tracker.age += 1
        tracker.time_since_update = 0
        tracker.track_state = "active"

        if old_position is not None:
            movement_distance = euclidean(old_position, new_position)
            tracker.movement_history.append(movement_distance)

            recent_movements = list(tracker.movement_history)[-10:]
            recent_confs = list(tracker.confidence_history)[-10:]

            if recent_movements and recent_confs:
                weighted = [
                    (m * self.video_fps) * c
                    for m, c in zip(recent_movements, recent_confs)
                ]
                avg_speed = np.mean(weighted)
                avg_conf = np.mean(recent_confs)
                threshold = self.movement_threshold * (2.0 - avg_conf)

                was_stopped = tracker.is_stopped
                tracker.is_stopped = avg_speed < threshold

                if not was_stopped and tracker.is_stopped:
                    tracker.stop_start_frame = frame_number
                    tracker.stop_duration = 0
                elif was_stopped and tracker.is_stopped:
                    tracker.stop_duration += 1
                elif was_stopped and not tracker.is_stopped:
                    self.finalize_stop_event(tracker, frame_number)

    def finalize_stop_event(self, tracker: PersonTracker, frame_number: int):
        if tracker.stop_duration >= self.min_stop_duration:
            positions = list(tracker.positions)[-tracker.stop_duration:]
            confs = list(tracker.confidence_history)[-tracker.stop_duration:]
            if positions and confs:
                avg_x = int(np.mean([p[0] for p in positions]))
                avg_y = int(np.mean([p[1] for p in positions]))
                dists = [euclidean(p, (avg_x, avg_y)) for p in positions]
                var = float(np.var(dists)) if len(dists) > 1 else 0.0
                stab = max(0.0, min(1.0, 1.0 - (tracker.movement_history[-1] / 100.0)
                                    if tracker.movement_history else 1.0))
                self.stop_events.append(StopEvent(
                    person_id=tracker.id,
                    start_frame=tracker.stop_start_frame,
                    end_frame=frame_number,
                    duration_frames=tracker.stop_duration,
                    position=tracker.current_position,
                    average_position=(avg_x, avg_y),
                    movement_variance=var,
                    tracking_confidence=float(np.mean(confs)),
                    bbox_stability=stab,
                ))
        tracker.is_stopped = False
        tracker.stop_start_frame = -1
        tracker.stop_duration = 0

    # ───────── Visual overlay ─────────────────────────────────

    def _draw_overlay(
        self,
        frame: np.ndarray,
        tracked_persons: List[Dict],
        frame_number: int,
    ) -> np.ndarray:
        """Draw ROI zones, bounding boxes, and wrist keypoints on the frame."""
        display = frame.copy()
        overlay = frame.copy()

        # 1) Draw semi-transparent Product Zones (ROIs)
        for zone in self.product_zones:
            x1, y1, x2, y2 = zone['x1'], zone['y1'], zone['x2'], zone['y2']
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), -1)  # green fill
        cv2.addWeighted(overlay, 0.15, display, 0.85, 0, display)

        # Draw zone borders and labels
        for zone in self.product_zones:
            x1, y1, x2, y2 = zone['x1'], zone['y1'], zone['x2'], zone['y2']
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                display, zone['id'], (x1 + 5, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
            )

        # 2) Draw bounding boxes and wrist keypoints for each person
        for person in tracked_persons:
            bbox = person['bbox']
            tid = int(person['track_id'])
            conf = person['confidence']

            # Bounding box
            cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 200, 0), 2)
            label = f"ID:{tid} {conf:.0%}"
            cv2.putText(
                display, label, (bbox[0], bbox[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1,
            )

            # Left wrist (cyan)
            lw = person.get('left_wrist')
            if lw:
                cv2.circle(display, lw, 8, (255, 255, 0), -1)   # cyan (BGR)
                cv2.circle(display, lw, 10, (255, 255, 0), 2)

            # Right wrist (magenta)
            rw = person.get('right_wrist')
            if rw:
                cv2.circle(display, rw, 8, (255, 0, 255), -1)   # magenta
                cv2.circle(display, rw, 10, (255, 0, 255), 2)

            # Show interaction status if wrist is dwelling in any zone
            tracker = self.person_trackers.get(tid)
            if tracker:
                for zid, count in tracker.zone_dwell_frames.items():
                    if count > 0:
                        dwell_sec = count / self.video_fps
                        threshold = self.interaction_dwell_seconds
                        color = (0, 0, 255) if dwell_sec >= threshold else (0, 200, 255)
                        status = "INTERACTION!" if dwell_sec >= threshold else f"Dwell: {dwell_sec:.1f}s"
                        cv2.putText(
                            display, f"{zid}: {status}",
                            (bbox[0], bbox[3] + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                        )

        # 3) HUD bar at top
        pct = (frame_number / max(self.total_frames, 1)) * 100
        hud = (
            f"Frame {frame_number}/{self.total_frames} ({pct:.0f}%)  |  "
            f"Tracks: {self.tracking_stats['active_tracks']}  |  "
            f"Interactions: {self.tracking_stats['total_interactions']}"
        )
        cv2.rectangle(display, (0, 0), (display.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(
            display, hud, (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
        )

        return display

    # ───────── Main process loop ──────────────────────────────

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        save_annotated_video: bool = False,
        show_live: bool = True,
    ) -> Dict:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_output_dir = os.path.join(output_dir, video_name)
        os.makedirs(video_output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        self.video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Auto-generate zones if user didn't supply any
        if not self.product_zones:
            self._auto_generate_zones()

        print(f"🎥 Processing: {video_path}")
        print(f"📐 {self.video_width}x{self.video_height} @ {self.video_fps:.1f} FPS")
        print(f"📊 Total frames: {self.total_frames}")

        out = None
        output_video_path = None
        if save_annotated_video:
            output_video_path = os.path.join(video_output_dir, "tracked_video.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                output_video_path, fourcc, self.video_fps,
                (self.video_width, self.video_height),
            )

        frame_number = 0
        detections_by_frame: Dict = {}

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            tracked_persons = self.detect_and_track_persons(frame, frame_number)
            self.update_person_tracking(tracked_persons, frame, frame_number)

            fkey = str(frame_number)
            detections_by_frame[fkey] = {'persons': {}, 'objects': []}
            for tid, t in self.person_trackers.items():
                if t.track_state == "active" and t.last_seen_frame == frame_number:
                    detections_by_frame[fkey]['persons'][str(tid)] = {
                        'bbox': [int(v) for v in t.current_bbox] if t.current_bbox else None,
                        'center': list(t.current_position) if t.current_position else None,
                        'confidence': float(t.confidence_history[-1]) if t.confidence_history else 0.0,
                        'is_stopped': bool(t.is_stopped),
                    }

            # Build overlay once when needed for preview and/or output video
            display = None
            if show_live or out is not None:
                display = self._draw_overlay(frame, tracked_persons, frame_number)

            # ── Live visual overlay ──
            if show_live and display is not None:
                cv2.imshow('Retail Analytics - Live Processing', display)

            if show_live and self.realtime_heatmap is not None:
                heatmap_display = self.realtime_heatmap.render_cv2()
                cv2.imshow('Retail Analytics - Live Heatmap', heatmap_display)

            if show_live and (display is not None or self.realtime_heatmap is not None):
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[INFO] Live preview closed by user (pressed 'q')")
                    break

            if out is not None:
                out.write(display if display is not None else frame)

            frame_number += 1
            if frame_number % 100 == 0:
                pct = (frame_number / self.total_frames) * 100
                print(f"  Progress: {pct:.1f}% | Frame {frame_number}/{self.total_frames}")

        cap.release()
        if out:
            out.release()
        if show_live:
            cv2.destroyAllWindows()

        # Finalize lingering stop events
        for t in self.person_trackers.values():
            if t.is_stopped:
                self.finalize_stop_event(t, frame_number)

        print("✅ Video processing complete!")

        # ── Save outputs ──
        stop_path = os.path.join(video_output_dir, "stop_events.json")
        self.save_stop_events(stop_path)

        tracking_path = os.path.join(video_output_dir, "tracking_data.json")
        self.save_tracking_data(tracking_path)

        det_path = os.path.join(video_output_dir, "detections.json")
        with open(det_path, 'w') as f:
            json.dump(detections_by_frame, f, indent=2)
        print(f"💾 Saved detections to: {det_path}")

        interactions_path = os.path.join(video_output_dir, "interaction_events.json")
        self.save_interaction_events(interactions_path)

        heatmap_path = os.path.join(video_output_dir, "heatmap_data.json")
        self.save_heatmap_data(heatmap_path)

        print(f"\n📈 Summary:")
        print(f"   Stop events:   {len(self.stop_events)}")
        print(f"   Tracks:        {self.tracking_stats['total_tracks']}")
        print(f"   Interactions:  {self.tracking_stats['total_interactions']}")

        return {
            'stop_events': self.stop_events,
            'tracking_stats': self.tracking_stats,
            'video_info': {
                'fps': self.video_fps,
                'width': self.video_width,
                'height': self.video_height,
                'total_frames': self.total_frames,
                'duration_seconds': self.total_frames / self.video_fps,
            },
            'output_paths': {
                'stop_events_json': stop_path,
                'tracking_data_json': tracking_path,
                'detections_json': det_path,
                'interaction_events_json': interactions_path,
                'heatmap_data_json': heatmap_path,
                'annotated_video': output_video_path,
            },
        }

    # ───────── Streaming helper ───────────────────────────────

    def process_video_stream(
        self, video_buffer: bytes, output_dir: str, video_name: str = "video_stream"
    ) -> Dict:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            tmp.write(video_buffer)
            tmp_path = tmp.name
        try:
            results = self.process_video(tmp_path, output_dir, save_annotated_video=False)
            # Rename output folder to match video_name
            import shutil
            old_dir = os.path.join(output_dir, os.path.splitext(os.path.basename(tmp_path))[0])
            new_dir = os.path.join(output_dir, video_name)
            if os.path.exists(old_dir) and old_dir != new_dir:
                if os.path.exists(new_dir):
                    shutil.rmtree(new_dir)
                shutil.move(old_dir, new_dir)
                results['output_paths'] = {
                    'stop_events_json':        os.path.join(new_dir, 'stop_events.json'),
                    'tracking_data_json':       os.path.join(new_dir, 'tracking_data.json'),
                    'detections_json':          os.path.join(new_dir, 'detections.json'),
                    'interaction_events_json':  os.path.join(new_dir, 'interaction_events.json'),
                    'heatmap_data_json':        os.path.join(new_dir, 'heatmap_data.json'),
                    'annotated_video':          None,
                }
            return results
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # ───────── Save helpers ───────────────────────────────────

    def save_stop_events(self, path: str):
        data = []
        for e in self.stop_events:
            data.append({
                'person_id': int(e.person_id),
                'start_frame': int(e.start_frame),
                'end_frame': int(e.end_frame),
                'duration_frames': int(e.duration_frames),
                'duration_seconds': float(e.duration_frames / self.video_fps),
                'position': [int(e.position[0]), int(e.position[1])],
                'average_position': list(e.average_position) if e.average_position else None,
                'movement_variance': float(e.movement_variance),
                'tracking_confidence': float(e.tracking_confidence),
                'bbox_stability': float(e.bbox_stability),
            })
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"💾 Saved {len(data)} stop events")

    def save_tracking_data(self, path: str):
        td = {
            'video_info': {
                'fps': float(self.video_fps),
                'width': int(self.video_width),
                'height': int(self.video_height),
                'total_frames': int(self.total_frames),
            },
            'tracking_stats': {
                'total_tracks': int(self.tracking_stats['total_tracks']),
                'lost_tracks': int(self.tracking_stats['lost_tracks']),
                'active_tracks': int(self.tracking_stats['active_tracks']),
                'total_interactions': int(self.tracking_stats['total_interactions']),
                'total_touched': int(self.tracking_stats['total_touched']),
                'total_bought': int(self.tracking_stats.get('total_bought', 0)),
                'total_put_back': int(self.tracking_stats.get('total_put_back', 0)),
            },
            'parameters': {
                'person_confidence_threshold': float(self.person_confidence_threshold),
                'movement_threshold': float(self.movement_threshold),
                'min_stop_duration': int(self.min_stop_duration),
                'confidence_threshold': float(self.confidence_threshold),
                'interaction_dwell_seconds': float(self.interaction_dwell_seconds),
            },
            'product_zones': self.product_zones,
            'trackers': {},
        }
        for tid, t in self.person_trackers.items():
            avg_c = float(np.mean(list(t.confidence_history))) if t.confidence_history else 0.0
            td['trackers'][int(tid)] = {
                'total_frames_tracked': int(t.total_frames_tracked),
                'total_tracking_time_seconds': float(t.total_frames_tracked / self.video_fps) if self.video_fps > 0 else 0.0,
                'average_confidence': avg_c,
                'track_state': str(t.track_state),
                'hits': int(t.hits),
            }
        with open(path, 'w') as f:
            json.dump(td, f, indent=2)
        print(f"💾 Saved tracking data")

    def save_interaction_events(self, path: str):
        data = []
        for e in self.interaction_events:
            data.append({
                'frame_number': int(e.frame_number),
                'person_id': int(e.person_id),
                'interaction_type': str(e.interaction_type),
                'hand_position': [int(e.hand_position[0]), int(e.hand_position[1])],
                'hand_state': str(e.hand_state),
                'behavior_class': str(e.behavior_class),
                'confidence': float(e.confidence),
                'duration_frames': int(e.duration_frames),
                'duration_seconds': float(e.duration_frames / self.video_fps),
            })
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"💾 Saved {len(data)} interaction events")

    def save_heatmap_data(self, path: str):
        touched = []
        for e in self.interaction_events:
            touched.append({
                'x': int(e.hand_position[0]),
                'y': int(e.hand_position[1]),
                'frame_number': int(e.frame_number),
                'person_id': int(e.person_id),
                'confidence': float(e.confidence),
                'behavior_class': str(e.behavior_class),
            })
        hd = {
            'video_info': {
                'width': int(self.video_width),
                'height': int(self.video_height),
                'fps': float(self.video_fps),
                'total_frames': int(self.total_frames),
            },
            'touched_positions': touched,
            'bought_positions': [],
            'statistics': {
                'total_touched': len(touched),
                'total_bought': 0,
            },
        }
        with open(path, 'w') as f:
            json.dump(hd, f, indent=2)
        print(f"💾 Saved heatmap data: {len(touched)} interaction positions")

    def get_frame_positions(self) -> List[Tuple[int, int, float, float]]:
        """Return list of homography-projected frame positions."""
        return list(self.frame_positions)


# ────────────────────────────────────────────────────────────
# Standalone loader
# ────────────────────────────────────────────────────────────
def load_stop_events(json_path: str):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return [
        StopEvent(
            person_id=d['person_id'],
            start_frame=d['start_frame'],
            end_frame=d['end_frame'],
            duration_frames=d['duration_frames'],
            position=tuple(d['position']),
            average_position=tuple(d['average_position']) if d.get('average_position') else None,
            movement_variance=d['movement_variance'],
            tracking_confidence=d['tracking_confidence'],
            bbox_stability=d['bbox_stability'],
        )
        for d in data
    ]


# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Retail Video Processor (Pose-based)")
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--pose_model", type=str, default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    proc = VideoStopEventProcessor(pose_model_path=args.pose_model)
    proc.process_video(args.video_path, args.output_dir)