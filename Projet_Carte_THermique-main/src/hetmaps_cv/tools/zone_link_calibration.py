#!/usr/bin/env python3
"""
Qt-based interactive camera/floor zone linking tool.

This replaces the older OpenCV mouse window with a proper Qt editor:
- draw polygons directly on the camera frame and floor plan
- close polygons with keyboard shortcuts or buttons
- save linked zone pairs into a single calibration JSON
- generate preview images for both canvases

Controls:
- Left click: add polygon point on the active canvas
- Right click: remove the last point on the active canvas
- c: close the current camera polygon
- f: close the current floor polygon
- n: save the current linked zone pair and start a new one
- r: reset the current pair
- s: save calibration JSON and preview images
- q: quit and save
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from hetmaps_cv.paths import DEFAULT_CALIBRATION_PATH, DEFAULT_FLOOR_PLAN_PATH, DEFAULT_LIVE_OUTPUT_DIR, DEFAULT_MODEL_PATH

try:
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSplitter,
        QStatusBar,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - exercised only when Qt is missing
    raise ImportError(
        "PySide6 is required for the Qt calibration editor. Install it with: "
        "python -m pip install PySide6"
    ) from exc


Point = Tuple[int, int]


@dataclass
class LinkedZone:
    zone_id: str
    name: str
    video_points: List[Point]
    floor_points: List[Point]

    def to_dict(self) -> Dict:
        return {
            "id": self.zone_id,
            "name": self.name,
            "video_points": [[int(x), int(y)] for x, y in self.video_points],
            "floor_points": [[int(x), int(y)] for x, y in self.floor_points],
        }


class CalibrationCanvas(QWidget):
    """A drawable image canvas that stores polygon points in image coordinates."""

    def __init__(
        self,
        image_bgr: np.ndarray,
        title: str,
        accent: QColor,
        parent: Optional[QWidget] = None,
        auto_close_points: int = 4,
    ):
        super().__init__(parent)
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Canvas image cannot be empty")

        self._base_bgr = image_bgr.copy()
        self._title = title
        self._accent = accent
        self._points: List[Point] = []
        self._closed = False
        self._active = False
        self._font_scale = 0.5
        self._auto_close_points = max(3, int(auto_close_points))
        self._auto_close_callback: Optional[Callable[[], None]] = None

        height, width = self._base_bgr.shape[:2]
        self.setMinimumSize(width, height)
        self.setFocusPolicy(Qt.StrongFocus)

    @property
    def points(self) -> List[Point]:
        return list(self._points)

    @property
    def closed(self) -> bool:
        return self._closed

    def set_active(self, active: bool) -> None:
        self._active = active
        self.update()

    def add_point(self, x: int, y: int) -> None:
        if self._closed:
            return
        if len(self._points) >= self._auto_close_points:
            return
        self._points.append((int(x), int(y)))
        if len(self._points) >= self._auto_close_points:
            self._closed = True
            if self._auto_close_callback is not None:
                self._auto_close_callback()
        self.update()

    def set_auto_close_callback(self, callback: Optional[Callable[[], None]]) -> None:
        self._auto_close_callback = callback

    def undo(self) -> None:
        if not self._closed and self._points:
            self._points.pop()
            self.update()

    def close_polygon(self) -> bool:
        if len(self._points) >= 3:
            self._closed = True
            self.update()
            return True
        return False

    def reset(self) -> None:
        self._points.clear()
        self._closed = False
        self.update()

    def set_title(self, title: str) -> None:
        self._title = title
        self.update()

    def _bgr_color(self) -> Tuple[int, int, int]:
        return (self._accent.blue(), self._accent.green(), self._accent.red())

    def render_preview_bgr(self) -> np.ndarray:
        """Render the current canvas state into a BGR numpy image."""
        preview = self._base_bgr.copy()
        if not self._points:
            return preview

        color = self._bgr_color()
        overlay = preview.copy()
        pts = np.array(self._points, dtype=np.int32).reshape((-1, 1, 2))

        if self._closed and len(self._points) >= 3:
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.18, preview, 0.82, 0, preview)
            cv2.polylines(preview, [pts], True, color, 2)
        else:
            if len(self._points) > 1:
                cv2.polylines(preview, [pts], False, color, 2)
            for start, end in zip(self._points[:-1], self._points[1:]):
                cv2.line(preview, start, end, color, 2)

        for index, point in enumerate(self._points):
            cv2.circle(preview, point, 5, color, -1)
            cv2.circle(preview, point, 7, color, 2)
            cv2.putText(
                preview,
                str(index + 1),
                (point[0] + 6, point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return preview

    def _to_pixmap(self) -> QPixmap:
        preview = cv2.cvtColor(self.render_preview_bgr(), cv2.COLOR_BGR2RGB)
        height, width = preview.shape[:2]
        image = QImage(preview.data, width, height, width * 3, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(image.copy())

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt callback naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.drawPixmap(0, 0, self._to_pixmap())

        frame_color = QColor(self._accent)
        if self._active:
            frame_color = frame_color.lighter(135)
        else:
            frame_color = QColor(140, 140, 140)
        pen = QPen(frame_color, 3 if self._active else 1)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRect(0, 0, self.width() - 1, self.height() - 1))

        painter.setPen(QPen(QColor(255, 255, 255), 1))
        painter.setBrush(QColor(0, 0, 0, 165))
        painter.drawRect(QRect(0, 0, self.width(), 34))
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(10, 22, self._title)
        painter.drawText(
            10,
            self.height() - 10,
            f"Points: {len(self._points)} | {'Closed' if self._closed else 'Open'} | {'Active' if self._active else 'Inactive'}",
        )

        if self._points:
            anchor = QPoint(*self._points[0])
            painter.setPen(QPen(QColor(255, 255, 0), 1))
            painter.drawText(anchor.x() + 8, max(20, anchor.y() - 8), self._title)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt callback naming
        if not self._active:
            event.ignore()
            return

        position = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton:
            self.add_point(position.x(), position.y())
        elif event.button() == Qt.MouseButton.RightButton:
            self.undo()
        event.accept()


class ZoneLinkCalibrationWindow(QMainWindow):
    def __init__(
        self,
        video_path: str,
        floor_plan_path: str = str(DEFAULT_FLOOR_PLAN_PATH),
        output_path: str = str(DEFAULT_CALIBRATION_PATH),
        camera_id: Optional[str] = None,
        camera_position: str = "Unknown",
        model_path: str = str(DEFAULT_MODEL_PATH),
        overlay_output_dir: str = str(DEFAULT_LIVE_OUTPUT_DIR),
    ) -> None:
        super().__init__()

        self.video_path = Path(video_path)
        self.floor_plan_path = Path(floor_plan_path)
        self.output_path = Path(output_path)
        self.camera_id = camera_id or self.video_path.stem
        self.camera_position = camera_position
        self.model_path = Path(model_path)
        self.overlay_output_dir = Path(overlay_output_dir)

        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")
        if not self.floor_plan_path.exists():
            raise FileNotFoundError(f"Floor plan not found: {self.floor_plan_path}")

        self.camera_frame = self._extract_first_frame(str(self.video_path))
        self.floor_plan = cv2.imread(str(self.floor_plan_path))
        if self.floor_plan is None:
            raise ValueError(f"Could not read floor plan image: {self.floor_plan_path}")

        self.linked_zones: List[LinkedZone] = []
        self.current_zone_index = 1
        self.stage = "camera"
        self.start_overlay_requested = False

        self.setWindowTitle("Hetmaps Zone Link Calibration")
        self.resize(1400, 900)

        self.camera_canvas = CalibrationCanvas(
            self.camera_frame,
            "Camera Frame - Draw ROI Polygon",
            QColor(0, 220, 220),
        )
        self.floor_canvas = CalibrationCanvas(
            self.floor_plan,
            "Floor Plan - Draw Matching ROI Polygon",
            QColor(255, 170, 0),
        )
        self.camera_canvas.set_auto_close_callback(self._on_camera_polygon_closed)
        self.floor_canvas.set_auto_close_callback(self._on_floor_polygon_closed)

        self.camera_scroll = QScrollArea()
        self.camera_scroll.setWidget(self.camera_canvas)
        self.camera_scroll.setWidgetResizable(False)

        self.floor_scroll = QScrollArea()
        self.floor_scroll.setWidget(self.floor_canvas)
        self.floor_scroll.setWidgetResizable(False)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.camera_scroll)
        splitter.addWidget(self.floor_scroll)
        splitter.setChildrenCollapsible(False)

        self.status_text = QLabel()
        self.status_text.setWordWrap(True)

        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)

        buttons = [
            ("Add Linked Pair", self.save_current_pair),
            ("Reset Current Pair", self.reset_current_pair),
            ("Start", self.start_processing),
        ]
        for label, callback in buttons:
            button = QPushButton(label)
            button.clicked.connect(callback)
            controls_layout.addWidget(button)

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.addWidget(controls)
        layout.addWidget(self.status_text)
        layout.addWidget(splitter, stretch=1)
        self.setCentralWidget(root)

        self.setStatusBar(QStatusBar())
        self.activate_camera_stage()
        self._update_status()

    @staticmethod
    def _extract_first_frame(video_path: str) -> np.ndarray:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise ValueError(f"Could not read first frame: {video_path}")
        return frame

    @property
    def current_zone_name(self) -> str:
        return f"Zone {self.current_zone_index}"

    def _set_stage(self, stage: str) -> None:
        self.stage = stage
        self.camera_canvas.set_active(stage == "camera")
        self.floor_canvas.set_active(stage == "floor")
        self._update_status()

    def activate_camera_stage(self) -> None:
        self._set_stage("camera")

    def activate_floor_stage(self) -> None:
        self._set_stage("floor")

    def _update_status(self) -> None:
        lines = [
            f"Stage: {self.stage} | Current zone: {self.current_zone_name} | Linked zones: {len(self.linked_zones)}",
            "Draw with left-click on the active canvas. Right-click removes the last point.",
            "Camera polygon auto-closes at 4 points, then floor drawing is enabled.",
            "After floor polygon closes at 4 points, click Add Linked Pair.",
            "Click Start to save calibration and launch live overlay.",
        ]
        self.status_text.setText("\n".join(lines))
        self.statusBar().showMessage(f"Stage: {self.stage} | {self.current_zone_name}")

    def _on_camera_polygon_closed(self) -> None:
        self.activate_floor_stage()
        self.statusBar().showMessage("Camera polygon closed. Draw floor polygon now.")

    def _on_floor_polygon_closed(self) -> None:
        self.statusBar().showMessage("Floor polygon closed. Click Add Linked Pair.")

    def close_camera_polygon(self) -> None:
        if self.camera_canvas.close_polygon():
            self.activate_floor_stage()
        else:
            self.statusBar().showMessage("Camera polygon needs at least 3 points before closing")

    def close_floor_polygon(self) -> None:
        if self.floor_canvas.close_polygon():
            self.activate_camera_stage()
        else:
            self.statusBar().showMessage("Floor polygon needs at least 3 points before closing")

    def reset_current_pair(self) -> None:
        self.camera_canvas.reset()
        self.floor_canvas.reset()
        self.activate_camera_stage()
        self.statusBar().showMessage("Current pair reset")

    def _can_store_current_pair(self) -> bool:
        return (
            self.camera_canvas.closed
            and self.floor_canvas.closed
            and len(self.camera_canvas.points) >= 3
            and len(self.floor_canvas.points) >= 3
        )

    def save_current_pair(self) -> None:
        if not self._can_store_current_pair():
            self.statusBar().showMessage("Close both polygons before saving the pair")
            return

        self.linked_zones.append(
            LinkedZone(
                zone_id=f"zone_{self.current_zone_index}",
                name=self.current_zone_name,
                video_points=self.camera_canvas.points,
                floor_points=self.floor_canvas.points,
            )
        )
        self.current_zone_index += 1
        self.camera_canvas.reset()
        self.floor_canvas.reset()
        self.activate_camera_stage()
        self._update_status()
        self.statusBar().showMessage("Linked zone pair saved")

    def start_processing(self) -> None:
        if self._can_store_current_pair():
            self.save_current_pair()

        if not self.linked_zones:
            self.statusBar().showMessage("Add at least one linked pair before starting")
            return

        self.save_calibration()
        self.start_overlay_requested = True
        self.close()

    def _build_payload(self) -> Dict:
        return {
            "camera_id": self.camera_id,
            "camera_position": self.camera_position,
            "frame_width": int(self.camera_frame.shape[1]),
            "frame_height": int(self.camera_frame.shape[0]),
            "video_path": str(self.video_path),
            "floor_plan_path": str(self.floor_plan_path),
            "linked_zones": [zone.to_dict() for zone in self.linked_zones],
        }

    def _save_preview_images(self) -> None:
        preview_dir = self.output_path.parent
        preview_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_dir / "camera_zones_preview.png"), self.camera_canvas.render_preview_bgr())
        cv2.imwrite(str(preview_dir / "floor_plan_with_roi.png"), self.floor_canvas.render_preview_bgr())

    def save_calibration(self) -> Path:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(self._build_payload(), file_handle, indent=2)
        self._save_preview_images()
        self.statusBar().showMessage(f"Saved calibration to {self.output_path}")
        return self.output_path

    def save_and_quit(self) -> None:
        self.save_calibration()
        self.close()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt callback naming
        key = event.key()
        if key == Qt.Key.Key_Q:
            self.save_and_quit()
            return
        if key == Qt.Key.Key_R:
            self.reset_current_pair()
            return
        if key == Qt.Key.Key_N:
            self.save_current_pair()
            return
        if key == Qt.Key.Key_Return or key == Qt.Key.Key_Enter:
            self.start_processing()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt callback naming
        try:
            self.save_calibration()
        except Exception as exc:  # pragma: no cover - safety net for GUI shutdown
            QMessageBox.warning(self, "Save failed", str(exc))
        event.accept()

    def run(self) -> Path:
        self.show()
        app = QApplication.instance()
        if app is None:
            raise RuntimeError("QApplication is not available")
        app.exec()
        if not self.output_path.exists():
            self.save_calibration()
        if self.start_overlay_requested:
            from hetmaps_cv.tools.live_overlay import run_live_overlay

            run_live_overlay(
                video_path=str(self.video_path),
                calibration_path=str(self.output_path),
                model_path=str(self.model_path),
                floor_plan_path=str(self.floor_plan_path),
                output_dir=str(self.overlay_output_dir),
                save_video=True,
            )
        return self.output_path


# Backward-compatible alias for existing imports.
ZoneLinkCalibrationGUI = ZoneLinkCalibrationWindow


def run_zone_link_calibration(
    video_path: str,
    floor_plan_path: str = str(DEFAULT_FLOOR_PLAN_PATH),
    output_path: str = str(DEFAULT_CALIBRATION_PATH),
    camera_id: Optional[str] = None,
    camera_position: str = "Unknown",
    model_path: str = str(DEFAULT_MODEL_PATH),
    overlay_output_dir: str = str(DEFAULT_LIVE_OUTPUT_DIR),
) -> Path:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    window = ZoneLinkCalibrationWindow(
        video_path=video_path,
        floor_plan_path=floor_plan_path,
        output_path=output_path,
        camera_id=camera_id,
        camera_position=camera_position,
        model_path=model_path,
        overlay_output_dir=overlay_output_dir,
    )
    return window.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Interactive zone linking calibration tool (Qt)")
    parser.add_argument("--video", required=True, help="Path to the camera video")
    parser.add_argument("--floor-plan", default=str(DEFAULT_FLOOR_PLAN_PATH), help="Path to the floor plan image")
    parser.add_argument("--output", default=str(DEFAULT_CALIBRATION_PATH), help="Calibration JSON output path")
    parser.add_argument("--camera-id", default=None, help="Camera identifier")
    parser.add_argument("--camera-position", default="Unknown", help="Camera position name")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Pose model path for Start action")
    parser.add_argument("--overlay-output-dir", default=str(DEFAULT_LIVE_OUTPUT_DIR), help="Output directory used when Start launches live overlay")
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
