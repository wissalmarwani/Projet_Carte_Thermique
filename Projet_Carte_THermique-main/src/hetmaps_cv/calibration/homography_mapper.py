import cv2
import numpy as np


class HomographyMapper:
    def __init__(self, image_points: list, floor_points: list):
        if len(image_points) < 4 or len(floor_points) < 4:
            raise ValueError("Need at least 4 point correspondences")
        if len(image_points) != len(floor_points):
            raise ValueError("image_points and floor_points must be same length")

        self.image_points = np.array(image_points, dtype=np.float32)
        self.floor_points = np.array(floor_points, dtype=np.float32)

        H, mask = cv2.findHomography(self.image_points, self.floor_points, cv2.RANSAC)
        if H is None:
            raise ValueError("Homography computation failed")

        self.H = H
        self.mask = mask

    def project(self, px: float, py: float) -> tuple[float, float]:
        point = np.array([[[px, py]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point, self.H)
        x_m, y_m = float(transformed[0, 0, 0]), float(transformed[0, 0, 1])
        return x_m, y_m

    def project_foot_point(self, x1, y1, x2, y2) -> tuple[float, float]:
        cx = (x1 + x2) / 2.0
        foot_y = y2
        return self.project(cx, foot_y)

    def to_dict(self) -> dict:
        return {
            'image_points': self.image_points.tolist(),
            'floor_points': self.floor_points.tolist(),
            'H': self.H.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict):
        image_points = d.get('image_points')
        floor_points = d.get('floor_points')
        H = np.array(d.get('H', []), dtype=np.float64)

        # Check if this is FloorPlanEditor data (has camera_position/zones) instead of CalibrationTool data
        if image_points is None or floor_points is None:
            raise ValueError(
                "Calibration file is missing image_points or floor_points. "
                "Use the 'Calibrate Camera' button to create a proper point-pair calibration "
                "(4+ matching points between camera frame and floor plan). "
                "The 'Floor Plan Editor' is for zone layout only, not for coordinate mapping."
            )

        obj = cls(image_points=image_points, floor_points=floor_points)
        obj.H = H
        return obj
