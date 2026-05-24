"""
Hetmaps CV Core - Retail Analytics Computer Vision Pipeline

A comprehensive computer vision system for analyzing customer behavior in retail environments
using YOLO-based person detection, homography calibration, and spatial heatmap generation.

Core modules:
  - processors: Video processing and person tracking
  - heatmaps: Density and dwell time visualization
  - calibration: Camera calibration and coordinate mapping
"""

__version__ = "0.1.0"
__author__ = "Ahmed Chakroun"
__description__ = "Retail Analytics Computer Vision Pipeline"

from hetmaps_cv.processors.video_processor import VideoStopEventProcessor
from hetmaps_cv.calibration.homography_mapper import HomographyMapper
from hetmaps_cv.heatmaps.density_heatmap_generator import DensityHeatmapGenerator
from hetmaps_cv.heatmaps.dwell_time_heatmap_generator import DwellTimeHeatmapGenerator
from hetmaps_cv.heatmaps.realtime_heatmap import RealtimeHeatmap
from hetmaps_cv.heatmaps.heatmap_manager import HeatmapManager
from hetmaps_cv.tools.zone_link_calibration import ZoneLinkCalibrationGUI, run_zone_link_calibration
from hetmaps_cv.tools.live_overlay import LiveOverlayRunner, run_live_overlay

__all__ = [
    'VideoStopEventProcessor',
    'HomographyMapper',
    'DensityHeatmapGenerator',
    'DwellTimeHeatmapGenerator',
    'RealtimeHeatmap',
    'HeatmapManager',
    'ZoneLinkCalibrationGUI',
    'run_zone_link_calibration',
    'LiveOverlayRunner',
    'run_live_overlay',
]
