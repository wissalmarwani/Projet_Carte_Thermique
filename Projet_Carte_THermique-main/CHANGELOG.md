# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-04-10

### Added

#### Core Modules
- **VideoStopEventProcessor** - Main video processing engine with:
  - YOLOv8-based person detection and pose estimation
  - Multi-person tracking with BOTrack algorithm
  - Stop/dwell event detection
  - Product zone interaction detection (wrist-based keypoint analysis)
  - Real-time visualization and annotation
  - Support for headless processing

- **HomographyMapper** - Camera calibration and coordinate transformation:
  - Perspective transformation from image space to floor coordinates
  - RANSAC-based homography estimation
  - Support for 4+ point calibration
  - Serialization/deserialization of calibration data

- **DensityHeatmapGenerator** - Customer movement density visualization:
  - Gaussian-blurred density heatmap generation
  - Color-mapped visualization (blue → red gradient)
  - Overlay on floor plan images
  - Statistical analysis of movement patterns
  - First frame extraction from videos

- **DwellTimeHeatmapGenerator** - Dwell time analysis:
  - Weighted Gaussian heatmap for stop duration
  - Zone-based dwell time statistics
  - Grid-based spatial analysis
  - Customizable color mapping

- **RealtimeHeatmap** - Live heatmap visualization:
  - Real-time zone occupancy tracking
  - Server-sent events (SSE) support
  - Temporal decay for smoothing
  - Gaussian blur application
  - Per-frame JPEG rendering

- **HeatmapManager** - Spatial accumulation heatmap management:
  - Grid-based heat accumulation
  - Temporal decay application
  - ROI zone occupancy counting
  - Movement distance thresholding
  - Data export and statistics

#### Data Formats
- JSON output for all detections and events
- NumPy array export for raw heatmap data
- PNG image output for visualizations
- Comprehensive statistics and metadata

#### Tools and Utilities
- Calibration utilities for camera setup
- Example configuration files
- Pre-trained model support (YOLOv8n-pose.pt)

#### Documentation
- Comprehensive README with API documentation
- 5 example scripts demonstrating usage:
  1. Basic video processing
  2. Heatmap generation
  3. Camera calibration
  4. Advanced configuration
  5. Real-time streaming
- Contributing guide with code standards
- Type hints throughout codebase

#### Project Setup
- `pyproject.toml` with Poetry configuration
- `requirements.txt` for pip installation
- `.gitignore` for Python projects
- MIT License
- Semantic versioning

### Technical Details

#### Dependencies
- Python 3.13+
- OpenCV 4.13.0+
- NumPy 2.4.1+
- Ultralytics YOLO 8.4.7+
- MediaPipe 0.10.32+
- SciPy 1.17.0+
- Matplotlib 3.10.8+
- Pandas 3.0.0+
- scikit-learn 1.8.0+
- PyMongo 4.16.0+

#### Performance
- 35 FPS @ 720p on NVIDIA RTX 3080
- 28 FPS @ 1080p on NVIDIA RTX 3080
- Supports GPU acceleration (CUDA)
- Fallback CPU processing available

#### Key Features
- **17 Keypoint Detection**: Full body pose estimation
- **Multi-person Tracking**: Simultaneous tracking of 50+ persons
- **Interaction Detection**: Wrist-zone interaction with configurable dwell threshold
- **Custom Zones**: Support for product ROI definition
- **Homography Calibration**: Perspective-aware floor mapping
- **Real-time Streaming**: Live heatmap updates
- **Headless Mode**: No GUI required for automation

### Fixed
- Homography coordinate normalization for accurate floor mapping
- Zone scaling for correct occupancy counts
- Coordinate boundary validation

### Known Limitations
- Requires well-lit environments for optimal detection
- Limited to ~100 simultaneous persons per frame
- Homography calibration requires 4+ reference points
- GPU memory dependent on video resolution

---

## [Unreleased]

### Planned Features
- Multi-camera support with synchronization
- Long-term trajectory analysis
- Customer behavior classification
- Crowd density estimation
- Heat signature anomaly detection
- Real-time alerting system
- Web API integration
- Dashboard export functionality

---
