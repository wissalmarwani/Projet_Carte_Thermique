# Hetmaps CV Core - GUI Workflow Guide

This guide explains the full user workflow using the GUI tools, from calibration to live overlay output.

## 1. What This Workflow Does

You will:
- Draw linked polygons between the camera frame and floor plan
- Save calibration to JSON
- Start live overlay processing from the same GUI
- Generate tracked output video and JSON results
- Validate output readiness with one command

## 2. Project Folder

Set the project root once if you want the defaults outside the repository:

```powershell
$env:HETMAPS_HOME = "C:\Users\user\Documents\HETMAPS"
```

If `HETMAPS_HOME` is not set, the tools fall back to the repository root.

## 3. Required Files

Make sure these files exist under the project root:
- Video: `vid1.mp4`
- Floor plan: `test_assets\floor_maps\floor_plan.png`
- Model: `models\yolov8n-pose.pt`

## 4. First-Time Setup

### 4.1 Install dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4.2 Install project in editable mode

```powershell
.\venv\Scripts\python.exe -m pip install -e .
```

## 5. Main GUI Command (Recommended)

Use this single command:

```powershell
.\venv\Scripts\python.exe .\examples\07_zone_link_calibration.py --video .\vid1.mp4
```

## 6. GUI Flow (Simple)

The GUI has 3 actions:
- `Add Linked Pair`
- `Reset Current Pair`
- `Start`

Drawing flow per zone:
1. Draw 4 points on the camera image
2. Polygon auto-closes at point 4
3. Draw 4 points on the floor map
4. Polygon auto-closes at point 4
5. Click `Add Linked Pair`
6. Repeat for as many zones as needed
7. Click `Start`

What `Start` does:
- Saves calibration to `calibrations/linked_zones.json`
- Launches live overlay processing immediately

## 7. What You Should See During Live Processing

Live windows:
- Camera overlay view with boxes, IDs, wrists, zones, and HUD
- Real-time heatmap window

Stop behavior:
- Press `q` in live windows to stop processing cleanly

## 8. Generated Outputs

### 8.1 Calibration outputs
- `calibrations/linked_zones.json`
- `calibrations/camera_zones_preview.png`
- `calibrations/floor_plan_with_roi.png`

### 8.2 Run outputs
Inside `test_run_output_live/<video_name>/`:
- `tracked_video.mp4`
- `detections.json`
- `tracking_data.json`
- `stop_events.json`
- `interaction_events.json`
- `heatmap_data.json`

For `vid1.mp4`, tracked video path is typically:
- `test_run_output_live/vid1/tracked_video.mp4`

## 9. Validate Run Quality

Run:

```powershell
.\venv\Scripts\python.exe .\examples\06_validate_run_output.py --run-dir .\test_run_output_live\vid1
```

Possible results:
- `READY`: key metrics are non-zero
- `NOT READY`: one or more key metrics are zero

## 10. Optional: Run Live Overlay Separately

If you already have a saved calibration file and want to run overlay directly:

```powershell
.\venv\Scripts\python.exe .\examples\08_live_overlay.py --video .\vid1.mp4 --calibration .\calibrations\linked_zones.json
```

## 11. Troubleshooting

### 11.1 GUI does not open
Run:

```powershell
.\venv\Scripts\python.exe -m pip install "PySide6>=6.8.0,<7.0.0"
```

### 11.2 Model not found
Make sure this exists:
- `models/yolov8n-pose.pt` or the equivalent path under `HETMAPS_HOME`

If missing, run:

```powershell
.\venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt')"
```

Then move/copy it to `models/yolov8n-pose.pt` if needed.

### 11.3 Output runs but metrics are zero
This is usually input/calibration quality, not a crash.
Try:
- Longer video
- Clear person visibility
- Better polygon alignment between camera and floor
- Multiple linked zones covering active areas

## 12. Quick Start Checklist

1. Install requirements
2. Install editable package
3. Launch GUI calibration command
4. Draw and add linked pairs
5. Click `Start`
6. Confirm `tracked_video.mp4` exists
7. Run validator on output folder
