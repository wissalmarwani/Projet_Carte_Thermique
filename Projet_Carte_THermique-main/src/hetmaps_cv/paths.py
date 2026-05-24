from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOME = Path(os.environ.get("HETMAPS_HOME", PROJECT_ROOT)).expanduser()

DEFAULT_MODEL_PATH = DEFAULT_HOME / "models" / "yolov8n-pose.pt"
DEFAULT_FLOOR_PLAN_PATH = DEFAULT_HOME / "test_assets" / "floor_maps" / "floor_plan.png"
DEFAULT_CALIBRATION_PATH = DEFAULT_HOME / "calibrations" / "linked_zones.json"
DEFAULT_LIVE_OUTPUT_DIR = DEFAULT_HOME / "test_run_output_live"
DEFAULT_LIVE_HEATMAP_OUTPUT_DIR = DEFAULT_HOME / "test_run_output_live_heatmap"
DEFAULT_BASIC_OUTPUT_DIR = DEFAULT_HOME / "output"


def project_path(*parts: str) -> Path:
    return DEFAULT_HOME.joinpath(*parts)


def resolve_project_path(path_value: str | Path) -> Path:
    candidate = Path(path_value).expanduser()
    if candidate.is_absolute():
        return candidate

    for base in (DEFAULT_HOME, PROJECT_ROOT):
        resolved = base / candidate
        if resolved.exists():
            return resolved

    return DEFAULT_HOME / candidate
