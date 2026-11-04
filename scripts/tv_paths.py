"""Paths shared by every ThermVLADAS script. Override them with environment variables:

    export THERMVLADAS_ROOT=/path/to/ThermVLADAS     # this repo: checkpoints (LLAMA/, QWEN/, ...), eval_sets/, results
    export THERMVLADAS_DATA=/path/to/datasets        # contains LYNRED/, C3I Thermal Automotive Dataset/, FLIR-V2/
    export THERMVLADAS_YOLO=/path/to/flir_yolov8n_finetuned.pt
"""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
THERMVLADAS_ROOT = os.environ.get("THERMVLADAS_ROOT", str(_REPO))
DATASETS_ROOT = os.environ.get("THERMVLADAS_DATA", str(_REPO / "datasets"))
YOLO_WEIGHTS = os.environ.get("THERMVLADAS_YOLO", str(_REPO / "weights" / "flir_yolov8n_finetuned.pt"))
