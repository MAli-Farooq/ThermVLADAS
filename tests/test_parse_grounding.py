"""Pure-function tests for VLM grounding box rescaling (no GPU, no model).

Run:  python -m pytest -q tests/
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the shared GPUs on import (unsloth probes them)

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

import thermal_vlm_studio as app  # noqa: E402

W, H = 640, 480
QWEN3_BASE = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"


def boxes(text, model_size):
    return [(lbl, box) for lbl, _, box in app.parse_grounding(text, (W, H), model_size, raw=True)]


def test_qwen25_pixel_coords_on_resized_input():
    # Qwen2.5-VL: absolute pixels on the resized input, here a 46x34 grid of 14-px patches = 644x476
    ms = app.grounding_model_size([1, 34, 46], qwen3_vl=False)
    assert ms == (644, 476)
    out = boxes('[{"bbox_2d": [322, 238, 644, 476], "label": "person"}]', ms)
    assert out == [("person", (320, 240, 640, 480))]


def test_qwen3_relative_1000_grid():
    # Qwen3-VL: 0-1000 relative grid regardless of the image_grid_thw
    ms = app.grounding_model_size([1, 34, 46], qwen3_vl=True)
    assert ms == (1000, 1000)
    out = boxes('```json\n[{"bbox_2d": [500, 500, 877, 1000], "label": "car"}]\n```', ms)
    assert out == [("car", (320, 240, 561, 480))]   # 877 * 640/1000 = 561.3


def test_qwen3_box_would_be_misplaced_on_14px_grid():
    # The old behaviour: x=877 read as pixels of a 644-px input -> clipped at the right edge
    txt = '[{"bbox_2d": [700, 100, 877, 300], "label": "car"}]'
    old = boxes(txt, app.grounding_model_size([1, 34, 46], qwen3_vl=False))
    new = boxes(txt, app.grounding_model_size([1, 34, 46], qwen3_vl=True))
    assert old != new
    assert new == [("car", (448, 48, 561, 144))]


def test_no_grid_keeps_identity_for_non_qwen():
    assert app.grounding_model_size(None, qwen3_vl=False) is None
    out = boxes('[{"bbox_2d": [10, 20, 30, 40], "label": "person"}]', None)
    assert out == [("person", (10, 20, 30, 40))]


@pytest.mark.parametrize("kwargs, expected", [
    (dict(model=SimpleNamespace(config=SimpleNamespace(model_type="qwen3_vl"))), True),
    (dict(model=SimpleNamespace(config=SimpleNamespace(model_type="qwen2_5_vl"))), False),
    (dict(model=SimpleNamespace(config=SimpleNamespace(architectures=["Qwen3VLForConditionalGeneration"]))), True),
    (dict(model=SimpleNamespace(peft_config={"default": SimpleNamespace(base_model_name_or_path=QWEN3_BASE)})), True),
    (dict(tokenizer=type("Qwen3VLProcessor", (), {})()), True),
    (dict(tokenizer=type("Qwen2_5_VLProcessor", (), {})()), False),
    (dict(path="/x/QWEN/outputs-qwen-7B-2409-2026/checkpoint-1798"), False),
    (dict(), False),
])
def test_is_qwen3_vl(kwargs, expected):
    assert app.is_qwen3_vl(**kwargs) is expected


def test_is_qwen3_vl_from_adapter_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text('{"base_model_name_or_path": "%s"}' % QWEN3_BASE)
    assert app.is_qwen3_vl(path=str(tmp_path))
