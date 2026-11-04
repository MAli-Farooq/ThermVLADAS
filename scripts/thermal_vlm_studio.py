"""
Thermal VLM Studio
==================
Interactive dashboard for a fine-tuned thermal vision-language model.

  * Find objects (YOLO detector, VLM grounding, or Ensemble), click one to inspect it
  * Per-object and whole-scene heatmaps, intensity histograms and statistics
  * Ask free-form questions about the whole scene or a single selected object

Run:  python thermal_vlm_studio.py      ->  http://localhost:7860

Notes
-----
* Heatmaps/histograms use *pixel intensity* (0-255), not calibrated temperature.
  Enter a scene min/max in deg C to get an approximate linear conversion.
* Optional deps: `pip install ultralytics` for the YOLO backend.
"""
from __future__ import annotations

from tv_paths import THERMVLADAS_ROOT, YOLO_WEIGHTS  # noqa: E402  (edit paths via env vars, see README)
import concurrent.futures
import functools
import gc
import html
import inspect
import json
import os
import re
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Optional

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Unsloth must be imported before transformers/peft so its patches apply.
try:
    from unsloth import FastVisionModel
except Exception:  # not installed / no GPU: the UI still starts, loading a model will explain why
    FastVisionModel = None
try:
    import torch
except Exception:
    torch = None


# ============================================================================
# Settings
# ============================================================================
APP_TITLE = "Thermal VLM Studio"

AVAILABLE_MODELS = [
    THERMVLADAS_ROOT + "/LLAMA/Thermal-lora_Llama-11B-2026",
    THERMVLADAS_ROOT + "/QWEN/Thermal-lora_Qwen-7B-2026",
    THERMVLADAS_ROOT + "/PIXTRAL/Thermal-lora_Pixtral-2026",
    THERMVLADAS_ROOT + "/GEMMA/Thermal-lora_Gemma-4B-2026",
    THERMVLADAS_ROOT + "/QWEN-4B/Thermal-lora_Qwen-4B-2026",
    THERMVLADAS_ROOT + "/GEMMA/outputs-gemma-4B-2409-2026/checkpoint-1798",
    THERMVLADAS_ROOT + "/QWEN/outputs-qwen-7B-2409-2026/checkpoint-1798",
    THERMVLADAS_ROOT + "/PIXTRAL/outputs-Pixtral-12B-2409-2026/checkpoint-1798",
    THERMVLADAS_ROOT + "/QWEN-4B/outputs-qwen-4B-2409-2026/checkpoint-1798",
]
DEFAULT_YOLO_WEIGHTS = YOLO_WEIGHTS
GROUNDING_CLASSES = "person, car, pole"
BACKENDS = ["YOLO detector", "VLM grounding (experimental)", "Ensemble (YOLO + VLM)"]
CMAPS = ["inferno", "turbo", "jet", "plasma", "magma", "hot"]

# Prompts match the wording the training notebook teaches the model.
PRESET_PROMPTS = [
    "Describe what is happening in this long-wave infrared frame.",
    "How many people are visible in this thermal image?",
    "How many cars are visible in this thermal image?",
    "Return the object counts for this thermal image as JSON.",
    "Which object looks hottest and why?",
]

QWEN_PATCH = 14  # Qwen2/2.5-VL pixel size of one image_grid_thw unit
QWEN3_GRID = (1000, 1000)  # Qwen3-VL emits boxes on a 0-1000 relative grid, independent of input size

# Plot / drawing colours (black dashboard)
BG, PANEL, GRID, TEXT = "#000000", "#0b0b0e", "#23232b", "#c9ccd6"
CLASS_COLORS = {"person": "#3ddcff", "car": "#ffb547", "pole": "#ff6fb1"}
FALLBACK_COLORS = ["#7cf29a", "#b69cff", "#ff7a6b", "#6fa8ff", "#f2e05c", "#48e0c4"]

# Different backends (and free-form VLM grounding) spell the same class differently.
# Normalising labels before they are merged/counted is what makes an "ensemble" count
# meaningful: without it, a YOLO "car" and a VLM "vehicle" box over the same object
# count as two different classes instead of one deduplicated object.
LABEL_ALIASES = {
    "people": "person", "human": "person", "humans": "person",
    "pedestrian": "person", "pedestrians": "person", "man": "person", "woman": "person",
    "vehicle": "car", "vehicles": "car", "automobile": "car", "cars": "car",
    "lamppost": "pole", "lamp post": "pole", "utility pole": "pole", "poles": "pole",
    "streetlight": "pole", "street light": "pole", "lamp": "pole",
    "bicycle": "bike", "bicycles": "bike", "bikes": "bike", "cyclist": "bike",
}
IRREGULAR_PLURALS = {"person": "people", "bus": "buses"}


class UserFacingError(Exception):
    """Problems the user can fix (no image, no model...). Shown as a toast in the UI."""


# ============================================================================
# Data classes + small helpers
# ============================================================================
@dataclass
class Det:
    id: int
    label: str
    conf: Optional[float]  # None when the backend gives no score (VLM grounding)
    box: tuple  # (x1, y1, x2, y2) in original image pixels

    @property
    def name(self):
        return f"#{self.id} {self.label}" + (f"  {self.conf:.2f}" if self.conf is not None else "")


@dataclass
class Scale:
    """Optional linear map from 8-bit intensity to deg C. Inactive -> raw intensity."""
    t_min: Optional[float] = None
    t_max: Optional[float] = None

    @property
    def active(self):
        return self.t_min is not None and self.t_max is not None

    @property
    def unit(self):
        return "deg C (approx.)" if self.active else "intensity (0-255)"

    @property
    def short(self):
        return "C" if self.active else "int"

    def apply(self, v):
        v = np.asarray(v, dtype=np.float32)
        return self.t_min + v / 255.0 * (self.t_max - self.t_min) if self.active else v

    def fmt(self, v):
        return f"{float(v):.1f}" if self.active else f"{float(v):.0f}"


def make_scale(t_min, t_max):
    try:
        if t_min is None or t_max is None or float(t_min) == float(t_max):
            return Scale()
        return Scale(float(t_min), float(t_max))
    except (TypeError, ValueError):
        return Scale()


def class_color(label):
    return CLASS_COLORS.get(label) or FALLBACK_COLORS[zlib.crc32(label.encode()) % len(FALLBACK_COLORS)]


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def to_gray(img, polarity):
    """uint8 grayscale where a bigger value always means hotter."""
    g = np.asarray(img.convert("L"), dtype=np.uint8)
    return 255 - g if polarity == "Black-hot" else g


def clip_box(box, size):
    w, h = size
    x1, y1, x2, y2 = box
    x1, x2 = sorted((int(round(x1)), int(round(x2))))
    y1, y2 = sorted((int(round(y1)), int(round(y2))))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return (x1, y1, max(x2, x1 + 1), max(y2, y1 + 1))


def pad_box(box, size, frac=0.15):
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * frac) + 2, int((y2 - y1) * frac) + 2
    return clip_box((x1 - px, y1 - py, x2 + px, y2 + py), size)


def roi(gray, box):
    x1, y1, x2, y2 = box
    return gray[y1:y2, x1:x2]


def parse_sel(label):
    m = re.match(r"#(\d+)", label or "")
    return int(m.group(1)) if m else None


def find_det(dets, sel_id):
    return next((d for d in dets if d.id == sel_id), None)


def fig_to_pil(fig):
    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


def get_font(size):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def normalize_label(label):
    """Map synonyms from different backends onto one canonical class name."""
    return LABEL_ALIASES.get(str(label).strip().lower(), str(label).strip().lower())


def plural_of(label):
    if label in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[label]
    return label if label.endswith("s") else label + "s"


def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou


def iou_suppress_dets(raw_dets, iou_thresh=0.45):
    """Sort detections by confidence/priority and suppress overlapping duplicate bounding boxes.

    Labels are normalised first (see LABEL_ALIASES) so that, e.g., a YOLO "car" box and a
    VLM "vehicle" box over the same object are recognised as the same class before the
    IoU check decides whether they are the same physical object.
    """
    normalized = [(normalize_label(label), conf, box) for label, conf, box in raw_dets]
    sorted_raw = sorted(
        normalized,
        key=lambda x: (x[1] if x[1] is not None else 0.5, (x[2][2] - x[2][0]) * (x[2][3] - x[2][1])),
        reverse=True
    )
    kept = []
    for item in sorted_raw:
        label, conf, box = item
        duplicate = False
        for k_label, k_conf, k_box in kept:
            if label == k_label and calculate_iou(box, k_box) > iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)

    return number_dets(kept)


# ============================================================================
# Drawing: boxes, heatmaps, histograms
# ============================================================================
def draw_detections(img, dets, selected=None):
    base = img.convert("RGB")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lw = max(2, base.width // 320)
    font = get_font(max(12, base.width // 45))
    for det in dets:
        col = hex_rgb(class_color(det.label))
        is_sel = det.id == selected
        x1, y1, _, _ = det.box
        if is_sel:
            d.rectangle(det.box, fill=col + (60,))
        d.rectangle(det.box, outline=col + (255,), width=lw * 2 if is_sel else lw)
        tag = det.name.replace("  ", " ")
        tb = d.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 8)
        d.rectangle((x1, ty, x1 + tw + 10, ty + th + 8), fill=col + (235,))
        d.text((x1 + 5, ty + 4 - tb[1]), tag, fill=(0, 0, 0, 255), font=font)
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def _new_fig(w, h):
    return Figure(figsize=(w, h), dpi=110, facecolor=BG)


def _style_axes(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color("#f2f3f7")
    ax.grid(color=GRID, alpha=0.6, lw=0.5)


def render_heatmap(gray, cmap, alpha, stretch, scale, title, dets=(), selected=None, focus=None):
    """Heatmap over the grayscale frame. `focus` = box (in gray coords) whose hottest pixel is marked."""
    h, w = gray.shape
    data = scale.apply(gray)
    lo, hi = np.percentile(data, (1, 99)) if stretch else (float(data.min()), float(data.max()))
    if hi - lo < 1e-6:
        hi = lo + 1.0

    fig = _new_fig(6.4, min(8.0, max(2.6, 5.6 * h / w + 0.6)))
    ax = fig.add_subplot(111)
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    im = ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi, alpha=alpha)
    ax.axis("off")
    ax.set_title(title, color="#f2f3f7", fontsize=10)

    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(scale.unit, color=TEXT, fontsize=8)
    cb.ax.tick_params(colors=TEXT, labelsize=7)
    cb.outline.set_edgecolor(GRID)

    for det in dets:
        x1, y1, x2, y2 = det.box
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=class_color(det.label),
                               lw=2.4 if det.id == selected else 1.1))
    region = focus or (0, 0, w, h)
    if focus:
        x1, y1, x2, y2 = focus
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="white", ls="--", lw=1.0))
    sub = roi(gray, region)
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    hx, hy = region[0] + ix, region[1] + iy
    ax.plot(hx, hy, marker="+", color="white", ms=13, mew=1.8)
    ax.annotate(f"hottest {scale.fmt(scale.apply(gray[hy, hx]))}", (hx, hy), xytext=(8, -10),
                textcoords="offset points", color="white", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", fc=(0, 0, 0, 0.65), ec="none"))
    return fig_to_pil(fig)


def render_histogram(scene_gray, series, scale, title, bins=64):
    """series: list of dicts(label, px, color, lw, ls). The scene is drawn as a filled backdrop."""
    fig = _new_fig(6.4, 3.3)
    ax = fig.add_subplot(111)
    _style_axes(ax)
    edges = np.linspace(0, 256, bins + 1)
    centers = scale.apply((edges[:-1] + edges[1:]) / 2)
    dens, _ = np.histogram(scene_gray, bins=edges, density=True)
    ax.fill_between(centers, dens, step="mid", color="#4b4f66", alpha=0.55,
                    label=f"scene (mean {scale.fmt(scene_gray.mean())})")
    for s in series:
        if s["px"].size == 0:
            continue
        d, _ = np.histogram(s["px"], bins=edges, density=True)
        ax.plot(centers, d, color=s["color"], lw=s.get("lw", 1.6), ls=s.get("ls", "-"),
                label=f"{s['label']} (mean {scale.fmt(s['px'].mean())})")
    ax.set_xlabel(scale.unit)
    ax.set_ylabel("density")
    ax.set_title(title, fontsize=10)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7, loc="upper right")
    return fig_to_pil(fig)


# ============================================================================
# HTML fragments (all user/model text is escaped)
# ============================================================================
def chip(kind, text):
    return f'<div class="chip {kind}">{html.escape(text)}</div>'


def stat_tiles(items):
    cells = "".join(f'<div class="stat"><span>{html.escape(str(k))}</span><b>{html.escape(str(v))}</b></div>'
                    for k, v in items)
    return f'<div class="stat-grid">{cells}</div>'


def counts_html(dets):
    if not dets:
        return '<div class="note">No objects yet. Run "Find objects".</div>'
    counts = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    cells = "".join(f'<div class="count" style="--c:{class_color(k)}"><b>{v}</b>{html.escape(k)}</div>'
                    for k, v in sorted(counts.items()))
    return f'<div class="count-row">{cells}</div>'


def chat_html(history):
    if not history:
        return '<div class="note">Answers appear here. Pick a preset or type your own question.</div>'
    out = []
    for q, a, scope, secs in history[-20:]:
        out.append(f'<div class="bubble q"><span class="tag">{html.escape(scope)}</span>{html.escape(q)}</div>'
                   f'<div class="bubble a">{html.escape(a)}<span class="tag">{secs:.1f}s</span></div>')
    return '<div class="chat">' + "".join(out) + "</div>"


def roi_stat_items(px, scale):
    v = scale.apply(px)
    u = scale.short
    return [(f"min ({u})", scale.fmt(v.min())), (f"mean ({u})", scale.fmt(v.mean())),
            (f"max ({u})", scale.fmt(v.max())), (f"std ({u})", f"{v.std():.1f}"),
            (f"95th pct ({u})", scale.fmt(np.percentile(v, 95))), ("pixels", f"{v.size:,}")]


# ============================================================================
# Detection backends
# ============================================================================
_yolo_cache = {"path": None, "model": None}


def detect_yolo(img, weights, conf, iou, raw=False):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise UserFacingError("The YOLO backend needs ultralytics: pip install ultralytics")
    weights = (weights or "").strip()
    if not weights:
        raise UserFacingError("Enter the path to your YOLO weights (.pt).")
    if _yolo_cache["path"] != weights:
        try:
            _yolo_cache.update(path=weights, model=YOLO(weights))
        except Exception as e:
            raise UserFacingError(f"Could not load YOLO weights '{weights}': {e}")
    res = _yolo_cache["model"].predict(np.asarray(img.convert("RGB")), conf=conf, iou=iou, verbose=False)[0]
    raw_list = []
    for xyxy, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                          res.boxes.cls.cpu().numpy().astype(int)):
        raw_list.append((normalize_label(res.names[int(k)]), float(c), clip_box(xyxy, img.size)))
    return raw_list if raw else number_dets(raw_list)


def number_dets(raw):
    """raw: list of (label, conf, box) -> Det list, ids grouped by class then left-to-right."""
    raw = sorted(raw, key=lambda r: (r[0], r[2][0]))
    return [Det(i, lbl, conf, box) for i, (lbl, conf, box) in enumerate(raw)]


def parse_grounding(text, img_size, model_size=None, raw=False):
    """Parse Qwen-style JSON boxes: [{"bbox_2d": [x1,y1,x2,y2], "label": "person"}, ...]."""
    W, H = img_size
    cleaned = re.sub(r"```(?:json)?", "", text)
    items = []
    m = re.search(r"\[.*\]", cleaned, re.S)
    if m:
        try:
            items = json.loads(m.group(0))
        except json.JSONDecodeError:
            items = []
    if not items:  # truncated / malformed list: salvage complete {...} objects one by one
        for chunk in re.findall(r"\{[^{}]*\}", cleaned):
            try:
                items.append(json.loads(chunk))
            except json.JSONDecodeError:
                pass
    parsed = []
    for it in items:
        if not isinstance(it, dict):
            continue
        box = it.get("bbox_2d") or it.get("bbox") or it.get("box")
        try:
            box = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if len(box) == 4:
            label = normalize_label(it.get("label") or it.get("name") or "object")
            parsed.append((label, box))
    allv = [v for _, b in parsed for v in b]
    if allv and max(allv) <= 1.5:      # normalised 0-1 coordinates
        sx, sy = W, H
    elif model_size:                    # pixels of the (resized) image the model actually saw
        sx, sy = W / model_size[0], H / model_size[1]
    else:
        sx = sy = 1.0
    raw_list = []
    for label, (x1, y1, x2, y2) in parsed:
        box = clip_box((x1 * sx, y1 * sy, x2 * sx, y2 * sy), (W, H))
        if box[2] - box[0] > 1 and box[3] - box[1] > 1:
            raw_list.append((label, None, box))
    return raw_list if raw else number_dets(raw_list)


def detect_vlm(img, classes_text, raw=False):
    classes = ", ".join(c.strip() for c in classes_text.split(",") if c.strip()) or GROUNDING_CLASSES
    prompt = (f"Locate every {classes} in this thermal image and output the bounding box of each one in JSON: "
              '[{"bbox_2d": [x1, y1, x2, y2], "label": "<class>"}]')
    text, model_size = vlm_generate(img, prompt, max_new_tokens=512)
    dets = parse_grounding(text, img.size, model_size, raw=raw)
    if not dets and not raw:
        raise UserFacingError("The model returned no parsable boxes. Grounding works best with the Qwen2.5-VL "
                              "checkpoints; Pixtral was never trained to output boxes. Try the YOLO backend.")
    return dets


def detect_ensemble(img, weights, conf, iou, classes_text):
    """Run YOLO & VLM in parallel threads and aggregate detections without duplicates."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_yolo = executor.submit(detect_yolo, img, weights, conf, iou, True)
        future_vlm = executor.submit(detect_vlm, img, classes_text, True)

        raw_yolo = future_yolo.result()
        try:
            raw_vlm = future_vlm.result()
        except Exception:
            raw_vlm = []

    combined_raw = raw_yolo + raw_vlm
    if not combined_raw:
        raise UserFacingError("Neither YOLO nor VLM grounding detected any objects.")

    # iou_suppress_dets also normalises labels, so a YOLO "car" and a VLM "vehicle" box
    # over the same object are merged into a single detection rather than counted twice.
    return iou_suppress_dets(combined_raw, iou_thresh=iou)


# ============================================================================
# Deterministic counting answers
# ============================================================================
# "Find objects" (whichever backend, including the merged Ensemble) is the single source
# of truth for counts. Counting/presence questions are answered directly by counting the
# current `dets`, instead of asking the VLM to produce a number in free text -- that number
# could drift from the detector's own count and defeats the point of running an ensemble.
_COUNT_RE = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal\b")
_PRESENCE_RE = re.compile(r"\bare there\b|\bis there\b|\bany\b|\bdo you see\b|\bcan you see\b")
_JSON_RE = re.compile(r"\bjson\b")
_TOTAL_RE = re.compile(r"\b(objects?|things?|items?)\b")


def classes_in_question(question, labels):
    ql = question.lower()
    hits = []
    for label in labels:
        names = {label, plural_of(label)}
        if any(re.search(rf"\b{re.escape(n)}\b", ql) for n in names):
            hits.append(label)
    return hits


def direct_count_answer(question, dets):
    """Returns a deterministic answer string for a counting/presence/JSON question, or
    None when the question isn't one of those (the caller should fall back to the VLM)."""
    if not dets or not question:
        return None
    ql = question.lower()
    counts = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    labels = list(counts)
    hit_labels = classes_in_question(question, labels)
    is_count, is_presence, is_json = _COUNT_RE.search(ql), _PRESENCE_RE.search(ql), _JSON_RE.search(ql)

    if is_json and (hit_labels or "count" in ql or "object" in ql):
        target = {l: counts[l] for l in (hit_labels or labels)}
        return json.dumps(target)

    if hit_labels and (is_count or is_presence):
        total = sum(counts[l] for l in hit_labels)
        parts = [f"{counts[l]} {l if counts[l] == 1 else plural_of(l)}" for l in hit_labels]
        body = " and ".join(parts)
        if is_presence and not is_count:
            return f"{'Yes' if total else 'No'}, there {'is' if total == 1 else 'are'} {body} in the scene."
        return f"There {'is' if total == 1 else 'are'} {body} in the scene."

    if is_count and not hit_labels and _TOTAL_RE.search(ql):
        total = sum(counts.values())
        if total == 0:
            return "No objects are detected in the scene."
        breakdown = ", ".join(f"{v} {k if v == 1 else plural_of(k)}" for k, v in sorted(counts.items()))
        return f"There are {total} objects in total: {breakdown}."

    return None


# ============================================================================
# VLM loading + generation
# ============================================================================
class _ModelState:
    model = None
    tokenizer = None
    path = None
    qwen3_vl = False  # grounding coords on the 0-1000 grid instead of the 14-px input grid


STATE = _ModelState()
_LOCK = threading.Lock()  # one GPU job at a time


def is_qwen3_vl(model=None, tokenizer=None, path=None):
    """True if the loaded VLM is Qwen3-VL (config model_type, processor class, adapter base or path)."""
    names = [path or ""]
    cfg = getattr(model, "config", None)
    names += [getattr(cfg, "model_type", None) or "", " ".join(getattr(cfg, "architectures", None) or [])]
    names.append(type(tokenizer).__name__ if tokenizer is not None else "")
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, dict):
        names += [getattr(c, "base_model_name_or_path", None) or "" for c in peft_cfg.values()]
    if path and os.path.isfile(os.path.join(path, "adapter_config.json")):
        try:
            with open(os.path.join(path, "adapter_config.json")) as f:
                names.append(json.load(f).get("base_model_name_or_path") or "")
        except (OSError, json.JSONDecodeError):
            pass
    key = " ".join(names).lower().replace("-", "").replace("_", "")
    return "qwen3vl" in key


def grounding_model_size(grid_thw, qwen3_vl=False):
    """Coordinate frame of the model's boxes: 0-1000 grid for Qwen3-VL, resized input pixels for Qwen2/2.5-VL."""
    if qwen3_vl:
        return QWEN3_GRID
    if grid_thw is None:
        return None
    _, gh, gw = [int(v) for v in grid_thw]
    return (gw * QWEN_PATCH, gh * QWEN_PATCH)


def unload_model():
    STATE.model = STATE.tokenizer = STATE.path = None
    STATE.qwen3_vl = False
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(path):
    if FastVisionModel is None:
        raise UserFacingError("unsloth could not be imported (is it installed and is a GPU available?).")
    path = (path or "").strip()
    with _LOCK:
        if STATE.path == path and STATE.model is not None:
            return f"'{path}' is already loaded."
        unload_model()
        model, tokenizer = FastVisionModel.from_pretrained(model_name=path, load_in_4bit=True)
        FastVisionModel.for_inference(model)
        STATE.model, STATE.tokenizer, STATE.path = model, tokenizer, path
        STATE.qwen3_vl = is_qwen3_vl(model, tokenizer, path)
    return f"Loaded {path}" + (" (Qwen3-VL: grounding boxes on the 0-1000 grid)" if STATE.qwen3_vl else "")


def vlm_generate(image, prompt, max_new_tokens=128, greedy=True, temperature=0.3, min_p=0.1):
    """Returns (text, model_input_size or None). model_input_size is only known for Qwen-VL."""
    with _LOCK:
        if STATE.model is None:
            raise UserFacingError("Load a VLM first (Models & detector, then Load model).")
        model, tok = STATE.model, STATE.tokenizer
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        input_text = tok.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tok(image.convert("RGB"), input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
        kwargs = dict(max_new_tokens=int(max_new_tokens), use_cache=True)
        if greedy:
            kwargs["do_sample"] = False
        else:
            kwargs.update(do_sample=True, temperature=temperature, min_p=min_p)
        with torch.no_grad():
            out = model.generate(**inputs, **kwargs)
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        grid = inputs["image_grid_thw"][0].tolist() if "image_grid_thw" in inputs else None
        size = grounding_model_size(grid, STATE.qwen3_vl) if grid is not None else None
    return text, size


# ============================================================================
# Panel logic (pure functions: easy to test without Gradio)
# ============================================================================
TABLE_COLS = ["ID", "Class", "Conf", "Box x1,y1,x2,y2", "Area %", "Mean", "Max", "Std"]
EMPTY_HINT = '<div class="note">Upload a thermal image to begin.</div>'


def build_table(gray, dets, scale, size):
    rows = []
    for d in dets:
        v = scale.apply(roi(gray, d.box))
        x1, y1, x2, y2 = d.box
        rows.append([d.id, d.label, "-" if d.conf is None else round(d.conf, 2), f"{x1},{y1},{x2},{y2}",
                     round(100 * (x2 - x1) * (y2 - y1) / (size[0] * size[1]), 2),
                     round(float(v.mean()), 1), round(float(v.max()), 1), round(float(v.std()), 1)])
    return pd.DataFrame(rows, columns=TABLE_COLS)


def refresh_views(img, dets, sel_label, cmap, alpha, stretch, polarity, t_min, t_max, show_boxes):
    """Everything derived from (image, detections, selection, display options)."""
    if img is None:
        return (None, pd.DataFrame(columns=TABLE_COLS), None, None, EMPTY_HINT, None, None, None, EMPTY_HINT)
    dets = dets or []
    scale = make_scale(t_min, t_max)
    gray = to_gray(img, polarity)
    sel_id = parse_sel(sel_label)
    sel = find_det(dets, sel_id)

    annotated = draw_detections(img, dets, sel_id)
    table = build_table(gray, dets, scale, img.size)

    # -- whole scene
    scene_heat = render_heatmap(gray, cmap, alpha, stretch, scale, "Scene heatmap",
                                dets if show_boxes else (), sel_id)
    per_class = {}
    for d in dets:
        per_class.setdefault(d.label, []).append(roi(gray, d.box).ravel())
    series = [dict(label=f"{lbl} x{len(px)}", px=np.concatenate(px), color=class_color(lbl))
              for lbl, px in sorted(per_class.items())]
    scene_hist = render_histogram(gray.ravel(), series, scale, "Scene intensity distribution")
    hy, hx = np.unravel_index(int(np.argmax(gray)), gray.shape)
    scene_stats = stat_tiles(roi_stat_items(gray.ravel(), scale) + [("hottest pixel", f"{hx}, {hy}")])

    # -- selected object
    if sel is None:
        msg = ('<div class="note">Click a box on the detection image, or pick an object from the list.</div>'
               if dets else '<div class="note">Run "Find objects" first.</div>')
        return annotated, table, scene_heat, scene_hist, scene_stats, None, None, None, msg

    pbox = pad_box(sel.box, img.size)
    crop = img.convert("RGB").crop(pbox)
    scale_up = max(1.0, 240 / max(crop.size))
    if scale_up > 1:
        crop = crop.resize((int(crop.width * scale_up), int(crop.height * scale_up)), Image.LANCZOS)
    focus = (sel.box[0] - pbox[0], sel.box[1] - pbox[1], sel.box[2] - pbox[0], sel.box[3] - pbox[1])
    obj_heat = render_heatmap(roi(gray, pbox), cmap, alpha, stretch, scale, f"{sel.name.strip()} heatmap",
                              focus=focus)
    obj_px = roi(gray, sel.box).ravel()
    same_class = np.concatenate(per_class[sel.label])
    obj_hist = render_histogram(gray.ravel(), [
        dict(label=f"all {sel.label}", px=same_class, color=class_color(sel.label), lw=1.2, ls="--"),
        dict(label=f"#{sel.id}", px=obj_px, color="#ffffff", lw=2.4),
    ], scale, f"{sel.label} #{sel.id} vs scene")
    hot_delta = scale.apply(obj_px).mean() - scale.apply(gray.ravel()).mean()
    obj_stats = stat_tiles(roi_stat_items(obj_px, scale) +
                           [("vs scene mean", f"{hot_delta:+.1f} {scale.short}")])
    return annotated, table, scene_heat, scene_hist, scene_stats, crop, obj_heat, obj_hist, obj_stats


def run_detection(img, backend, weights, conf, iou, classes_text):
    if img is None:
        raise UserFacingError("Upload a thermal image first.")
    t0 = time.perf_counter()
    if backend == BACKENDS[0]:
        dets = detect_yolo(img, weights, conf, iou)
    elif backend == BACKENDS[1]:
        dets = detect_vlm(img, classes_text)
    else:
        dets = detect_ensemble(img, weights, conf, iou, classes_text)
    return dets, round(time.perf_counter() - t0, 1)


def live_detect_frame(frame, weights, conf, iou):
    """One frame of the live-camera stream. YOLO only -- the VLM backends are far too slow to
    run per-frame, so live mode always uses the fast detector; freezing a frame into the main
    panel is how you get VLM/Ensemble/heatmap analysis on a specific moment. Returns
    (annotated_frame, dets), or (None, []) if there's no frame yet. Raises UserFacingError
    (e.g. missing/bad YOLO weights) exactly like detect_yolo -- the caller decides how to
    surface that in a streaming context."""
    if frame is None:
        return None, []
    dets = detect_yolo(frame, weights, conf, iou)
    return draw_detections(frame, dets), dets


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BATCH_COLS = ["file", "objects", "caption"]


def list_batch_images(paths):
    """paths: whatever gr.File(file_count='directory' or 'multiple') hands back (strings or
    objects with a .name). Returns a sorted, de-duplicated list of image file paths, silently
    skipping non-image files (a folder upload typically also includes labels, READMEs, etc.)."""
    if not paths:
        return []
    out, seen = [], set()
    for p in paths:
        p = p if isinstance(p, str) else getattr(p, "name", None)
        if p and os.path.splitext(p)[1].lower() in IMAGE_EXTS and p not in seen:
            seen.add(p)
            out.append(p)
    return sorted(out)


def scene_summary_text(dets, caption):
    """Combines the detector's/ensemble's own counts with the VLM's free-text scene
    description, so the headline numbers always come from the detections rather than
    whatever the caption happened to mention."""
    counts = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    if counts:
        total = sum(counts.values())
        breakdown = ", ".join(f"{v} {k if v == 1 else plural_of(k)}" for k, v in sorted(counts.items()))
        count_line = f"Detected {total} object{'s' if total != 1 else ''}: {breakdown}."
    else:
        count_line = "No objects detected."
    caption = (caption or "").strip()
    return f"{count_line}\n\n{caption}" if caption else count_line


def run_batch(paths, backend, weights, conf, iou, classes_text, do_caption, caption_prompt, max_tokens,
             progress=None):
    """Runs detection (optionally the YOLO+VLM ensemble) and, optionally, a scene-caption
    question over every image in a folder/selection. Returns (rows, gallery, errors):
    rows feed the results table/CSV, gallery is [(annotated_image, summary_caption), ...],
    errors lists any per-file failures (a batch keeps going past a single bad/corrupt image)."""
    images = list_batch_images(paths)
    if not images:
        raise UserFacingError("No images found. Upload a folder, or select one or more image files.")
    rows, gallery, errors = [], [], []
    for i, path in enumerate(images):
        name = os.path.basename(path)
        if progress is not None:
            progress((i, len(images)), desc=name)
        try:
            img = Image.open(path).convert("RGB")
            dets, _ = run_detection(img, backend, weights, conf, iou, classes_text)
            caption = ""
            if do_caption:
                caption, _ = vlm_generate(img, caption_prompt, max_new_tokens=max_tokens, greedy=True)
            counts = {}
            for d in dets:
                counts[d.label] = counts.get(d.label, 0) + 1
            row = {"file": name, "objects": sum(counts.values()), **counts, "caption": caption}
            rows.append(row)
            annotated = draw_detections(img, dets)
            gallery.append((annotated, f"{name} — {scene_summary_text(dets, caption)[:160]}"))
        except Exception as e:  # noqa: BLE001 - one bad file must not abort the whole batch
            errors.append(f"{name}: {e}")
    if progress is not None:
        progress((len(images), len(images)), desc="done")
    return rows, gallery, errors


def batch_rows_to_df(rows):
    if not rows:
        return pd.DataFrame(columns=BATCH_COLS)
    class_cols = sorted({k for r in rows for k in r} - {"file", "objects", "caption"})
    df = pd.DataFrame(rows).reindex(columns=["file", "objects"] + class_cols + ["caption"])
    df[class_cols] = df[class_cols].fillna(0).astype(int)
    df["caption"] = df["caption"].fillna("")
    return df


def export_batch_csv(rows):
    if not rows:
        raise UserFacingError("Nothing to export yet. Run the batch first.")
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="batch_")
    batch_rows_to_df(rows).to_csv(f.name, index=False)
    return f.name


def object_query_image(img, dets, sel_label):
    det = find_det(dets or [], parse_sel(sel_label))
    if det is None:
        raise UserFacingError("Select an object first, or switch the scope to the whole scene.")
    crop = img.convert("RGB").crop(pad_box(det.box, img.size, 0.2))
    up = max(1.0, 224 / max(crop.size))  # tiny crops need upscaling for the vision encoder
    return crop.resize((int(crop.width * up), int(crop.height * up)), Image.LANCZOS) if up > 1 else crop, det


def detection_hint(dets):
    """Formats exact detection counts and bounding box details for VQA prompt injection."""
    counts = {}
    items = []
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
        items.append(f"#{d.id} {d.label} at box [{d.box[0]},{d.box[1]},{d.box[2]},{d.box[3]}]")

    summary = "Object detection result summary: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())) + "."
    details = " Delineated items: " + "; ".join(items) + "."
    return summary + details + " "


def ask_vlm(img, dets, sel_label, question, scope, use_hint, greedy, temperature, max_tokens):
    if img is None:
        raise UserFacingError("Upload a thermal image first.")
    question = (question or "").strip()
    if not question:
        raise UserFacingError("Type a question or pick a preset.")

    # Counting/presence/JSON-count questions about the whole scene are answered directly
    # from the current detections (whatever backend produced them, including the merged
    # Ensemble), so the number in the chat always equals the number on the Objects tab.
    if scope != "Selected object":
        t0 = time.perf_counter()
        direct = direct_count_answer(question, dets)
        if direct is not None:
            return direct, "whole scene (from detections)", time.perf_counter() - t0

    target, tag = img, "whole scene"
    if scope == "Selected object":
        target, det = object_query_image(img, dets, sel_label)
        tag = det.name.strip()

    # Always inject detection details if available to merge YOLO & VLM context
    hint_str = detection_hint(dets) if (use_hint and dets and scope != "Selected object") else ""
    prompt = f"[Context: {hint_str}]\nQuestion: {question}\nPlease provide a unified and accurate answer based on the visual features and the provided object detection metrics." if hint_str else question

    t0 = time.perf_counter()
    answer, _ = vlm_generate(target, prompt, max_new_tokens=max_tokens, greedy=greedy, temperature=temperature)
    return answer or "(empty answer)", tag, time.perf_counter() - t0


def export_csv(dets):
    if not dets:
        raise UserFacingError("Nothing to export yet. Run 'Find objects'.")
    df = pd.DataFrame([[d.id, d.label, d.conf, *d.box] for d in dets],
                      columns=["id", "class", "conf", "x1", "y1", "x2", "y2"])
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="detections_")
    df.to_csv(f.name, index=False)
    return f.name


# ============================================================================
# Look and feel
# ============================================================================
CSS = """
:root, .dark, body, gradio-app, .gradio-container {
  --body-background-fill:#000; --background-fill-primary:#0b0b0e; --background-fill-secondary:#08080a;
  --block-background-fill:#0b0b0e; --block-border-color:#1d1d24; --border-color-primary:#23232b;
  --body-text-color:#e9eaf0; --body-text-color-subdued:#8b8d9c; --input-background-fill:#060608;
  --block-label-background-fill:#0b0b0e; --block-label-text-color:#8b8d9c; --block-title-text-color:#b9bccb;
  --table-even-background-fill:#0b0b0e; --table-odd-background-fill:#101015; --shadow-drop:none;
  --button-secondary-background-fill:#15151b; --button-secondary-background-fill-hover:#1d1d25;
}
body, .gradio-container { background:#000 !important; }
.gradio-container { max-width:1500px !important; margin:auto; font-feature-settings:"tnum"; }
footer { display:none !important; }

.hero { padding:22px 4px 14px; border-bottom:1px solid #1d1d24; position:relative; display:flex; align-items:center; gap:16px; }
.hero::after { content:""; position:absolute; left:0; bottom:-1px; width:100%; height:2px;
  background:linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4); }
.hero-logo { font-size:2.8rem; line-height:1; filter: drop-shadow(0 0 10px rgba(252, 165, 10, 0.4)); }
.hero h1 { margin:0; font-size:1.75rem; font-weight:700; letter-spacing:-0.02em; color:#f4f4f8; }
.hero p { margin:4px 0 0; color:#8b8d9c; font-size:0.95rem; max-width:70ch; }

.chip { display:inline-block; padding:5px 12px; border-radius:999px; font-size:0.85rem; border:1px solid #23232b;
  background:#0b0b0e; color:#b9bccb; }
.chip.ok { border-color:#1f6f4a; color:#7cf29a; background:#07140d; }
.chip.err { border-color:#7a2a2a; color:#ff8d84; background:#160808; }
.note { color:#8b8d9c; font-size:0.9rem; padding:8px 2px; }

.count-row { display:flex; flex-wrap:wrap; gap:10px; }
.count { display:flex; align-items:baseline; gap:8px; padding:8px 14px; border-radius:10px; background:#0b0b0e;
  border:1px solid #23232b; border-left:3px solid var(--c); color:#b9bccb; }
.count b { font-size:1.5rem; color:#fff; }

.stat-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(120px,1fr)); gap:8px; }
.stat { background:#0b0b0e; border:1px solid #1d1d24; border-radius:10px; padding:8px 12px; }
.stat span { display:block; font-size:0.75rem; color:#8b8d9c; }
.stat b { font-size:1.15rem; color:#fff; font-weight:600; }

.chat { display:flex; flex-direction:column; gap:8px; max-height:460px; overflow-y:auto; padding:4px; }
.bubble { padding:10px 14px; border-radius:12px; white-space:pre-wrap; line-height:1.45; max-width:88%; }
.bubble.q { align-self:flex-end; background:#1a1a22; color:#e9eaf0; }
.bubble.a { align-self:flex-start; background:#0b0b0e; border:1px solid #2a2a33; border-left:3px solid #fca50a; }
.bubble .tag { display:block; font-size:0.72rem; color:#8b8d9c; margin-bottom:2px; }
.bubble.a .tag { margin:6px 0 0; }

button[role="tab"][aria-selected="true"] { color:#fca50a !important; border-color:#fca50a !important; }
.primary-cta { background:linear-gradient(120deg,#932667,#dd513a 55%,#fca50a) !important; color:#fff !important;
  border:none !important; font-weight:600 !important; }
"""

FORCE_DARK_JS = "() => { document.body.classList.add('dark'); }"

HERO_HTML = """
<div class="hero">
  <div class="hero-logo">🔥👁️</div>
  <div>
    <h1>Thermal VLM Studio</h1>
    <p>Find objects in a thermal frame, inspect each one's heat signature, and ask your fine-tuned
    vision-language model about the scene or a single object.</p>
  </div>
</div>
"""

THEME_TOKENS = dict(
    body_background_fill="#000000", background_fill_primary="#0b0b0e", background_fill_secondary="#08080a",
    block_background_fill="#0b0b0e", block_border_color="#1d1d24", border_color_primary="#23232b",
    body_text_color="#e9eaf0", body_text_color_subdued="#8b8d9c", input_background_fill="#060608",
    table_even_background_fill="#0b0b0e", table_odd_background_fill="#101015",
    button_secondary_background_fill="#15151b", button_secondary_text_color="#e9eaf0",
    block_label_background_fill="#0b0b0e", block_label_text_color="#8b8d9c",
)


def guarded(fn):
    """Turn UserFacingError into a Gradio toast."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except UserFacingError as e:
            raise gr.Error(str(e))
    return wrapper


# ============================================================================
# Gradio UI
# ============================================================================
def build_ui():
    theme = gr.themes.Base(primary_hue=gr.themes.colors.orange, neutral_hue=gr.themes.colors.slate,
                           radius_size=gr.themes.sizes.radius_md)
    for key, val in THEME_TOKENS.items():          # skip tokens this Gradio version doesn't know
        for k in (key, key + "_dark"):
            try:
                theme = theme.set(**{k: val})
            except TypeError:
                pass

    style = dict(theme=theme, css=CSS, js=FORCE_DARK_JS)
    ctor_takes_style = "css" in inspect.signature(gr.Blocks.__init__).parameters
    launch_kwargs = {} if ctor_takes_style else style   # Gradio >= 6 takes them in launch()

    with gr.Blocks(title=APP_TITLE, **(style if ctor_takes_style else {})) as demo:
        dets_state = gr.State([])
        chat_state = gr.State([])
        gr.HTML(HERO_HTML)

        # ---------------------------------------------------------------- settings
        with gr.Accordion("Models and display settings", open=True):
            with gr.Row():
                with gr.Column():
                    model_dd = gr.Dropdown(AVAILABLE_MODELS, value=AVAILABLE_MODELS[0], allow_custom_value=True,
                                           label="VLM checkpoint")
                    load_btn = gr.Button("Load model", variant="secondary")
                    model_status = gr.HTML(chip("idle", "No model loaded"))
                with gr.Column():
                    backend_rd = gr.Radio(BACKENDS, value=BACKENDS[0], label="Object finder")
                    weights_tb = gr.Textbox(DEFAULT_YOLO_WEIGHTS, label="YOLO weights (.pt)")
                    classes_tb = gr.Textbox(GROUNDING_CLASSES, label="Classes for VLM grounding")
                    with gr.Row():
                        conf_sl = gr.Slider(0.05, 0.95, value=0.40, step=0.05, label="Confidence")
                        iou_sl = gr.Slider(0.1, 0.9, value=0.50, step=0.05, label="NMS IoU")
                with gr.Column():
                    polarity_rd = gr.Radio(["White-hot", "Black-hot"], value="White-hot", label="Camera polarity")
                    cmap_dd = gr.Dropdown(CMAPS, value="inferno", label="Heatmap colours")
                    alpha_sl = gr.Slider(0.2, 1.0, value=0.85, step=0.05, label="Heatmap opacity")
                    with gr.Row():
                        stretch_cb = gr.Checkbox(True, label="Stretch contrast")
                        boxes_cb = gr.Checkbox(True, label="Boxes on heatmap")
                    with gr.Row():
                        tmin_num = gr.Number(None, label="Scene min (deg C)")
                        tmax_num = gr.Number(None, label="Scene max (deg C)")

        # ---------------------------------------------------------------- main images
        with gr.Row(equal_height=True):
            # Gradio only allows streaming=True when sources is exclusively ["webcam"] -- it can't
            # be combined with "upload"/"clipboard" on the same component (raises ValueError at
            # startup if you try). So this box stays a snapshot: open "Webcam" here and click its
            # capture button for a one-off photo. The actual live, no-click-needed feed is the
            # dedicated "Live camera" tab below (a webcam-only streaming component); "Find
            # objects" automatically falls back to whatever that tab is currently showing when
            # this box is empty, so you don't have to manually move a frame over first.
            image_in = gr.Image(type="pil", label="Thermal image (upload, paste, or webcam snapshot)", height=420,
                                sources=["upload", "webcam", "clipboard"])
            image_out = gr.Image(label="Detections (click a box to inspect it)", height=420)
        with gr.Row():
            find_btn = gr.Button("Find objects", variant="primary", elem_classes="primary-cta")
            run_status = gr.HTML(chip("idle", "Waiting for an image"))
        counts_out = gr.HTML(counts_html([]))

        # ---------------------------------------------------------------- tabs
        with gr.Tabs():
            with gr.Tab("Objects"):
                sel_dd = gr.Dropdown([], value=None, label="Selected object", interactive=True)
                table_out = gr.Dataframe(pd.DataFrame(columns=TABLE_COLS), interactive=False, wrap=True)
                with gr.Row():
                    export_btn = gr.Button("Export detections (CSV)", variant="secondary")
                    export_file = gr.File(label="CSV", interactive=False)

            with gr.Tab("Object inspector"):
                obj_stats = gr.HTML(EMPTY_HINT)
                with gr.Row():
                    crop_out = gr.Image(label="Crop", interactive=False)
                    obj_heat = gr.Image(label="Object heatmap", interactive=False)
                    obj_hist = gr.Image(label="Object histogram", interactive=False)

            with gr.Tab("Scene thermal"):
                scene_stats = gr.HTML(EMPTY_HINT)
                with gr.Row():
                    scene_heat = gr.Image(label="Scene heatmap", interactive=False)
                    scene_hist = gr.Image(label="Scene histogram", interactive=False)

            with gr.Tab("Ask the model"):
                with gr.Row():
                    with gr.Column(scale=2):
                        scope_rd = gr.Radio(["Whole scene", "Selected object"], value="Whole scene",
                                            label="Ask about")
                        question_tb = gr.Textbox(label="Question", lines=2,
                                                 placeholder="How many people are visible in this thermal image?")
                        with gr.Row():
                            ask_btn = gr.Button("Ask", variant="primary", elem_classes="primary-cta")
                            clear_btn = gr.Button("Clear history", variant="secondary")
                        gr.Markdown("Presets")
                        preset_btns = [gr.Button(p, size="sm", variant="secondary") for p in PRESET_PROMPTS]
                        with gr.Accordion("Generation settings", open=False):
                            greedy_cb = gr.Checkbox(True, label="Deterministic (best for counting)")
                            temp_sl = gr.Slider(0.1, 1.5, value=0.3, step=0.05, label="Temperature (sampling only)")
                            tokens_sl = gr.Slider(16, 512, value=128, step=16, label="Max new tokens")
                            hint_cb = gr.Checkbox(True, label="Prepend detector counts and bounding boxes to "
                                                              "whole-scene questions the model has to answer itself "
                                                              "(counting/presence/JSON questions always use the "
                                                              "detections directly and ignore this)")
                    with gr.Column(scale=3):
                        chat_out = gr.HTML(chat_html([]))

            with gr.Tab("Batch folder"):
                gr.Markdown("Run detection (optionally YOLO + VLM together) and a scene description over a whole "
                           "folder of thermal images — a quick way to eyeball a dataset or evaluate a checkpoint.")
                with gr.Row():
                    with gr.Column(scale=1):
                        batch_files = gr.File(label="Thermal images folder", file_count="directory")
                        gr.Markdown("If your browser can't upload folders, switch to multi-file select below.")
                        batch_files_multi = gr.File(label="...or select image files", file_count="multiple")
                        batch_backend_rd = gr.Radio(BACKENDS, value=BACKENDS[2], label="Object finder")
                        with gr.Row():
                            batch_caption_cb = gr.Checkbox(True, label="Also generate a scene description")
                            batch_tokens_sl = gr.Slider(16, 256, value=96, step=16, label="Caption max tokens")
                        batch_caption_tb = gr.Textbox(PRESET_PROMPTS[0], label="Scene description prompt")
                        batch_btn = gr.Button("Run batch", variant="primary", elem_classes="primary-cta")
                        batch_status = gr.HTML(chip("idle", "No batch run yet"))
                    with gr.Column(scale=2):
                        batch_gallery = gr.Gallery(label="Annotated images", columns=3, height=420,
                                                   object_fit="contain")
                        batch_table = gr.Dataframe(pd.DataFrame(columns=BATCH_COLS), interactive=False, wrap=True)
                        with gr.Row():
                            batch_export_btn = gr.Button("Export results (CSV)", variant="secondary")
                            batch_export_file = gr.File(label="CSV", interactive=False)

            with gr.Tab("Live camera"):
                gr.Markdown("Continuous webcam feed with automatic YOLO detection (fast enough to run on every "
                           "frame). The VLM is too slow for real time, so questions/captions aren't run live — "
                           "click **Use this frame** to send the current frame to the main panel above and use "
                           "the full toolset (heatmaps, Ask the model, Ensemble) on that still.")
                with gr.Row():
                    live_feed = gr.Image(sources=["webcam"], streaming=True, type="pil", label="Live feed",
                                        height=380)
                    live_annotated = gr.Image(label="Live detections", height=380, interactive=False)
                with gr.Row():
                    freeze_btn = gr.Button("Use this frame", variant="primary", elem_classes="primary-cta")
                    live_status = gr.HTML(chip("idle", "Waiting for the camera"))
                live_counts = gr.HTML(counts_html([]))

        # ---------------------------------------------------------------- wiring
        batch_state = gr.State([])
        view_in = [image_in, dets_state, sel_dd, cmap_dd, alpha_sl, stretch_cb, polarity_rd, tmin_num, tmax_num,
                   boxes_cb]
        view_out = [image_out, table_out, scene_heat, scene_hist, scene_stats, crop_out, obj_heat, obj_hist,
                    obj_stats]
        refresh = dict(fn=refresh_views, inputs=view_in, outputs=view_out, show_progress="hidden")

        def on_load_model(path):
            try:
                return chip("ok", load_model(path))
            except UserFacingError as e:
                return chip("err", str(e))
            except Exception as e:  # noqa: BLE001 - show any loader failure in the chip
                return chip("err", f"Could not load '{path}': {e}")

        load_btn.click(on_load_model, [model_dd], [model_status])

        def on_new_image(img):
            msg = chip("idle", "Image ready. Click Find objects") if img is not None else chip("idle",
                                                                                              "Waiting for an image")
            return [], counts_html([]), gr.update(choices=[], value=None), msg

        # .input() fires only on a direct user action (upload, webcam capture, paste) -- unlike
        # .change(), it does NOT fire when another handler sets image_in's value in code. That
        # matters because find_btn and freeze_btn both do that below; if this were bound to
        # .change() instead, setting image_in programmatically would race against (and could
        # wipe) the detections those handlers just computed.
        image_in.input(on_new_image, [image_in], [dets_state, counts_out, sel_dd, run_status]) \
            .then(**refresh)

        @guarded
        def on_find(img, backend, weights, conf, iou, classes):
            dets, secs = run_detection(img, backend, weights, conf, iou, classes)
            names = [d.name for d in dets]
            status = chip("ok", f"{len(dets)} objects in {secs}s ({backend.split(' (')[0]})")
            return dets, counts_html(dets), gr.update(choices=names, value=names[0] if names else None), status

        def ensure_image(static_img, live_img):
            """If the main panel has no image yet, fall back to whatever the live camera is
            currently showing, so 'Find objects' works directly off an open live feed without
            first requiring a manual 'Use this frame' click. A no-op once a static image (or a
            frozen frame) is already in place."""
            return static_img if static_img is not None else live_img

        find_btn.click(ensure_image, [image_in, live_feed], [image_in]) \
            .then(on_find, [image_in, backend_rd, weights_tb, conf_sl, iou_sl, classes_tb],
                 [dets_state, counts_out, sel_dd, run_status]) \
            .then(**refresh)

        # selection: dropdown, click on the image, row in the table
        sel_dd.change(**refresh)

        def on_image_click(dets, evt):
            try:
                x, y = evt.index[0], evt.index[1]
            except (TypeError, IndexError):
                return gr.update()
            hits = [d for d in dets if d.box[0] <= x <= d.box[2] and d.box[1] <= y <= d.box[3]]
            if not hits:
                return gr.update()
            best = min(hits, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))  # innermost box
            return gr.update(value=best.name)

        image_out.select(on_image_click, [dets_state], [sel_dd])

        def on_table_click(dets, evt):
            try:
                row_value = getattr(evt, "row_value", None)
                det_id = int(row_value[0]) if row_value else dets[evt.index[0]].id
                return gr.update(value=find_det(dets, det_id).name)
            except (TypeError, IndexError, AttributeError, ValueError):
                return gr.update()

        table_out.select(on_table_click, [dets_state], [sel_dd])

        for ctl in (cmap_dd, polarity_rd, stretch_cb, boxes_cb, tmin_num, tmax_num):
            ctl.change(**refresh)
        alpha_sl.release(**refresh)

        # Q&A
        @guarded
        def on_ask(img, dets, sel_label, question, scope, hint, greedy, temp, max_tokens, history):
            answer, tag, secs = ask_vlm(img, dets, sel_label, question, scope, hint, greedy, temp, max_tokens)
            history = (history or []) + [(question.strip(), answer, tag, secs)]
            return history, chat_html(history), ""

        ask_in = [image_in, dets_state, sel_dd, question_tb, scope_rd, hint_cb, greedy_cb, temp_sl, tokens_sl,
                  chat_state]
        ask_out = [chat_state, chat_out, question_tb]
        ask_btn.click(on_ask, ask_in, ask_out)
        question_tb.submit(on_ask, ask_in, ask_out)
        clear_btn.click(lambda: ([], chat_html([])), None, [chat_state, chat_out])
        for btn, prompt in zip(preset_btns, PRESET_PROMPTS):
            btn.click(lambda p=prompt: p, None, [question_tb])

        export_btn.click(guarded(export_csv), [dets_state], [export_file])

        # Batch folder
        @guarded
        def on_batch(folder_files, multi_files, backend, weights, conf, iou, classes, do_caption, caption_prompt,
                    tokens, progress=gr.Progress()):
            paths = (folder_files or []) + (multi_files or [])
            rows, gallery, errors = run_batch(paths, backend, weights, conf, iou, classes, do_caption,
                                              caption_prompt, tokens, progress=progress)
            n_err = len(errors)
            msg = f"{len(rows)} images processed" + (f", {n_err} failed" if n_err else "")
            status = chip("ok" if not n_err else "err", msg + (f": {errors[0]}" if n_err else ""))
            return rows, gallery, batch_rows_to_df(rows), status

        batch_btn.click(on_batch,
                        [batch_files, batch_files_multi, batch_backend_rd, weights_tb, conf_sl, iou_sl, classes_tb,
                         batch_caption_cb, batch_caption_tb, batch_tokens_sl],
                        [batch_state, batch_gallery, batch_table, batch_status])
        batch_export_btn.click(guarded(export_batch_csv), [batch_state], [batch_export_file])

        # Live camera
        _live_throttle = {"t": 0.0}

        def on_live_frame(frame, weights, conf, iou):
            if frame is None:
                return gr.update(), gr.update(), chip("idle", "Waiting for the camera")
            now = time.time()
            if now - _live_throttle["t"] < 0.4:  # cap at ~2.5 fps so YOLO keeps up with the stream
                return gr.update(), gr.update(), gr.update()
            _live_throttle["t"] = now
            try:
                annotated, dets = live_detect_frame(frame, weights, conf, iou)
                return annotated, counts_html(dets), chip("ok", f"{len(dets)} objects live")
            except UserFacingError as e:
                return gr.update(), gr.update(), chip("err", str(e))
            except Exception as e:  # noqa: BLE001 - a stream must keep running past a bad frame
                return gr.update(), gr.update(), chip("err", f"Live detection failed: {e}")

        live_feed.stream(on_live_frame, [live_feed, weights_tb, conf_sl, iou_sl],
                         [live_annotated, live_counts, live_status], show_progress="hidden")

        @guarded
        def on_freeze(frame):
            if frame is None:
                raise UserFacingError("No live frame yet. Open the camera and wait for a frame.")
            return frame

        # image_in's own reset-detections wiring is bound to .input(), which does NOT fire for
        # this programmatic update (see the comment above that binding), so the reset + refresh
        # it would otherwise get from a real upload is chained explicitly here instead.
        freeze_btn.click(on_freeze, [live_feed], [image_in]) \
            .then(on_new_image, [image_in], [dets_state, counts_out, sel_dd, run_status]) \
            .then(**refresh)

    demo.queue()
    return demo, launch_kwargs


def main():
    demo, launch_kwargs = build_ui()
    demo.launch(server_name=os.environ.get("STUDIO_HOST", "127.0.0.1"), server_port=int(os.environ.get("STUDIO_PORT", "7860")), share=False, **launch_kwargs)


if __name__ == "__main__":
    main()