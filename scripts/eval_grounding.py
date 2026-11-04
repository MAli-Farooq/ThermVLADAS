"""Evaluate the dual (detector + VLM) pipeline of Thermal VLM Studio on the unseen LYNRED test set.

Uses the app's own functions (detect_yolo, parse_grounding, iou_suppress_dets, direct_count_answer) so the
numbers describe exactly what the app does. Two parts:

1. Detection quality vs LYNRED human boxes (person, car, bicycle) at IoU 0.5:
   precision / recall / F1 at the app's default confidence (0.40), and AP50 for YOLO.
2. Detector-grounded answering on the SAME count / presence questions as the VLM eval notebooks
   (eval_sets/eval_set-test.csv). As in the app, a question is answered from the detections when
   direct_count_answer() returns an answer; otherwise it falls back to the VLM's cached answer
   ("hybrid", one row per fine-tuned VLM). A "detector only" row counts the fall-backs as 0 / "No".

    CUDA_VISIBLE_DEVICES="" python eval_grounding.py                 # YOLO only (CPU)
    python eval_grounding.py --vlm QWEN/Thermal-lora_Qwen-7B-2026    # + VLM grounding and Ensemble (GPU)

Outputs go to eval_test/grounding/ and paper/tables/grounding_test.{csv,tex}.
"""
from tv_paths import THERMVLADAS_ROOT, DATASETS_ROOT, YOLO_WEIGHTS  # noqa: E402  (edit paths via env vars, see README)
import argparse
import collections
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = THERMVLADAS_ROOT
LYNRED = DATASETS_ROOT + "/LYNRED/LYNRED_multimodal_detection_V1/detection_dataset"
TEST_ROOT = os.path.join(LYNRED, "lynred_unseen_test_seq12_14")
OUT = os.path.join(ROOT, "eval_test", "grounding")
YOLO_WEIGHTS = os.path.join(ROOT, "flir_yolov8n_finetuned.pt")
CONF, NMS_IOU = 0.40, 0.50                    # Thermal VLM Studio defaults
DET_CLASSES = ["person", "car", "bike"]        # app label for bicycle is "bike" (LABEL_ALIASES)
FAMILIES = {"Gemma-3-4B": "GEMMA", "Qwen3-VL-4B": "QWEN-4B", "Qwen2.5-VL-7B": "QWEN",
            "Llama-3.2-11B-Vision": "LLAMA", "Pixtral-12B": "PIXTRAL"}

sys.path.insert(0, ROOT)
import thermal_vlm_studio as app  # noqa: E402  (single source of truth for detection + answering)


# ---------------------------------------------------------------- ground truth
def load_gt(files):
    """Human boxes (xyxy, 640x480 non-aligned IR frame) per file and class; crowd person boxes are kept separately."""
    with open(os.path.join(LYNRED, "metadata", "ir_test.json")) as f:
        j = json.load(f)
    cats = {c["id"]: c["name"] for c in j["categories"]}
    id2f = {im["id"]: im["file_name"] for im in j["images"] if im["file_name"] in files}
    gt = {f: collections.defaultdict(list) for f in files}
    crowd = {f: [] for f in files}
    for a in j["annotations"]:                      # non-aligned boxes: the 640x480 frames are infrared/, not infrared_aligned/
        f = id2f.get(a["image_id"])
        if f is None:
            continue
        x, y, w, h = a["bbox"]
        box = [x, y, x + w, y + h]
        name = app.normalize_label(cats[a["category_id"]])
        if name == "person" and a.get("attributes", {}).get("special") == "True":
            crowd[f].append(box)
        else:
            gt[f][name].append(box)
    return gt, crowd


# ---------------------------------------------------------------- detection metrics
def match(dets, gts, ignore=(), thr=0.5):
    """Greedy matching by confidence. dets: [(conf, box)]. Returns list of (conf, is_tp) and #gt.
    Detections overlapping an ignore (crowd) region are dropped instead of counted as false positives."""
    used, out = set(), []
    for conf, box in sorted(dets, key=lambda d: -(d[0] if d[0] is not None else 0.5)):
        best, bi = 0.0, -1
        for i, g in enumerate(gts):
            if i not in used:
                iou = app.calculate_iou(box, g)
                if iou > best:
                    best, bi = iou, i
        if best >= thr:
            used.add(bi)
            out.append((conf, True))
        elif any(app.calculate_iou(box, g) >= thr for g in ignore):
            continue
        else:
            out.append((conf, False))
    return out, len(gts)


def prf(matches, n_gt):
    tp = sum(t for _, t in matches)
    p = tp / len(matches) if matches else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def ap50(matches, n_gt):
    """VOC-style all-point interpolated AP at IoU 0.5."""
    if not matches or not n_gt:
        return 0.0
    m = sorted(matches, key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in m])
    fp = np.cumsum([not t for _, t in m])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def detection_table(name, dets_by_file, gt, crowd, with_ap=False):
    rows = []
    for cls in DET_CLASSES:
        allm, n = [], 0
        for f, dets in dets_by_file.items():
            d = [(c, b) for lbl, c, b in dets if lbl == cls]
            m, k = match(d, gt[f][cls], crowd[f] if cls == "person" else ())
            allm += m
            n += k
        p, r, f1 = prf([x for x in allm if x[0] is None or x[0] >= CONF], n)
        row = {"Method": name, "Class": cls, "GT boxes": n, "Precision": 100 * p, "Recall": 100 * r, "F1": 100 * f1}
        if with_ap:
            row["AP50"] = 100 * ap50(allm, n)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- answering
def det_objects(raw):
    return app.number_dets(raw)


def answer_rows(name, dets_by_file, es, parse_count, parse_yesno, vlm_preds=None):
    """Score detector-grounded answers on the eval questions. vlm_preds: {qid: text} fallback, or None."""
    rec = []
    for r in es.itertuples():
        dets = det_objects(dets_by_file[os.path.basename(r.image)])
        direct = app.direct_count_answer(r.question, dets)
        source = "detector"
        if direct is None:
            if vlm_preds is not None:
                direct, source = vlm_preds[r.qid], "vlm"
            else:                                          # detector only: nothing of that class -> 0 / No
                direct, source = ("There are 0 objects." if r.task == "count" else "No."), "detector-empty"
        pred = parse_count(direct) if r.task == "count" else parse_yesno(direct)
        rec.append({"method": name, "qid": r.qid, "task": r.task, "object": r.object, "gt": int(r.gt),
                    "answer": direct, "source": source, "correct": pred is not None and int(pred) == int(r.gt),
                    "abs_err": abs(int(pred) - int(r.gt)) if (r.task == "count" and pred is not None) else np.nan})
    return rec


def load_parsers():
    import paper_analysis
    return paper_analysis.load_parsers()


# ---------------------------------------------------------------- VLM grounding (optional, GPU)
def vlm_grounding(files, vlm_path, cache):
    if os.path.exists(cache):
        with open(cache) as f:
            raw = json.load(f)
        print("loaded cached VLM grounding:", cache)
    else:
        app.load_model(vlm_path)                         # same loader as the app (4-bit)
        raw = {}
        for i, f in enumerate(files):
            img = Image.open(os.path.join(TEST_ROOT, f)).convert("RGB")
            text, size = app.vlm_generate(img, (f"Locate every {app.GROUNDING_CLASSES} in this thermal image and output the "
                                                 'bounding box of each one in JSON: [{"bbox_2d": [x1, y1, x2, y2], "label": "<class>"}]'),
                                          max_new_tokens=512)
            raw[f] = {"text": text, "model_size": size, "img_size": img.size}
            if i % 25 == 0:
                print(f"  grounding {i}/{len(files)}")
        with open(cache, "w") as fh:
            json.dump(raw, fh)
    return {f: app.parse_grounding(v["text"], tuple(v["img_size"]), tuple(v["model_size"]) if v["model_size"] else None, raw=True)
            for f, v in raw.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", default=None, help="VLM checkpoint for grounding + ensemble (Qwen2.5-VL recommended)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    meta = pd.read_csv(os.path.join(TEST_ROOT, "captions.csv"))
    files = list(meta.file_name)
    gt, crowd = load_gt(set(files))
    es = pd.read_csv(os.path.join(ROOT, "eval_sets", "eval_set-test.csv"), keep_default_na=False)
    es = es[es.task.isin(["count", "presence"])]
    parse_count, parse_yesno = load_parsers()

    # ---- YOLO (cached)
    ycache = os.path.join(OUT, "yolo_raw_conf0.001.json")
    if os.path.exists(ycache):
        with open(ycache) as f:
            yolo_all = {k: [(l, c, b) for l, c, b in v] for k, v in json.load(f).items()}
    else:
        yolo_all = {}
        for i, f in enumerate(files):
            img = Image.open(os.path.join(TEST_ROOT, f))
            yolo_all[f] = [(l, c, [float(v) for v in b]) for l, c, b in app.detect_yolo(img, YOLO_WEIGHTS, 0.001, NMS_IOU, raw=True)]
        with open(ycache, "w") as fh:
            json.dump(yolo_all, fh)
    yolo = {f: [d for d in v if d[1] >= CONF] for f, v in yolo_all.items()}     # app default threshold

    det_rows = detection_table("YOLOv8n (FLIR-ft)", yolo_all, gt, crowd, with_ap=True)
    methods = {"YOLO": yolo}
    if args.vlm:
        tag = os.path.basename(args.vlm.rstrip("/"))
        vlm = vlm_grounding(files, args.vlm, os.path.join(OUT, f"vlm_grounding_{tag}.json"))
        det_rows += detection_table(f"VLM grounding ({tag})", vlm, gt, crowd)
        ens = {f: [(d.label, d.conf, list(d.box)) for d in app.iou_suppress_dets(yolo[f] + vlm[f], iou_thresh=NMS_IOU)]
               for f in files}
        det_rows += detection_table(f"Ensemble YOLO + {tag}", ens, gt, crowd)
        methods.update({f"VLM grounding ({tag})": vlm, f"Ensemble (YOLO + {tag})": ens})

    # ---- answering on the shared questions
    recs = []
    for mname, dets in methods.items():
        recs += answer_rows(f"{mname}, detector only", dets, es, parse_count, parse_yesno)
        for fam, folder in FAMILIES.items():
            pf = os.path.join(ROOT, folder, "eval-base-lora-qlora-test", "qlora", "predictions.csv")
            if os.path.exists(pf):
                preds = pd.read_csv(pf, keep_default_na=False).set_index("qid")["pred_raw"].to_dict()
                recs += answer_rows(f"{mname} + {fam} QLoRA fallback", dets, es, parse_count, parse_yesno, preds)
    res = pd.DataFrame(recs)
    res.to_csv(os.path.join(OUT, "answers.csv"), index=False)
    cond = meta.set_index("file_name")["time_of_day"]
    res["condition"] = res.qid.map(es.set_index("qid").image.map(os.path.basename).map(cond))

    def agg(g):
        c = g[g.task == "count"]
        return pd.Series({"Top-1 (%)": 100 * g.correct.mean(), "Count acc (%)": 100 * c.correct.mean(),
                          "Count MAE": c.abs_err.mean(), "Presence acc (%)": 100 * g[g.task == "presence"].correct.mean(),
                          "Day (%)": 100 * g[g.condition == "day"].correct.mean(),
                          "Night (%)": 100 * g[g.condition == "night"].correct.mean(),
                          "From detector (%)": 100 * (g.source != "vlm").mean(), "n": len(g)})
    table = res.groupby("method", sort=False).apply(agg)
    dt = pd.DataFrame(det_rows)

    tdir = os.path.join(ROOT, "paper", "tables")
    os.makedirs(tdir, exist_ok=True)
    table.round(2).to_csv(os.path.join(tdir, "grounded_answering_test.csv"))
    dt.round(2).to_csv(os.path.join(tdir, "detection_test.csv"), index=False)
    with open(os.path.join(tdir, "grounded_answering_test.tex"), "w") as f:
        f.write(table.drop(columns="n").to_latex(float_format="%.1f", escape=True,
                caption="Detector-grounded answering on the unseen test set (same count/presence questions as "
                        "Table~\\ref{tab:main_test}). Questions whose class is not detected fall back to the VLM.",
                label="tab:grounded_test"))
    with open(os.path.join(tdir, "detection_test.tex"), "w") as f:
        f.write(dt.to_latex(index=False, float_format="%.1f", escape=True,
                caption=f"Detection quality against LYNRED human boxes on the unseen test set (IoU 0.5; "
                        f"precision/recall/F1 at confidence {CONF}).", label="tab:detection_test"))
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(dt.round(1).to_string(index=False))
        print()
        print(table.round(1).to_string())


if __name__ == "__main__":
    main()
