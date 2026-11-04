"""Analysis of the ensemble testing (each QLoRA VLM grounds itself; boxes fused with YOLO; same VLM answers the
fall-back questions). Called by `python eval_ensemble.py --analyze` (CPU only). Families whose grounding run is
not complete yet are reported as pending.

Box coordinates are parsed exactly as in Thermal VLM Studio ("app"). Qwen3-VL emits coordinates on a 0-1000
grid, which the app rescales as Qwen2.5-VL pixel coordinates; the "corrected" variant rescales them by
image size / 1000. For the other models both variants are identical.

Outputs (final-test-results/ensemble_testing/):
    grounding_stats.{csv,tex}     box-output rate, boxes per frame, latency per VLM
    detection.{csv,tex}           P / R / F1 at IoU 0.5 vs human boxes: YOLO, VLM grounding, ensemble
    answering.{csv,tex}           Top-1 / count / presence / day-night for the 7 systems per VLM
    mcnemar.{csv,tex}             paired tests (Holm)
    answers.csv                   every question x system
    ensemble_report.txt           plain-text record
    visual/                       60-frame gallery (same frames as visual_vqa) + index.html
"""
import datetime
import json
import os

import numpy as np
import pandas as pd

import eval_grounding as eg
import paper_analysis as pa

app = eg.app
ROOT = eg.ROOT
CACHE = os.path.join(ROOT, "eval_test", "grounding")
OUT = os.path.join(ROOT, "final-test-results", "ensemble_testing")
FAMILIES = ["Gemma-3-4B", "Qwen3-VL-4B", "Qwen2.5-VL-7B", "Llama-3.2-11B-Vision", "Pixtral-12B"]
FOLDERS = pa.FAMILIES
NORM1000 = {"Qwen3-VL-4B"}                                    # documented 0-1000 relative coordinates
CLASSES = ["person", "car"]
N_FRAMES = 311


def parse_boxes(fam, entry, variant):
    W, H = entry["img_size"]
    if variant == "corrected" and fam in NORM1000:
        raw = app.parse_grounding(entry["text"], (W, H), (1000, 1000), raw=True)   # x * W/1000, y * H/1000
    else:
        ms = tuple(entry["model_size"]) if entry["model_size"] else None
        raw = app.parse_grounding(entry["text"], (W, H), ms, raw=True)
    return [(l, c, [float(v) for v in b]) for l, c, b in raw]


def output_kind(text, n_boxes):
    if n_boxes:
        return "boxes"
    return "count sentence" if text.strip().startswith("There") else "other / unparsable"


def to_raw(dets):
    return [(d.label, d.conf, [float(v) for v in d.box]) for d in dets]


def summarize(g):
    c = g[g.task == "count"]
    return pd.Series({"Top-1 (%)": 100 * g.correct.mean(), "Count acc (%)": 100 * c.correct.mean(),
                      "Count MAE": c.abs_err.mean(), "Presence (%)": 100 * g[g.task == "presence"].correct.mean(),
                      "Day (%)": 100 * g[g.condition == "day"].correct.mean(),
                      "Night (%)": 100 * g[g.condition == "night"].correct.mean(),
                      "From detections (%)": 100 * (g.source != "vlm").mean()})


def main():
    os.makedirs(OUT, exist_ok=True)
    eg.DET_CLASSES = CLASSES                                   # VLM grounding is prompted for person, car, pole
    meta = pd.read_csv(os.path.join(eg.TEST_ROOT, "captions.csv"))
    files = list(meta.file_name)
    cond = meta.set_index("file_name")["time_of_day"]
    gt, crowd = eg.load_gt(set(files))
    es = pd.read_csv(os.path.join(ROOT, "eval_sets", "eval_set-test.csv"), keep_default_na=False)
    es = es[es.task.isin(["count", "presence"])]
    qcond = es.set_index("qid").image.map(os.path.basename).map(cond)
    pc, py = pa.load_parsers()

    with open(os.path.join(CACHE, "yolo_raw_conf0.001.json")) as f:
        yolo = {k: [(l, c, b) for l, c, b in v if c >= eg.CONF] for k, v in json.load(f).items()}
    empty = {f: [] for f in files}

    status, gstats, det_rows, ans, groundings = [], [], [], [], {}
    det_rows += eg.detection_table("YOLOv8n (FLIR-ft)", yolo, gt, crowd)
    yolo_only = pd.DataFrame(eg.answer_rows("YOLO only", yolo, es, pc, py))

    for fam in FAMILIES:
        path = os.path.join(CACHE, f"ground_{fam}.json")
        g = json.load(open(path)) if os.path.exists(path) else {}
        if len(g) < N_FRAMES:
            status.append(f"{fam:22} PENDING ({len(g)}/{N_FRAMES} frames grounded)")
            continue
        status.append(f"{fam:22} done ({datetime.datetime.fromtimestamp(os.path.getmtime(path)):%Y-%m-%d %H:%M})")
        preds = pd.read_csv(os.path.join(ROOT, FOLDERS[fam], "eval-base-lora-qlora-test", "qlora", "predictions.csv"),
                            keep_default_na=False).set_index("qid")["pred_raw"].to_dict()
        variants = ["app", "corrected"] if fam in NORM1000 else ["app"]
        for var in variants:
            tag = fam if var == "app" else f"{fam} (corrected coords)"
            vlm = {f: parse_boxes(fam, g[f], var) for f in files}
            groundings[tag] = (vlm, g)
            ens = {f: to_raw(app.iou_suppress_dets(yolo[f] + vlm[f], iou_thresh=eg.NMS_IOU)) for f in files}
            nb = [len(vlm[f]) for f in files]
            kinds = pd.Series([output_kind(g[f]["text"], n) for f, n in zip(files, nb)]).value_counts()
            gstats.append({"VLM (QLoRA)": tag, "Frames with boxes (%)": 100 * np.mean([n > 0 for n in nb]),
                           "Count-sentence answers (%)": 100 * kinds.get("count sentence", 0) / N_FRAMES,
                           "Other / unparsable (%)": 100 * kinds.get("other / unparsable", 0) / N_FRAMES,
                           "Boxes per frame": np.mean(nb), "Boxes per frame (when any)": np.mean([n for n in nb if n]) if any(nb) else 0,
                           "Median grounding latency (s)": float(np.median([g[f]["latency_s"] for f in files]))})
            det_rows += eg.detection_table(f"{tag}: VLM grounding", vlm, gt, crowd)
            det_rows += eg.detection_table(f"{tag}: Ensemble (YOLO + VLM)", ens, gt, crowd)
            systems = {"VLM only": (empty, preds), "YOLO only": (yolo, None), "VLM boxes only": (vlm, None),
                       "VLM boxes + VLM fallback": (vlm, preds), "YOLO + VLM fallback": (yolo, preds),
                       "Ensemble only": (ens, None), "Ensemble + VLM fallback": (ens, preds)}
            if var == "corrected":                         # only the box-dependent systems change
                systems = {k: v for k, v in systems.items() if k.startswith(("VLM boxes", "Ensemble"))}
            for sname, (dets, fb) in systems.items():
                r = pd.DataFrame(eg.answer_rows(sname, dets, es, pc, py, fb))
                r["vlm"], r["system"] = tag, sname
                ans.append(r)

    if not ans:
        print("\n".join(status))
        return
    A = pd.concat(ans, ignore_index=True)
    A["condition"] = A.qid.map(qcond)
    A.to_csv(os.path.join(OUT, "answers.csv"), index=False)
    order = ["VLM only", "YOLO only", "VLM boxes only", "VLM boxes + VLM fallback", "YOLO + VLM fallback",
             "Ensemble only", "Ensemble + VLM fallback"]
    table = A.groupby(["vlm", "system"], sort=False).apply(summarize)
    table = table.reindex(pd.MultiIndex.from_tuples([(v, s) for v in A.vlm.unique() for s in order if (v, s) in table.index]))
    table.index.names = ["VLM (QLoRA)", "System"]

    # ---- paired tests: does the ensemble add anything?
    tests = []
    def corr(v, s):
        return A[(A.vlm == v) & (A.system == s)].set_index("qid").correct.astype(bool)
    for v in A.vlm.unique():
        base_v = v.replace(" (corrected coords)", "")
        pairs = [("Ensemble + VLM fallback", "YOLO + VLM fallback"), ("Ensemble + VLM fallback", "VLM only"),
                 ("Ensemble + VLM fallback", "YOLO only"), ("VLM boxes + VLM fallback", "VLM only"),
                 ("Ensemble only", "YOLO only")]
        for a, b in pairs:
            ca = corr(v, a)
            cb = corr(v, b) if (A[(A.vlm == v) & (A.system == b)].size) else corr(base_v, b)
            a_only, b_only, p = pa.mcnemar(ca, cb.reindex(ca.index))
            tests.append({"VLM (QLoRA)": v, "A": a, "B": b, "Acc A (%)": 100 * ca.mean(), "Acc B (%)": 100 * cb.mean(),
                          "Only A correct": a_only, "Only B correct": b_only, "p": p})
    mt = pd.DataFrame(tests)
    mt["p (Holm)"] = pa.holm(mt.p.values)

    gs, dt = pd.DataFrame(gstats).set_index("VLM (QLoRA)"), pd.DataFrame(det_rows)
    fmt_p = lambda v: f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"
    for name, df, kw in [("grounding_stats", gs, {}), ("detection", dt, {"index": False}),
                         ("answering", table, {}), ("mcnemar", mt, {"index": False})]:
        df.round(4).to_csv(os.path.join(OUT, f"{name}.csv"), index=kw.get("index", True))
    caps = {"grounding_stats": "Grounding behaviour of the QLoRA VLMs on the unseen test set (app prompt, 311 frames).",
            "detection": "Detection vs LYNRED human boxes (IoU 0.5; P/R/F1 at YOLO conf 0.40; VLM boxes have no score).",
            "answering": "Answering the 1{,}188 unseen-test questions with each VLM's own grounding and fallback.",
            "mcnemar": "Exact McNemar tests on paired answers (Holm over all tests)."}
    with open(os.path.join(OUT, "grounding_stats.tex"), "w") as f:
        f.write(gs.to_latex(float_format="%.1f", escape=True, caption=caps["grounding_stats"], label="tab:grounding_stats"))
    with open(os.path.join(OUT, "detection.tex"), "w") as f:
        f.write(dt.to_latex(index=False, float_format="%.1f", escape=True, caption=caps["detection"], label="tab:ens_detection"))
    with open(os.path.join(OUT, "answering.tex"), "w") as f:
        f.write(table.to_latex(float_format="%.1f", escape=True, multirow=True, caption=caps["answering"], label="tab:ens_answering"))
    with open(os.path.join(OUT, "mcnemar.tex"), "w") as f:
        f.write(mt.assign(p=mt.p.map(fmt_p), **{"p (Holm)": mt["p (Holm)"].map(fmt_p)}).to_latex(
            index=False, float_format="%.1f", escape=True, caption=caps["mcnemar"], label="tab:ens_mcnemar"))

    with pd.option_context("display.width", 260, "display.max_columns", 30, "display.max_colwidth", 60):
        lines = ["THERMAL VLM - ENSEMBLE TESTING (each QLoRA VLM grounds itself; fused with YOLO; own VLM fallback)",
                 f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}   (python eval_ensemble.py --analyze)", "",
                 "SETUP",
                 "  Unseen LYNRED test set: 311 frames (seq 12 + 14), 1,188 counting/presence questions, human-box ground truth.",
                 "  Grounding prompt, 4-bit loading, greedy decoding (512 tokens), box parsing and fusion are the app's own code",
                 "  (thermal_vlm_studio.py). Fusion = label normalisation + class-wise IoU suppression (0.50). YOLO conf 0.40.",
                 "  Qwen3-VL emits 0-1000 coordinates; 'corrected coords' rescales them by image size / 1000 (app treats them as pixels).", "",
                 "RUN STATUS", *("  " + s for s in status), "",
                 "GROUNDING BEHAVIOUR", gs.round(1).to_string(), "",
                 "DETECTION vs HUMAN BOXES (IoU 0.5)", dt.round(1).to_string(index=False), "",
                 "ANSWERING (same 1,188 questions)", table.round(1).to_string(), "",
                 "PAIRED SIGNIFICANCE (exact McNemar, Holm over all tests)",
                 mt.round({"Acc A (%)": 1, "Acc B (%)": 1}).assign(p=mt.p.map(fmt_p), **{"p (Holm)": mt["p (Holm)"].map(fmt_p)}).to_string(index=False)]
    with open(os.path.join(OUT, "ensemble_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    make_gallery(groundings, yolo, gt, crowd, meta)


def make_gallery(groundings, yolo, gt, crowd, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    import make_visual_vqa as mv

    vdir = os.path.join(OUT, "visual")
    os.makedirs(vdir, exist_ok=True)
    es = pd.read_csv(os.path.join(ROOT, "eval_sets", "eval_set-test.csv"), keep_default_na=False)
    frames = mv.pick_frames(meta.set_index("file_name"), es)
    tags = [t for t in groundings if not (t.replace(" (corrected coords)", "") in NORM1000 and "corrected" not in t)]
    panels = ["GT + YOLO"] + tags
    cols = 3
    rows_n = int(np.ceil(len(panels) / cols))
    cards = []
    for i, f in enumerate(frames, 1):
        base = Image.open(os.path.join(eg.TEST_ROOT, f)).convert("RGB")
        fig, axes = plt.subplots(rows_n, cols, figsize=(6.4 * cols, 5.2 * rows_n), dpi=90)
        axes = np.atleast_1d(axes).ravel()
        for ax, pname in zip(axes, panels):
            im = base.copy()
            d = ImageDraw.Draw(im)
            for cls, boxes in gt[f].items():
                for b in boxes:
                    d.rectangle(b, outline=(26, 152, 80), width=2)
            if pname == "GT + YOLO":
                for _, _, b in yolo[f]:
                    d.rectangle(b, outline=(215, 48, 39), width=2)
                title = f"Human GT (green) + YOLO conf 0.40 (red): {len(yolo[f])} boxes"
            else:
                vlm, g = groundings[pname]
                for _, _, b in vlm[f]:
                    d.rectangle(b, outline=(43, 131, 186), width=2)
                kind = output_kind(g[f]["text"], len(vlm[f]))
                title = f"{pname}: {len(vlm[f])} boxes ({kind})"
            ax.imshow(im)
            ax.set_title(title, fontsize=9.5)
            ax.axis("off")
        for ax in axes[len(panels):]:
            ax.axis("off")
        n_gt = {c: len(gt[f][c]) for c in CLASSES}
        fig.suptitle(f"Case {i:02d} | {f} | {meta.set_index('file_name').loc[f, 'time_of_day']} | human boxes: "
                     f"{n_gt['person']} person, {n_gt['car']} car | blue = VLM grounding", fontsize=12)
        png = f"ens_case_{i:02d}_{os.path.splitext(f)[0]}.png"
        fig.savefig(os.path.join(vdir, png), bbox_inches="tight")
        plt.close(fig)
        cards.append((png, i, f))
    with open(os.path.join(vdir, "index.html"), "w") as fh:
        fh.write("<!doctype html><html><head><meta charset='utf-8'><title>Ensemble grounding cases</title>"
                 "<style>body{font-family:sans-serif;margin:16px}img{max-width:100%;border:1px solid #ccc}</style></head><body>"
                 f"<h1>VLM grounding vs YOLO vs human boxes ({len(cards)} frames)</h1>"
                 "<p>Green: human ground truth. Red: YOLO (conf 0.40). Blue: boxes produced by each QLoRA VLM.</p>")
        for png, i, f in cards:
            fh.write(f"<h3>Case {i:02d}: {f}</h3><img src='{png}' loading='lazy'>")
        fh.write("</body></html>")
    print(f"gallery: {len(cards)} frames x {len(panels)} panels -> {vdir}")
