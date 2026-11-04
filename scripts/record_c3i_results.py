"""Cross-dataset results on the C3I Thermal Automotive Dataset (NUIG) -> final-test-results/c3i/.

No model in the project was trained on C3I (VLMs: LYNRED; detector: FLIR ADAS). 300 frames (day 180,
evening 60, night 60), person / car / pole counts from C3I boxes, 900 counting + 900 presence + 300 JSON
questions. C3I has no reference captions, so no caption metrics are computed.

Everything is recomputed from cached predictions with the parsers of the eval notebooks; YOLO runs on CPU
with the app's own detect / answer functions (cached). Safe to re-run while runs are still in progress.

    CUDA_VISIBLE_DEVICES="" python record_c3i_results.py
"""
from tv_paths import YOLO_WEIGHTS  # noqa: E402  (edit paths via env vars, see README)
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import datetime  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import eval_grounding as eg  # noqa: E402  (imports thermal_vlm_studio as eg.app)
import paper_analysis as pa  # noqa: E402
from record_test_results import bootstrap_ci  # noqa: E402

app = eg.app
ROOT = eg.ROOT
SPLIT = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "c3i"   # c3i | flir
DATA = pa.SPLIT_ROOTS[SPLIT]
OUT = os.path.join(ROOT, "final-test-results", SPLIT)
CACHE = os.path.join(ROOT, "eval_test", "crossdataset", SPLIT)
SETTINGS = {"base": "Base (zero-shot)", "qlora": "QLoRA"}
_ORDER = ["day", "dawn", "evening", "night", "untagged"]
CONDS = sorted(pd.read_csv(os.path.join(DATA, "captions.csv")).condition.unique(), key=lambda c: _ORDER.index(c) if c in _ORDER else 99)
OBJS = [o for o in ["person", "car", "pole"] if o in json.loads(pd.read_csv(os.path.join(DATA, "captions.csv")).counts.iloc[0])]
TITLE = {"c3i": "C3I (NUIG Thermal Automotive Dataset)", "flir": "FLIR ADAS v2 (video_thermal_test)"}[SPLIT]


DESCRIPTION = {
    "c3i": ["  300 annotated 640x480 LWIR frames from C3I, sampled evenly through each annotated recording:",
            "  day 180 (roadside camera 30, vehicle-mounted 150), evening 60 (vehicle-mounted), night 60 (roadside camera).",
            "  No model in this project was trained on C3I: VLMs were fine-tuned on LYNRED, the detector on FLIR ADAS.",
            "  Ground truth: C3I boxes (person, car, pole; pole includes sign posts, distant poles not always annotated).",
            "  Questions: 900 counting + 900 presence (Top-1 over these 1,800), 300 JSON-count. No reference captions."],
    "flir": ["  300 frames (640x512) sampled evenly from the 8 videos of FLIR ADAS v2 video_thermal_test, the split the",
             "  detector held out (it was trained on images_thermal_train); unseen by the VLMs (fine-tuned on LYNRED).",
             "  Conditions from FLIR video tags: night+fog 75, night+rain 75, day 38, dawn 37, untagged 75.",
             "  Ground truth: FLIR human COCO boxes (person, car; FLIR has no pole class).",
             "  Questions: 600 counting + 600 presence (Top-1 over these 1,200). No reference captions."],
}


def parse_json_counts(text):
    import re
    m = re.search(r"\{.*?\}", str(text), flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    alias = {"person": "person", "persons": "person", "people": "person", "pedestrian": "person", "pedestrians": "person",
             "car": "car", "cars": "car", "pole": "pole", "poles": "pole"}
    out = {}
    for k, v in obj.items():
        name = alias.get(str(k).strip().lower())
        if name:
            try:
                out[name] = int(v)
            except (TypeError, ValueError):
                pass
    return out


def score_vlm(es, preds, info, pc, py):
    p = es.merge(preds, on="qid")
    cl = p[p.task.isin(["count", "presence"])].copy()
    cl["pred"] = [pc(t) if k == "count" else py(t) for k, t in zip(cl.task, cl.pred_raw)]
    cl["g"] = cl["gt"].astype(int)
    cl["correct"] = [pr is not None and not pd.isna(pr) and int(pr) == g for pr, g in zip(cl.pred, cl.g)]
    c = cl[cl.task == "count"].copy()
    ok = c.pred.notna()
    c["abs_err"] = np.where(ok, (c.pred.astype(float) - c.g).abs(), np.nan)
    c["signed"] = np.where(ok, c.pred.astype(float) - c.g, np.nan)
    lo, hi = bootstrap_ci(cl.correct)
    s = {"Top-1 Acc (%)": 100 * cl.correct.mean(), "Top-1 CI low": 100 * lo, "Top-1 CI high": 100 * hi,
         "Count Acc (%)": 100 * c.correct.mean(), "Count MAE": np.nanmean(c.abs_err),
         "Count mean signed error": np.nanmean(c.signed),
         "Count Acc GT<=2 (%)": 100 * c.correct[c.g <= 2].mean(), "Count Acc GT>=3 (%)": 100 * c.correct[c.g >= 3].mean(),
         "Presence Acc (%)": 100 * cl.correct[cl.task == "presence"].mean()}
    for obj in OBJS:
        s[f"{obj.capitalize()} Acc (%)"] = 100 * cl.correct[cl["object"] == obj].mean()
    for cond in CONDS:
        s[f"{cond.capitalize()} Acc (%)"] = 100 * cl.correct[cl.condition == cond].mean()
    j = p[p.task == "json"]
    if len(j):
        pj = [parse_json_counts(t) for t in j.pred_raw]
        gj = [json.loads(g) for g in j["gt"]]
        s["JSON valid (%)"] = 100 * np.mean([x is not None for x in pj])
        s["JSON exact (%)"] = 100 * np.mean([x is not None and all(x.get(k) == v for k, v in g.items()) for x, g in zip(pj, gj)])
    s["Parse rate (%)"] = 100 * ok.mean()
    s["Unusable presence (%)"] = 100 * cl.pred[cl.task == "presence"].isna().mean()
    s.update({"VRAM after load (GB)": info["vram_after_load_gb"], "Peak VRAM (GB)": info["peak_vram_gb"],
              "Median latency short (s)": p.loc[p.task.isin(["count", "presence", "json"]), "latency_s"].median(),
              "Trained-format answers (%)": 100 * c.pred_raw.str.match(r"There (is|are) ").mean(),
              "n closed-form": len(cl)})
    return s, cl.set_index("qid")["correct"]


def yolo_detections(files):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "yolo_raw_conf0.001.json")
    if os.path.exists(path):
        return json.load(open(path))
    raw = {}
    for f in files:
        img = Image.open(os.path.join(DATA, f))
        raw[f] = [(l, c, [float(v) for v in b]) for l, c, b in app.detect_yolo(img, eg.YOLO_WEIGHTS, 0.001, eg.NMS_IOU, raw=True)]
    json.dump(raw, open(path, "w"))
    return raw


def main():
    os.makedirs(OUT, exist_ok=True)
    pc, py = pa.load_parsers()
    meta = pd.read_csv(os.path.join(DATA, "captions.csv"))
    files = list(meta.file_name)
    cond = meta.set_index("file_name")["condition"]
    es = pd.read_csv(os.path.join(ROOT, "eval_sets", f"eval_set-{SPLIT}.csv"), keep_default_na=False)
    es["condition"] = es.image.map(os.path.basename).map(cond)

    # ---- VLMs
    rows, status, correct = [], [], {}
    for fam, folder in pa.FAMILIES.items():
        for st, label in SETTINGS.items():
            d = os.path.join(ROOT, folder, f"eval-base-lora-qlora-{SPLIT}", st)
            pf, inf = os.path.join(d, "predictions.csv"), os.path.join(d, "run_info.json")
            if not (os.path.exists(pf) and os.path.exists(inf)):
                status.append(f"{fam:22} {label:17} PENDING")
                continue
            s, corr = score_vlm(es, pd.read_csv(pf, keep_default_na=False), json.load(open(inf)), pc, py)
            rows.append({"Model": fam, "Setting": label, **s})
            correct[(fam, label)] = corr
            warn = "  <-- WARNING: adapter may be inactive" if st == "qlora" and s["Trained-format answers (%)"] < 90 else ""
            status.append(f"{fam:22} {label:17} done ({datetime.datetime.fromtimestamp(os.path.getmtime(pf)):%Y-%m-%d %H:%M}){warn}")

    # ---- detector (CPU) and dual pathway
    boxes = json.load(open(os.path.join(DATA, "boxes.json")))
    gt = {f: {} for f in files}
    for f in files:
        for b in boxes[f]:
            gt[f].setdefault(app.normalize_label(b["label"]), []).append(b["box"])
    gt = {f: __import__("collections").defaultdict(list, v) for f, v in gt.items()}
    crowd = {f: [] for f in files}
    yolo_all = {k: [(l, c, b) for l, c, b in v] for k, v in yolo_detections(files).items()}
    yolo = {f: [d for d in v if d[1] >= eg.CONF] for f, v in yolo_all.items()}
    det = pd.DataFrame(eg.detection_table("YOLOv8n (FLIR-ft)", yolo_all, gt, crowd, with_ap=True))
    closed = es[es.task.isin(["count", "presence"])]
    ans = [pd.DataFrame(eg.answer_rows("YOLO only", yolo, closed, pc, py))]
    for fam, folder in pa.FAMILIES.items():
        pf = os.path.join(ROOT, folder, f"eval-base-lora-qlora-{SPLIT}", "qlora", "predictions.csv")
        if os.path.exists(pf) and (fam, "QLoRA") in correct:
            preds = pd.read_csv(pf, keep_default_na=False).set_index("qid")["pred_raw"].to_dict()
            ans.append(pd.DataFrame(eg.answer_rows(f"YOLO + {fam} QLoRA fallback", yolo, closed, pc, py, preds)))
    A = pd.concat(ans, ignore_index=True)
    A["condition"] = A.qid.map(closed.set_index("qid").condition)
    A.to_csv(os.path.join(OUT, "grounded_answers.csv"), index=False)

    def agg(g):
        c = g[g.task == "count"]
        out = {"Top-1 (%)": 100 * g.correct.mean(), "Count acc (%)": 100 * c.correct.mean(), "Count MAE": c.abs_err.mean(),
               "Presence acc (%)": 100 * g[g.task == "presence"].correct.mean()}
        for obj in OBJS:
            out[f"{obj.capitalize()} (%)"] = 100 * g[g["object"] == obj].correct.mean()
        for cd in CONDS:
            out[f"{cd.capitalize()} (%)"] = 100 * g[g.condition == cd].correct.mean()
        out["From detector (%)"] = 100 * (g.source != "vlm").mean()
        return pd.Series(out)
    grounded = A.groupby("method", sort=False).apply(agg)

    tests = []
    yolo_corr = A[A.method == "YOLO only"].set_index("qid").correct.astype(bool)
    for fam in pa.FAMILIES:
        name = f"YOLO + {fam} QLoRA fallback"
        if (A.method == name).any():
            dual = A[A.method == name].set_index("qid").correct.astype(bool)
            vlm = correct[(fam, "QLoRA")].reindex(dual.index).astype(bool)
            for other, oname in [(vlm, f"{fam} QLoRA only"), (yolo_corr.reindex(dual.index), "YOLO only")]:
                a_only, b_only, p = pa.mcnemar(dual, other)
                tests.append({"Comparison": f"YOLO + {fam} fallback vs {oname}", "Acc A (%)": 100 * dual.mean(),
                              "Acc B (%)": 100 * other.mean(), "Only A correct": a_only, "Only B correct": b_only, "p": p})
    mdual = pd.DataFrame(tests)
    if len(mdual):
        mdual["p (Holm)"] = pa.holm(mdual.p.values)

    # ---- write tables
    fmt_p = lambda v: f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"
    if rows:
        df = pd.DataFrame(rows)
        df.round(4).to_csv(os.path.join(OUT, f"{SPLIT}_results_full.csv"), index=False)
        t = df.set_index(["Model", "Setting"])
        main_cols = (["Top-1 Acc (%)", "Count Acc (%)", "Count MAE", "Presence Acc (%)"] + [f"{o.capitalize()} Acc (%)" for o in OBJS]
                     + [f"{c.capitalize()} Acc (%)" for c in CONDS] + (["JSON exact (%)"] if "JSON exact (%)" in t else []))
        main = t[main_cols].copy()
        main.insert(1, "95% CI", [f"[{a:.1f}, {b:.1f}]" for a, b in zip(t["Top-1 CI low"], t["Top-1 CI high"])])
        main.round(2).to_csv(os.path.join(OUT, f"{SPLIT}_results_main.csv"))
        with open(os.path.join(OUT, f"{SPLIT}_results_main.tex"), "w") as f:
            f.write(main.to_latex(float_format="%.1f", escape=True, multirow=True,
                    caption=f"Cross-dataset results on {TITLE} (300 frames, unseen by every model; counting/presence questions "
                            f"for {', '.join(OBJS)}). Top-1 with 95\\% bootstrap CI.",
                    label=f"tab:{SPLIT}_main"))
        bias = t[["Count mean signed error", "Count Acc GT<=2 (%)", "Count Acc GT>=3 (%)", "Unusable presence (%)"]]
        bias.round(2).to_csv(os.path.join(OUT, f"{SPLIT}_count_bias.csv"))
    det.round(2).to_csv(os.path.join(OUT, f"{SPLIT}_detection.csv"), index=False)
    grounded.round(2).to_csv(os.path.join(OUT, f"{SPLIT}_grounded_answering.csv"))
    with open(os.path.join(OUT, f"{SPLIT}_grounded_answering.tex"), "w") as f:
        f.write(grounded.to_latex(float_format="%.1f", escape=True,
                caption=f"Detector-grounded answering on {TITLE} with QLoRA-VLM fallback"
                        + (" (YOLO cannot detect poles: pole questions always fall back to the VLM)." if "pole" in OBJS else "."),
                label=f"tab:{SPLIT}_grounded"))
    if len(mdual):
        mdual.to_csv(os.path.join(OUT, f"{SPLIT}_mcnemar_dual.csv"), index=False, float_format="%.4g")
        with open(os.path.join(OUT, f"{SPLIT}_mcnemar_dual.tex"), "w") as f:
            f.write(mdual.assign(p=mdual.p.map(fmt_p), **{"p (Holm)": mdual["p (Holm)"].map(fmt_p)}).to_latex(
                index=False, float_format="%.1f", escape=True, label=f"tab:{SPLIT}_mcnemar_dual",
                caption=f"Exact McNemar tests on {TITLE}: dual pathway vs each single pathway (Holm)."))
    if rows:
        subprocess.run([sys.executable, os.path.join(ROOT, "paper_analysis.py"), "--split", SPLIT], check=True,
                       capture_output=True, cwd=ROOT)
        for f in [f"breakdown_{SPLIT}", f"mcnemar_{SPLIT}"]:
            for ext in ("csv", "tex"):
                src = os.path.join(ROOT, "paper", "tables", f"{f}.{ext}")
                if os.path.exists(src):
                    __import__("shutil").copy2(src, os.path.join(OUT, f"{f}.{ext}"))

    with pd.option_context("display.width", 260, "display.max_columns", 40):
        lines = [f"THERMAL VLM - CROSS-DATASET RESULTS ON {TITLE.upper()}",
                 f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}   (re-run record_c3i_results.py to update)", "",
                 "TEST SET", *DESCRIPTION[SPLIT], "",
                 "RUN STATUS", *("  " + s for s in status), ""]
        if rows:
            lines += ["VLM RESULTS (Top-1 over counting + presence; JSON exact = all three counts correct)",
                      main.round(1).to_string(), "",
                      "COUNTING BIAS / UNUSABLE ANSWERS", bias.round(2).to_string(), "",
                      "EFFICIENCY", t[["VRAM after load (GB)", "Peak VRAM (GB)", "Median latency short (s)"]].round(2).to_string(), ""]
            mc = os.path.join(OUT, f"mcnemar_{SPLIT}.csv")
            if os.path.exists(mc):
                m = pd.read_csv(mc)
                lines += ["PAIRED SIGNIFICANCE (exact McNemar, Holm within each family)",
                          m.round({"Acc A (%)": 1, "Acc B (%)": 1}).to_string(index=False), ""]
        det_note = {"c3i": "vs C3I boxes (cross-dataset for the detector)",
                    "flir": "vs FLIR boxes (held-out FLIR test split: in-domain sensor for the detector)"}[SPLIT]
        lines += [f"DETECTOR (FLIR-fine-tuned YOLOv8n) {det_note}, IoU 0.5, conf 0.40", det.round(1).to_string(index=False), "",
                  "DETECTOR-GROUNDED ANSWERING" + (" (pole questions always fall back to the VLM)" if "pole" in OBJS else ""),
                  grounded.round(1).to_string()]
        if len(mdual):
            lines += ["", "DUAL vs SINGLE PATHWAYS (exact McNemar, Holm)",
                      mdual.round({"Acc A (%)": 1, "Acc B (%)": 1}).assign(p=mdual.p.map(fmt_p), **{"p (Holm)": mdual["p (Holm)"].map(fmt_p)}).to_string(index=False)]
    with open(os.path.join(OUT, f"{SPLIT}_results_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    subprocess.run([sys.executable, os.path.join(ROOT, "make_visual_vqa.py"), "--split", SPLIT], check=True,
                   capture_output=True, cwd=ROOT)               # 60-frame gallery with every finished model


if __name__ == "__main__":
    main()
