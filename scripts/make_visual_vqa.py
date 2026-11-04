"""Visual VQA examples on the unseen LYNRED test set -> final-test-results/visual_vqa/.

For a fixed, stratified sample of test frames (30 day + 30 night) one PNG per frame shows
  * the frame with human ground-truth boxes (green) and YOLO detections at conf 0.40 (red),
  * every closed-form question on that frame with the ground truth, the YOLO-grounded answer and the
    parsed answer of every evaluated model (Base / QLoRA), marked correct / wrong,
  * the grounded reference caption (from human boxes) and each QLoRA model's caption.
Also writes cases.csv (all raw answers in full) and index.html (gallery). Models whose predictions do
not exist yet are left out and appear on the next run (record_test_results.py calls this script).

    python make_visual_vqa.py
"""
from tv_paths import THERMVLADAS_ROOT  # noqa: E402  (edit paths via env vars, see README)
import html
import json
import os
import random
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw

import paper_analysis as pa

import sys

ROOT = THERMVLADAS_ROOT
# --split test (default, LYNRED unseen sequences) or --split c3i (cross-dataset)
SPLIT = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "test"
CFG = {
    "test": dict(out=os.path.join(ROOT, "final-test-results", "visual_vqa"), root=pa.TEST_ROOT, conds=["day", "night"], n=30,
                 yolo_answers=os.path.join(ROOT, "eval_test", "grounding", "answers.csv"), yolo_method="YOLO, detector only",
                 yolo_boxes=os.path.join(ROOT, "eval_test", "grounding", "yolo_raw_conf0.001.json")),
    "c3i": dict(out=os.path.join(ROOT, "final-test-results", "c3i", "visual_vqa"), root=pa.C3I_ROOT, conds=["day", "evening", "night"], n=20,
                yolo_answers=os.path.join(ROOT, "final-test-results", "c3i", "grounded_answers.csv"), yolo_method="YOLO only",
                yolo_boxes=os.path.join(ROOT, "eval_test", "crossdataset", "c3i", "yolo_raw_conf0.001.json")),
    "flir": dict(out=os.path.join(ROOT, "final-test-results", "flir", "visual_vqa"), root=pa.FLIR_ROOT,
                 conds=["day", "dawn", "night", "untagged"], n=15,
                 yolo_answers=os.path.join(ROOT, "final-test-results", "flir", "grounded_answers.csv"), yolo_method="YOLO only",
                 yolo_boxes=os.path.join(ROOT, "eval_test", "crossdataset", "flir", "yolo_raw_conf0.001.json")),
}[SPLIT]
OUT = CFG["out"]
TEST_ROOT = CFG["root"]
N_PER_CONDITION = CFG["n"]
SEED = 3407
SHORT = {"Gemma-3-4B": "Gemma-4B", "Qwen3-VL-4B": "Qwen3-4B", "Qwen2.5-VL-7B": "Qwen2.5-7B",
         "Llama-3.2-11B-Vision": "Llama-11B", "Pixtral-12B": "Pixtral-12B"}
GREEN, RED, GREY = "#1a9850", "#d73027", "#777777"


def load_gt_boxes(files):
    if SPLIT == "c3i":
        with open(os.path.join(TEST_ROOT, "boxes.json")) as f:
            b = json.load(f)
        return {f: [(x["label"], x["box"]) for x in b[f]] for f in files}
    with open(os.path.join(pa.TEST_ROOT, "..", "metadata", "ir_test.json")) as f:
        j = json.load(f)
    cats = {c["id"]: c["name"] for c in j["categories"]}
    id2f = {im["id"]: im["file_name"] for im in j["images"] if im["file_name"] in files}
    boxes = {f: [] for f in files}
    for a in j["annotations"]:                          # non-aligned: matches the 640x480 frames
        f = id2f.get(a["image_id"])
        if f:
            x, y, w, h = a["bbox"]
            crowd = a.get("attributes", {}).get("special") == "True" and cats[a["category_id"]] == "person"
            boxes[f].append((cats[a["category_id"]] + (" (crowd)" if crowd else ""), [x, y, x + w, y + h]))
    return boxes


def pick_frames(meta, es):
    """Deterministic stratified sample: per condition, half sparse and half dense scenes."""
    rng = random.Random(SEED)
    qa = es[es.task.isin(["count", "presence"])]
    n_q = qa.groupby(qa.image.map(os.path.basename)).size()
    picked = []
    for cond in CFG["conds"]:
        frames = [f for f in meta.index[meta.time_of_day == cond] if n_q.get(f, 0) >= 2]
        total = {f: sum(json.loads(meta.loc[f, "counts"]).values()) for f in frames}
        ordered = sorted(frames, key=lambda f: total[f])
        half = len(ordered) // 2
        sparse, dense = ordered[:half], ordered[half:]
        picked += sorted(rng.sample(sparse, N_PER_CONDITION // 2)) + sorted(rng.sample(dense, N_PER_CONDITION - N_PER_CONDITION // 2))
    return picked


def main():
    os.makedirs(OUT, exist_ok=True)
    parse_count, parse_yesno = pa.load_parsers()
    meta = pd.read_csv(os.path.join(TEST_ROOT, "captions.csv")).set_index("file_name")
    es = pd.read_csv(os.path.join(ROOT, "eval_sets", f"eval_set-{SPLIT}.csv"), keep_default_na=False)
    es["file"] = es.image.map(os.path.basename)

    systems = {}                                        # name -> {qid: raw answer}
    yolo_f = CFG["yolo_answers"]
    if os.path.exists(yolo_f):
        y = pd.read_csv(yolo_f, keep_default_na=False)
        systems["YOLO grounded"] = y[y.method == CFG["yolo_method"]].set_index("qid")["answer"].to_dict()
    for fam, folder in pa.FAMILIES.items():
        for st, lab in [("base", "Base"), ("qlora", "QLoRA")]:
            pf = os.path.join(ROOT, folder, f"eval-base-lora-qlora-{SPLIT}", st, "predictions.csv")
            if os.path.exists(pf) and os.path.exists(os.path.join(os.path.dirname(pf), "run_info.json")):
                systems[f"{SHORT[fam]} {lab}"] = pd.read_csv(pf, keep_default_na=False).set_index("qid")["pred_raw"].to_dict()

    frames = pick_frames(meta, es)
    gt_boxes = load_gt_boxes(set(frames))
    yolo_boxes = {}
    yb = CFG["yolo_boxes"]
    if os.path.exists(yb):
        with open(yb) as f:
            raw = json.load(f)
        yolo_boxes = {k: [(l, c, b) for l, c, b in v if c >= 0.40] for k, v in raw.items()}

    rows, cards = [], []
    sys_names = list(systems)
    for i, f in enumerate(frames, 1):
        q = es[es.file == f]
        closed = q[q.task.isin(["count", "presence"])].sort_values(["object", "task"])
        cap = q[q.task == "caption"]

        img = Image.open(os.path.join(TEST_ROOT, f)).convert("RGB")
        d = ImageDraw.Draw(img)
        for lbl, b in gt_boxes.get(f, []):
            d.rectangle(b, outline=(26, 152, 80), width=2)
        for lbl, c, b in yolo_boxes.get(f, []):
            d.rectangle(b, outline=(215, 48, 39), width=2)

        fig = plt.figure(figsize=(19, 10.5), dpi=100)
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.55], height_ratios=[1.25, 1], wspace=0.04, hspace=0.12)
        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(img)
        ax.axis("off")
        if SPLIT == "c3i":
            counts = json.loads(meta.loc[f, "counts"])
            ax.set_title(f"Case {i:02d} | C3I {meta.loc[f, 'set']} ({meta.loc[f, 'camera']}) | {meta.loc[f, 'time_of_day']}\n"
                         f"GT boxes (green): {counts['person']} person, {counts['car']} car, {counts['pole']} pole"
                         "   |   YOLO conf>=0.40 (red)", fontsize=10.5)
        elif SPLIT == "flir":
            counts = json.loads(meta.loc[f, "counts"])
            ax.set_title(f"Case {i:02d} | FLIR ADAS test video {meta.loc[f, 'video_id'][:6]} | {meta.loc[f, 'time_of_day']}, "
                         f"weather: {meta.loc[f, 'weather']}\nGT boxes (green): {counts['person']} person, {counts['car']} car"
                         "   |   YOLO conf>=0.40 (red)", fontsize=10.5)
        else:
            counts = json.loads(meta.loc[f, "counts_full"])
            ax.set_title(f"Case {i:02d} | {f} | {meta.loc[f, 'time_of_day']}, {meta.loc[f, 'season']}, seq {meta.loc[f, 'sequence_id']}\n"
                         f"GT boxes (green): {counts['person']} person, {counts['car']} car"
                         + (f", {counts['person_groups']} crowd" if counts["person_groups"] else "")
                         + "   |   YOLO conf>=0.40 (red)", fontsize=10.5)

        # ---- VQA table
        axt = fig.add_subplot(gs[0, 1])
        axt.axis("off")
        cols = ["Question", "GT"] + [n.replace(" ", "\n", 1) for n in sys_names]
        cell, colors = [], []
        for r in closed.itertuples():
            qtxt = ("Count " if r.task == "count" else "Any ") + {"person": "people?", "car": "cars?", "pole": "poles?"}[r.object]
            gt_txt = str(r.gt) if r.task == "count" else ("yes" if int(r.gt) else "no")
            line, cl = [qtxt, gt_txt], ["white", "#e8f4ea"]
            for s in sys_names:
                ans = systems[s].get(r.qid)
                v = (parse_count(ans) if r.task == "count" else parse_yesno(ans)) if ans is not None else None
                ok = v is not None and int(v) == int(r.gt)
                txt = "?" if v is None else (str(int(v)) if r.task == "count" else ("yes" if int(v) else "no"))
                line.append(("✓ " if ok else "✗ ") + txt)
                cl.append("#d9f0d3" if ok else "#f8d0cc")
                rows.append({"case": i, "file": f, "condition": meta.loc[f, "time_of_day"], "qid": r.qid, "task": r.task,
                             "object": r.object, "question": r.question, "gt": r.gt, "system": s,
                             "parsed": None if v is None else int(v), "correct": ok, "raw_answer": ans})
            cell.append(line)
            colors.append(cl)
        if cell:
            w_q, w_gt = 0.15, 0.07
            w = (1 - w_q - w_gt) / max(1, len(sys_names))
            tb = axt.table(cellText=cell, colLabels=cols, cellColours=colors, loc="upper center", cellLoc="center",
                           colWidths=[w_q, w_gt] + [w] * len(sys_names))
            many = len(sys_names) > 7                     # 11 systems: smaller text so headers do not overlap
            tb.auto_set_font_size(False)
            tb.set_fontsize(8.5 if many else 9.5)
            tb.scale(1, 2.1)
            for (rr, cc), c in tb.get_celld().items():
                if rr == 0:
                    c.set_text_props(weight="bold", fontsize=6.6 if many else 8.5)
                    c.set_facecolor("#dddddd")
                    c.set_height(c.get_height() * 1.6)
        axt.set_title("Closed-form VQA (parsed answers; ✓ correct, ✗ wrong, ? unusable answer)", fontsize=11)

        # ---- captions
        axc = fig.add_subplot(gs[1, :])
        axc.axis("off")
        ref = meta.loc[f, "caption_grounded"] if "caption_grounded" in meta.columns else "(no reference caption in this dataset)"
        txt = [("Reference from human boxes", ref)]
        for s in sys_names:
            if s.endswith("QLoRA") and len(cap):
                txt.append((s, systems[s].get(cap.qid.iloc[0], "")))
        y0 = 1.0
        for name, t in txt:
            wrapped = textwrap.fill(str(t).replace("\n", " "), 235)
            n_lines = len(wrapped.splitlines())
            wrapped = "\n".join(wrapped.splitlines()[:2]) + (" ..." if n_lines > 2 else "")
            axc.text(0.0, y0, f"{name}:", fontsize=9.5, weight="bold", va="top", transform=axc.transAxes)
            axc.text(0.0, y0 - 0.045, wrapped, fontsize=8.8, va="top", transform=axc.transAxes)
            y0 -= 0.075 + 0.05 * min(2, n_lines)
            if len(cap):
                rows.append({"case": i, "file": f, "condition": meta.loc[f, "time_of_day"], "qid": cap.qid.iloc[0] if name != txt[0][0] else None,
                             "task": "caption", "object": "", "question": cap.question.iloc[0], "gt": ref,
                             "system": name, "parsed": None, "correct": None, "raw_answer": t})
        axc.set_title("Captions (QLoRA model outputs; no reference captions in this dataset)" if SPLIT in ("c3i", "flir") else
                      "Captions (reference built from LYNRED metadata and human boxes; QLoRA model outputs)", fontsize=11, loc="left")

        png = f"case_{i:02d}_{meta.loc[f, 'time_of_day']}_{os.path.splitext(f)[0]}.png"
        fig.savefig(os.path.join(OUT, png), bbox_inches="tight")
        plt.close(fig)
        n_ok = {s: sum(1 for r in rows if r["case"] == i and r["system"] == s and r["correct"]) for s in sys_names}
        cards.append((png, i, f, meta.loc[f, "time_of_day"], len(closed), n_ok))

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cases.csv"), index=False)
    with open(os.path.join(OUT, "index.html"), "w") as fh:
        fh.write("<!doctype html><html><head><meta charset='utf-8'><title>Thermal VQA cases</title>"
                 "<style>body{font-family:sans-serif;margin:16px}img{max-width:100%;border:1px solid #ccc}"
                 ".c{margin:0 0 28px}</style></head><body>"
                 f"<h1>Visual VQA cases: unseen LYNRED test set ({len(cards)} frames)</h1>"
                 f"<p>Systems shown: {html.escape(', '.join(sys_names))}. Green boxes: human ground truth; red: YOLO (conf 0.40).</p>")
        for png, i, f, cond, nq, n_ok in cards:
            summ = ", ".join(f"{html.escape(s)} {k}/{nq}" for s, k in n_ok.items())
            fh.write(f"<div class='c'><h3>Case {i:02d}: {f} ({cond})</h3><p>Correct per system: {summ}</p>"
                     f"<img src='{png}' loading='lazy'></div>")
        fh.write("</body></html>")
    print(f"wrote {len(cards)} cases ({' / '.join(f'{sum(c[3] == k for c in cards)} {k}' for k in CFG['conds'])}) "
          f"with {len(sys_names)} systems to {OUT}")


if __name__ == "__main__":
    main()
