"""Record the unseen-test-set results into final-test-results/ (LaTeX, CSV and a plain-text report).

Everything is recomputed from the cached predictions of the eval notebooks, with the same parsing,
metrics and bootstrap as the notebooks, so partial and split runs (e.g. Gemma base / QLoRA on two GPUs)
are handled. Safe to re-run at any time; models without predictions yet are listed as pending.

    python record_test_results.py
"""
from tv_paths import THERMVLADAS_ROOT  # noqa: E402  (edit paths via env vars, see README)
import datetime
import json
import os
import re
import shutil

import numpy as np
import pandas as pd
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

import paper_analysis as pa

ROOT = THERMVLADAS_ROOT
OUT = os.path.join(ROOT, "final-test-results")
TEST_ROOT = pa.TEST_ROOT
FAMILIES = pa.FAMILIES
SETTINGS = {"base": "Base (zero-shot)", "qlora": "QLoRA"}


def bootstrap_ci(values, n=1000, seed=0):          # identical to the eval notebooks
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = [np.mean(values[rng.integers(0, len(values), len(values))]) for _ in range(n)]
    return tuple(np.percentile(boots, [2.5, 97.5]))


def _tok(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


def caption_metrics(refs, hyps):                   # identical to the eval notebooks
    R, H = [_tok(r) for r in refs], [_tok(h) for h in hyps]
    gts = {i: [" ".join(r)] for i, r in enumerate(R)}
    res = {i: [" ".join(h) or "<empty>"] for i, h in enumerate(H)}
    b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    return {"BLEU-4": float(b[3]), "ROUGE-L": float(Rouge().compute_score(gts, res)[0]),
            "CIDEr": float(Cider().compute_score(gts, res)[0])}


def score(es, preds, info, parse_count, parse_yesno):
    p = es.merge(preds, on="qid")
    cl = p[p.task.isin(["count", "presence"])].copy()
    cl["pred"] = [parse_count(t) if k == "count" else parse_yesno(t) for k, t in zip(cl.task, cl.pred_raw)]
    cl["g"] = cl["gt"].astype(int)
    cl["correct"] = [pr is not None and not pd.isna(pr) and int(pr) == g for pr, g in zip(cl.pred, cl.g)]
    c = cl[cl.task == "count"].copy()
    c["abs_err"] = [abs(int(pr) - g) if pr is not None and not pd.isna(pr) else np.nan for pr, g in zip(c.pred, c.g)]
    c["signed"] = [int(pr) - g if pr is not None and not pd.isna(pr) else np.nan for pr, g in zip(c.pred, c.g)]
    lo, hi = bootstrap_ci(cl.correct)
    s = {"Top-1 Acc (%)": 100 * cl.correct.mean(), "Top-1 CI low": 100 * lo, "Top-1 CI high": 100 * hi,
         "Count Acc (%)": 100 * c.correct.mean(), "Count MAE": c.abs_err.mean(),
         "Count mean signed error": c.signed.mean(), "Count Acc GT<=2 (%)": 100 * c.correct[c.g <= 2].mean(),
         "Count Acc GT>=3 (%)": 100 * c.correct[c.g >= 3].mean(),
         "Presence Acc (%)": 100 * cl.correct[cl.task == "presence"].mean(),
         "Person Acc (%)": 100 * cl.correct[cl.object == "person"].mean(),
         "Car Acc (%)": 100 * cl.correct[cl.object == "car"].mean(),
         "Day Acc (%)": 100 * cl.correct[cl.condition == "day"].mean(),
         "Night Acc (%)": 100 * cl.correct[cl.condition == "night"].mean(),
         "Parse rate (%)": 100 * c.pred.notna().mean()}
    cap = p[p.task == "caption"]
    s.update({k: 100 * v for k, v in caption_metrics(cap["gt"].tolist(), cap["pred_raw"].tolist()).items()})
    s.update({"VRAM after load (GB)": info["vram_after_load_gb"], "Peak VRAM (GB)": info["peak_vram_gb"],
              "Median latency short (s)": p.loc[p.task != "caption", "latency_s"].median(),
              "Median latency caption (s)": cap["latency_s"].median(),
              "Trained-format answers (%)": 100 * c.pred_raw.str.match(r"There (is|are) ").mean(),
              "n closed-form": len(cl), "n captions": len(cap)})
    return s, cl[["qid", "correct"]].set_index("qid")["correct"]


def main():
    os.makedirs(OUT, exist_ok=True)
    parse_count, parse_yesno = pa.load_parsers()
    es = pd.read_csv(os.path.join(ROOT, "eval_sets", "eval_set-test.csv"), keep_default_na=False)
    meta = pd.read_csv(os.path.join(TEST_ROOT, "captions.csv")).set_index("file_name")
    es["condition"] = es.image.map(os.path.basename).map(meta["time_of_day"])

    rows, status = [], []
    for fam, folder in FAMILIES.items():
        for st, label in SETTINGS.items():
            d = os.path.join(ROOT, folder, "eval-base-lora-qlora-test", st)
            pf, inf = os.path.join(d, "predictions.csv"), os.path.join(d, "run_info.json")
            if not (os.path.exists(pf) and os.path.exists(inf)):
                status.append(f"{fam:22} {label:17} PENDING")
                continue
            with open(inf) as f:
                info = json.load(f)
            s, _ = score(es, pd.read_csv(pf, keep_default_na=False), info, parse_count, parse_yesno)
            rows.append({"Model": fam, "Setting": label, **s})
            note = ""
            if st == "qlora" and s["Trained-format answers (%)"] < 90:
                note = "  <-- WARNING: answers not in trained format, adapter may be inactive"
            status.append(f"{fam:22} {label:17} done ({datetime.datetime.fromtimestamp(os.path.getmtime(pf)):%Y-%m-%d %H:%M}, "
                          f"GPU {info.get('physical_gpu', '?')}){note}")
    if not rows:
        raise SystemExit("no finished test runs yet")
    df = pd.DataFrame(rows)

    # ---- CSV
    df.round(4).to_csv(os.path.join(OUT, "test_results_full.csv"), index=False)
    main_cols = ["Top-1 Acc (%)", "Count Acc (%)", "Count MAE", "Presence Acc (%)", "Day Acc (%)", "Night Acc (%)",
                 "BLEU-4", "ROUGE-L", "CIDEr"]
    df[["Model", "Setting"] + main_cols + ["Top-1 CI low", "Top-1 CI high"]].round(2).to_csv(
        os.path.join(OUT, "test_results_main.csv"), index=False)
    bias_cols = ["Count mean signed error", "Count Acc GT<=2 (%)", "Count Acc GT>=3 (%)"]
    eff_cols = ["VRAM after load (GB)", "Peak VRAM (GB)", "Median latency short (s)", "Median latency caption (s)"]
    df[["Model", "Setting"] + bias_cols].round(2).to_csv(os.path.join(OUT, "test_count_bias.csv"), index=False)
    df[["Model", "Setting"] + eff_cols].round(2).to_csv(os.path.join(OUT, "test_efficiency.csv"), index=False)

    # ---- LaTeX
    t = df.set_index(["Model", "Setting"])
    main = t[main_cols].copy()
    main.insert(1, "95% CI", [f"[{a:.1f}, {b:.1f}]" for a, b in zip(t["Top-1 CI low"], t["Top-1 CI high"])])
    with open(os.path.join(OUT, "test_results_main.tex"), "w") as f:
        f.write(main.to_latex(float_format="%.2f", escape=True, multirow=True,
                caption="Unseen LYNRED test set (311 frames, sequences 12 and 14; 1{,}188 counting/presence "
                        "questions with human-box counts, 311 captions). Top-1 with 95\\% bootstrap CI; "
                        "caption metrics $\\times100$.", label="tab:main_test"))
    with open(os.path.join(OUT, "test_count_bias.tex"), "w") as f:
        f.write(t[bias_cols].to_latex(float_format="%.2f", escape=True, multirow=True,
                caption="Counting by ground-truth count on the unseen test set (mean signed error = predicted "
                        "minus true count).", label="tab:count_bias_test"))
    with open(os.path.join(OUT, "test_efficiency.tex"), "w") as f:
        f.write(t[eff_cols].to_latex(float_format="%.2f", escape=True, multirow=True,
                caption="Efficiency on one NVIDIA RTX A6000 (whole model on one GPU).", label="tab:efficiency_test"))

    # ---- significance + breakdown + detector tables (copied from their generators)
    import subprocess, sys
    subprocess.run([sys.executable, os.path.join(ROOT, "paper_analysis.py"), "--split", "test"],
                   check=True, capture_output=True, cwd=ROOT)
    for f in ["breakdown_test", "mcnemar_test", "mcnemar_dual_test", "detection_test", "grounded_answering_test"]:
        for ext in ("csv", "tex"):
            src = os.path.join(ROOT, "paper", "tables", f"{f}.{ext}")
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(OUT, f"{f}.{ext}"))

    # ---- plain-text report
    mc = pd.read_csv(os.path.join(OUT, "mcnemar_test.csv")) if os.path.exists(os.path.join(OUT, "mcnemar_test.csv")) else None
    det = pd.read_csv(os.path.join(OUT, "detection_test.csv")) if os.path.exists(os.path.join(OUT, "detection_test.csv")) else None
    gr = pd.read_csv(os.path.join(OUT, "grounded_answering_test.csv")) if os.path.exists(os.path.join(OUT, "grounded_answering_test.csv")) else None
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        lines = [
            "THERMAL VLM - UNSEEN TEST SET RESULTS",
            f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}  (re-run record_test_results.py to update)",
            "",
            "TEST SET",
            "  311 frames of the official LYNRED test split, recording sequences 12 and 14, never used in training",
            "  or validation (sequence-disjoint). 203 day/winter frames (seq 14), 108 night/summer frames (seq 12).",
            "  Ground-truth counts from LYNRED human boxes (non-aligned annotations, 640x480 frames).",
            "  Person questions omitted on 28 frames with crowd boxes. Classes evaluated: person, car (no poles in LYNRED).",
            "  Questions: 594 counting + 594 presence (Top-1 over these 1,188) and 311 captions.",
            "  Caption references are the original (noisy, automatic) captions -> caption metrics measure style agreement.",
            "",
            "RUN STATUS",
            *("  " + s for s in status),
            "",
            "MAIN RESULTS (Top-1 with 95% bootstrap CI; caption metrics x100)",
            main.round(2).to_string(),
            "",
            "COUNTING BY TRUE COUNT (fine-tuning data used caption-derived counts, mostly 0-1)",
            t[bias_cols].round(2).to_string(),
            "",
            "EFFICIENCY (single RTX A6000)",
            t[eff_cols].round(2).to_string(),
        ]
        if mc is not None:
            lines += ["", "PAIRED SIGNIFICANCE (exact McNemar; Holm within each family of tests)",
                      mc.round({"Acc A (%)": 1, "Acc B (%)": 1}).to_string(index=False)]
        if det is not None:
            lines += ["", "DETECTOR (FLIR-fine-tuned YOLOv8n) vs human boxes, IoU 0.5, conf 0.40",
                      det.round(1).to_string(index=False)]
        md = os.path.join(OUT, "mcnemar_dual_test.csv")
        if os.path.exists(md):
            lines += ["", "DUAL PATHWAY vs SINGLE PATHWAYS (exact McNemar, Holm over all ten tests)",
                      pd.read_csv(md).round({"Acc A (%)": 1, "Acc B (%)": 1}).to_string(index=False)]
        if gr is not None:
            lines += ["", "DETECTOR-GROUNDED ANSWERING (same 1,188 questions; fallback to VLM when class not detected)",
                      gr.round(1).to_string(index=False)]
    with open(os.path.join(OUT, "test_results_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # visual VQA gallery (final-test-results/visual_vqa/) with every finished model
    subprocess.run([sys.executable, os.path.join(ROOT, "make_visual_vqa.py")], check=True, capture_output=True, cwd=ROOT)


if __name__ == "__main__":
    main()
