"""Collect Base / LoRA / QLoRA results of every VLM into one paper table.

Reads <RUNS>/eval-base-lora-qlora-<split>/results_full.csv written by the Thermal-*-Eval.ipynb notebooks
(missing models or settings are skipped) and writes, into eval_sets/:
    all_models_<split>.csv / .tex     Top-1 Acc (+95% CI), BLEU-4, CIDEr, ROUGE-L, count MAE, peak VRAM, latency
    all_models_<split>.png            grouped bar chart of the four paper metrics

    python compare_all_models.py              # validation block
    python compare_all_models.py --split test
"""
from tv_paths import THERMVLADAS_ROOT  # noqa: E402  (edit paths via env vars, see README)
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = THERMVLADAS_ROOT
FAMILIES = {                                   # display name -> runs folder (same as build_eval_nbs.py)
    "Gemma-3-4B": "GEMMA",
    "Qwen3-VL-4B": "QWEN-4B",
    "Qwen2.5-VL-7B": "QWEN",
    "Llama-3.2-11B-Vision": "LLAMA",
    "Pixtral-12B": "PIXTRAL",
}
SETTINGS = {"base": "Base (zero-shot)", "base-4bit": "Base 4-bit (zero-shot)", "lora": "LoRA", "qlora": "QLoRA"}
METRICS = ["Top-1 Acc", "BLEU-4", "CIDEr", "ROUGE-L"]


def collect(split):
    rows = []
    for family, folder in FAMILIES.items():
        path = os.path.join(ROOT, folder, f"eval-base-lora-qlora-{split}", "results_full.csv")
        if not os.path.exists(path):
            print(f"[skip] {family}: {path} not found")
            continue
        res = pd.read_csv(path, index_col="model")
        for setting, r in res.iterrows():
            rows.append({
                "Model": family, "Setting": SETTINGS.get(setting, setting),
                "Top-1 Acc": 100 * r["top1_acc"],
                "Top-1 95% CI": f"[{100 * r['top1_acc_lo']:.1f}, {100 * r['top1_acc_hi']:.1f}]",
                "BLEU-4": 100 * r["BLEU-4"], "CIDEr": 100 * r["CIDEr"], "ROUGE-L": 100 * r["ROUGE-L"],
                "Count MAE": r["count_mae"],
                "Peak VRAM (GB)": r["peak_vram_gb"],
                "Latency short (s)": r["latency_short_s"],
                "n Top-1 questions": int(r["top1_n"]),
            })
    return pd.DataFrame(rows)


def check_same_questions(table):
    n = table["n Top-1 questions"].unique()
    if len(n) > 1:
        print(f"[WARNING] models were scored on different question counts {sorted(n)}: "
              "re-run the notebooks with the same eval_set before comparing")


def plot(table, path):
    table = table.assign(label=table["Model"] + "\n" + table["Setting"])
    settings = [s for s in SETTINGS.values() if s in set(table["Setting"])]
    families = [f for f in FAMILIES if f in set(table["Model"])]
    colors = {"Base (zero-shot)": "#8c8c8c", "Base 4-bit (zero-shot)": "#bdbdbd", "LoRA": "tab:blue", "QLoRA": "tab:orange"}
    fig, axes = plt.subplots(1, len(METRICS), figsize=(5 * len(METRICS), 4.5))
    x = np.arange(len(families))
    w = 0.8 / max(1, len(settings))
    for ax, metric in zip(axes, METRICS):
        for i, s in enumerate(settings):
            vals = [table.loc[(table.Model == f) & (table.Setting == s), metric].squeeze() if
                    ((table.Model == f) & (table.Setting == s)).any() else np.nan for f in families]
            bars = ax.bar(x + (i - (len(settings) - 1) / 2) * w, vals, w, label=s, color=colors.get(s))
            ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=1)
        ax.set_xticks(x, families, rotation=20, ha="right")
        ax.set(title=metric + (" (%)" if metric == "Top-1 Acc" else " (x100)"))
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()

    table = collect(args.split)
    if table.empty:
        raise SystemExit("no results found; run the Thermal-*-Eval.ipynb notebooks first")
    check_same_questions(table)

    out_dir = os.path.join(ROOT, "eval_sets")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"all_models_{args.split}")
    table.to_csv(stem + ".csv", index=False, float_format="%.4f")

    paper = table.set_index(["Model", "Setting"])[["Top-1 Acc", "Top-1 95% CI"] + METRICS[1:]]
    with open(stem + ".tex", "w") as f:
        f.write(paper.to_latex(float_format="%.2f", escape=True, multirow=True,
                               caption=f"Base vs LoRA vs QLoRA across VLMs on the thermal {args.split} set "
                                       "(Top-1 Acc in %; BLEU-4, CIDEr, ROUGE-L x100).",
                               label=f"tab:all_models_{args.split}"))
    plot(table, stem + ".png")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(2).to_string(index=False))
    print(f"\nsaved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
