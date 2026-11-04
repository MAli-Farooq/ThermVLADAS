"""Statistical analysis of the Base vs QLoRA evaluation for the paper.

Re-scores the cached predictions of every model family with the exact parsing code of the eval notebooks
and writes LaTeX + CSV tables to paper/tables/:

    breakdown_<split>.{csv,tex}    Top-1 accuracy per task (count / presence) and per class (person / car),
                                   and per condition (day / night) when the split has time-of-day metadata
    mcnemar_<split>.{csv,tex}      exact McNemar tests on the same questions:
                                   (a) Base vs QLoRA within each family,
                                   (b) all pairs of QLoRA models (Holm-corrected)

    python paper_analysis.py --split val
    python paper_analysis.py --split test
"""
from tv_paths import THERMVLADAS_ROOT, DATASETS_ROOT  # noqa: E402  (edit paths via env vars, see README)
import argparse
import itertools
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = THERMVLADAS_ROOT
FAMILIES = {"Gemma-3-4B": "GEMMA", "Qwen3-VL-4B": "QWEN-4B", "Qwen2.5-VL-7B": "QWEN",
            "Llama-3.2-11B-Vision": "LLAMA", "Pixtral-12B": "PIXTRAL"}
SETTINGS = {"base": "Base", "lora": "LoRA", "qlora": "QLoRA"}
TEST_ROOT = DATASETS_ROOT + "/LYNRED/LYNRED_multimodal_detection_V1/detection_dataset/lynred_unseen_test_seq12_14"
C3I_ROOT = DATASETS_ROOT + "/C3I Thermal Automotive Dataset/c3i_test_300"
FLIR_ROOT = DATASETS_ROOT + "/FLIR-V2/flir_test_300"
SPLIT_ROOTS = {"test": TEST_ROOT, "c3i": C3I_ROOT, "flir": FLIR_ROOT}       # splits with a captions.csv holding time_of_day


def load_parsers():
    """Exec the notebook cells that define the counting words and answer parsers (single source of truth)."""
    nb = json.load(open(os.path.join(ROOT, "Thermal-Qwen-7B-Eval.ipynb")))
    g = {"re": re, "json": json, "np": np, "pd": pd, "os": os}
    exec("".join(nb["cells"][2]["source"]).split("cfg = Config()")[0].split("@dataclass")[0], g)  # imports only
    g["OBJECTS"] = {"person": {"plural": "people", "synonyms": ["person", "persons", "people", "pedestrian", "pedestrians"]},
                    "car": {"plural": "cars", "synonyms": ["car", "cars"]},
                    "pole": {"plural": "poles", "synonyms": ["pole", "poles"]}}
    for c in nb["cells"]:
        s = "".join(c["source"])
        if s.startswith("NUMBER_WORDS") or s.startswith("WORD2NUM"):
            exec(s, g)
    return g["parse_count"], g["parse_yesno"]


def correctness(split, parse_count, parse_yesno):
    es = pd.read_csv(os.path.join(ROOT, "eval_sets", f"eval_set-{split}.csv"), keep_default_na=False)
    es = es[es.task.isin(["count", "presence"])].copy()
    es["file_name"] = es.image.map(os.path.basename)
    if split in SPLIT_ROOTS:
        meta = pd.read_csv(os.path.join(SPLIT_ROOTS[split], "captions.csv")).set_index("file_name")
        es["condition"] = es.file_name.map(meta["time_of_day"])
    rows = {}
    for fam, folder in FAMILIES.items():
        for st in SETTINGS:
            f = os.path.join(ROOT, folder, f"eval-base-lora-qlora-{split}", st, "predictions.csv")
            if not os.path.exists(f):
                continue
            p = es.merge(pd.read_csv(f, keep_default_na=False)[["qid", "pred_raw"]], on="qid")
            pred = np.where(p.task == "count", p.pred_raw.map(parse_count), p.pred_raw.map(parse_yesno))
            rows[(fam, SETTINGS[st])] = pd.Series(
                [pr is not None and not pd.isna(pr) and int(pr) == int(gt) for pr, gt in zip(pred, p["gt"])], index=p.qid)
    return es.set_index("qid"), rows


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired booleans a, b (same questions).
    Returns (#questions only a gets right, #questions only b gets right, p)."""
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else binomtest(min(a_only, b_only), n, 0.5).pvalue
    return a_only, b_only, p


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test", "c3i", "flir"])
    args = ap.parse_args()
    out = os.path.join(ROOT, "paper", "tables")
    os.makedirs(out, exist_ok=True)

    parse_count, parse_yesno = load_parsers()
    es, rows = correctness(args.split, parse_count, parse_yesno)
    if not rows:
        raise SystemExit("no predictions found")

    # ---- breakdown table
    groups = {"All": es.index, "Count": es.index[es.task == "count"], "Presence": es.index[es.task == "presence"]}
    for obj in ["person", "car", "pole"]:
        if (es["object"] == obj).any():
            groups[obj.capitalize()] = es.index[es["object"] == obj]
    if "condition" in es:
        order = ["day", "dawn", "evening", "night", "untagged"]
        for cond in sorted(es.condition.dropna().unique(), key=lambda c: order.index(c) if c in order else 99):
            groups[cond.capitalize()] = es.index[es.condition == cond]
    bd = pd.DataFrame({k: {g: 100 * v.loc[idx].mean() for g, idx in groups.items()} for k, v in rows.items()}).T
    bd.index.names = ["Model", "Setting"]
    n_row = pd.DataFrame([{g: len(idx) for g, idx in groups.items()}], index=pd.MultiIndex.from_tuples([("n questions", "")]))
    bd_out = pd.concat([bd, n_row])
    bd_out.round(2).to_csv(os.path.join(out, f"breakdown_{args.split}.csv"))
    with open(os.path.join(out, f"breakdown_{args.split}.tex"), "w") as f:
        f.write(bd.to_latex(float_format="%.1f", multirow=True, escape=True,
                            caption=f"Top-1 accuracy (\\%) by task, class"
                                    + (" and illumination condition" if "condition" in es else "")
                                    + f" on the {args.split} set ({', '.join(f'{g}: {len(i)}' for g, i in groups.items())} questions).",
                            label=f"tab:breakdown_{args.split}"))

    # ---- McNemar tests
    tests = []
    for fam in FAMILIES:
        if (fam, "Base") in rows and (fam, "QLoRA") in rows:
            a, b = rows[(fam, "QLoRA")], rows[(fam, "Base")]          # A = QLoRA, B = Base
            a_only, b_only, p = mcnemar(a, b)
            tests.append({"Comparison": f"{fam}: QLoRA vs Base", "Type": "within family",
                          "Acc A (%)": 100 * a.mean(), "Acc B (%)": 100 * b.mean(),
                          "Only A correct": a_only, "Only B correct": b_only, "p": p})
    tuned = [fam for fam in FAMILIES if (fam, "QLoRA") in rows]
    pair = []
    for x, y in itertools.combinations(tuned, 2):
        a, b = rows[(x, "QLoRA")], rows[(y, "QLoRA")]                # A = x, B = y
        a_only, b_only, p = mcnemar(a, b)
        pair.append({"Comparison": f"{x} vs {y} (QLoRA)", "Type": "between QLoRA models",
                     "Acc A (%)": 100 * a.mean(), "Acc B (%)": 100 * b.mean(),
                     "Only A correct": a_only, "Only B correct": b_only, "p": p})
    for group in (tests, pair):
        if group:
            for t, padj in zip(group, holm(np.array([t["p"] for t in group]))):
                t["p (Holm)"] = padj
    mt = pd.DataFrame(tests + pair)
    mt.to_csv(os.path.join(out, f"mcnemar_{args.split}.csv"), index=False, float_format="%.4g")
    tex = mt.assign(**{"p": mt["p"].map(lambda v: f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"),
                       "p (Holm)": mt["p (Holm)"].map(lambda v: f"{v:.1e}" if v < 1e-3 else f"{v:.3f}")})
    with open(os.path.join(out, f"mcnemar_{args.split}.tex"), "w") as f:
        f.write(tex.drop(columns="Type").to_latex(index=False, float_format="%.1f", escape=True,
                caption=f"Exact McNemar tests on paired Top-1 outcomes ({args.split} set). Holm correction is applied "
                        "separately within the base-vs-QLoRA family and the QLoRA pairwise family.",
                label=f"tab:mcnemar_{args.split}"))

    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(bd_out.round(1).to_string())
        print()
        print(mt.round({"Acc A (%)": 1, "Acc B (%)": 1}).to_string(index=False))
    print(f"\nwrote paper/tables/breakdown_{args.split}.* and mcnemar_{args.split}.*")


if __name__ == "__main__":
    main()
