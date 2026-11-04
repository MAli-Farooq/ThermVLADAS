"""Builds the Base vs LoRA vs QLoRA evaluation notebooks (one per model family).

All notebooks share one fixed question set (eval_sets/eval_set-<split>.csv), so scores are comparable
across Llama-3.2-11B-Vision, Qwen2.5-VL-7B, Qwen3-VL-4B, Gemma-3-4B and Pixtral-12B.

    python build_eval_nbs.py                                # rebuilds all notebooks (clears their outputs)
    python build_eval_nbs.py Thermal-Gemma-4B-Eval.ipynb    # rebuilds only the named notebook(s)
"""
from tv_paths import THERMVLADAS_ROOT, DATASETS_ROOT  # noqa: E402  (edit paths via env vars, see README)
import json
import os
import sys
import textwrap

# python build_eval_nbs.py --test  -> notebooks/testing/lynred_test/*-test.ipynb, preconfigured for the 311-frame unseen test set
TEST_MODE = "--test" in sys.argv or "--split" in sys.argv
TEST_ROOT = DATASETS_ROOT + "/LYNRED/LYNRED_multimodal_detection_V1/detection_dataset/lynred_unseen_test_seq12_14"
# Cross-dataset sets: python build_eval_nbs.py --split c3i -> notebooks/testing/c3i/*-c3i.ipynb
SPLITS = {
    "test": dict(root=TEST_ROOT, extra=""),
    "c3i": dict(root=DATASETS_ROOT + "/C3I Thermal Automotive Dataset/c3i_test_300",
                extra=", max_caption_items=60"),            # no reference captions: 60 for qualitative use only
    "flir": dict(root=DATASETS_ROOT + "/FLIR-V2/flir_test_300",
                 extra=", max_caption_items=60"),           # FLIR ADAS v2 video_thermal_test (held out by the detector)
}
SPLIT = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "test"

MODELS = {
    "Thermal-Llava-Eval.ipynb": dict(
        test_gpu=0,
        label="Llama-3.2-11B-Vision", runs=THERMVLADAS_ROOT + "/LLAMA", tag="Llama-11B-2026",
        base16="unsloth/Llama-3.2-11B-Vision-Instruct", base4="unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit",
        old_qlora="Thermal-lora_Llama-11B-2026"),
    "Thermal-Qwen-7B-Eval.ipynb": dict(
        test_gpu=0,
        label="Qwen2.5-VL-7B", runs=THERMVLADAS_ROOT + "/QWEN", tag="Qwen-7B-2026",
        base16="unsloth/Qwen2.5-VL-7B-Instruct", base4="unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
        old_qlora="Thermal-lora_Qwen-7B-2026"),
    "Thermal-Qwen-4B-Eval.ipynb": dict(
        test_gpu=1,
        label="Qwen3-VL-4B", runs=THERMVLADAS_ROOT + "/QWEN-4B", tag="Qwen-4B-2026",
        base16="unsloth/Qwen3-VL-4B-Instruct", base4="unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit",
        old_qlora="Thermal-lora_Qwen-4B-2026"),
    "Thermal-Gemma-4B-Eval.ipynb": dict(
        test_gpu=1,
        label="Gemma-3-4B", runs=THERMVLADAS_ROOT + "/GEMMA", tag="Gemma-4B-2026",
        base16="unsloth/gemma-3-4b-it", base4="unsloth/gemma-3-4b-it-unsloth-bnb-4bit",
        old_qlora="Thermal-lora_Gemma-4B-2026"),
    "Thermal-Pixtral-12B-Eval.ipynb": dict(
        test_gpu=0,
        label="Pixtral-12B", runs=THERMVLADAS_ROOT + "/PIXTRAL", tag="Pixtral-2026",
        base16="unsloth/Pixtral-12B-2409", base4="unsloth/Pixtral-12B-2409-bnb-4bit",
        old_qlora="Thermal-lora_Pixtral-2026"),
}



def build(nb_name, m):
    ROOT = THERMVLADAS_ROOT
    NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks")
    train_nb = json.load(open(f"{NB}/training/train_Llama-3.2-11B-Vision_LoRA_or_QLoRA.ipynb"))
    src = lambda i: "".join(train_nb["cells"][i]["source"])

    cells = []


    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip("\n").splitlines(keepends=True)})


    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": textwrap.dedent(text).strip("\n").splitlines(keepends=True)})


    md("""
    # Thermal VLM evaluation: Base vs LoRA vs QLoRA (@@LABEL@@)

    Every model answers the **same fixed question set**, built once from the held-out validation block
    (last `val_fraction` of the sorted frames, identical to the training split) and saved to `eval_set.csv`.

    | Model | Base weights | Adapters |
    |---|---|---|
    | `base` | 16-bit | none (zero-shot) |
    | `base-4bit` *(optional)* | 4-bit NF4 | none (isolates the quantization effect) |
    | `lora` | 16-bit | LoRA r=8 |
    | `qlora` | 4-bit NF4 | LoRA r=8 |

    **Paper metrics** (one row per model, `paper_results[model] = {"Top-1 Acc", "BLEU-4", "CIDEr", "ROUGE-L"}`):
    - **Top-1 Acc**: fraction of closed-form questions (count, presence, JSON counts) whose greedy (top-1) answer,
      after parsing, exactly equals the ground truth
    - **BLEU-4 / CIDEr / ROUGE-L**: COCO caption metrics (`pycocoevalcap`) of generated captions vs the reference caption

    Set `eval_split="test"` and the `test_*` paths to score a separate held-out test set; otherwise the validation block is used.

    Detailed metrics:
    - **Counting** (person / car / pole): exact-match accuracy, MAE, parse rate, 95% bootstrap CI
    - **Presence** (yes/no): accuracy
    - **JSON counts**: valid-JSON rate, all-classes exact match, per-class accuracy
    - **Captioning**: BLEU-4, ROUGE-L, CIDEr, METEOR
    - **Efficiency**: VRAM after load, peak VRAM, median latency per answer, tokens/s

    Predictions are cached per model (`<out_dir>/<model>/predictions.csv`), so a model is only re-run if its cache is deleted.
    Run this notebook in the `unsloth_env` kernel.
    """)

    md("## 1. Configuration")
    code('''
    import os
    from dataclasses import dataclass, field
    from typing import Optional

    RUNS = "@@RUNS@@"
    SHARED = "@@ROOTDIR@@/eval_sets"   # one question set for every model family


    def first_existing(*paths):
        for p in paths:
            if os.path.isdir(p):
                return p
        return paths[0]


    @dataclass
    class Config:
        # ---- data (MUST match the training notebook so the validation block is identical) ----
        data_root: str = "@@DATADIR@@/LYNRED/LYNRED_multimodal_detection_V1/detection_dataset/infrared_aligned_tag_captions_base2.0_Model_Updated_Captions"
        captions_csv: str = "captions.csv"
        labels_dir: Optional[str] = None            # YOLO labels; None -> counts parsed from captions
        max_images: Optional[int] = 3000
        val_fraction: float = 0.05
        seed: int = 3407

        # ---- evaluation set size (None = all) ----
        max_caption_items: Optional[int] = None
        max_count_items: Optional[int] = None
        max_presence_items: Optional[int] = None
        max_json_items: Optional[int] = None
        caption_max_new_tokens: int = 160
        short_max_new_tokens: int = 48

        # ---- which split to score: "val" (last val_fraction block of the training data) or "test" ----
        eval_split: str = "val"
        test_data_root: Optional[str] = None        # folder with the held-out test images + captions csv
        test_captions_csv: str = "captions.csv"     # columns: file_name, caption
        test_labels_dir: Optional[str] = None       # YOLO labels for the test images (recommended for counts)
        test_max_images: Optional[int] = None

        out_dir: str = ""                           # default: <RUNS>/eval-base-lora-qlora-<split>
        # Physical GPU to run on; None = the one with the most free memory right now. Only that GPU is made
        # visible, so the model is never split across GPUs (Gemma-3 crashes when split) and busy GPUs used by
        # other programs (e.g. a running Gradio app) are left alone.
        gpu: Optional[int] = None

        # name -> (path or HF id, load_in_4bit, is_adapter)
        models: dict = field(default_factory=lambda: {
            "base":  ("@@BASE16@@", False, False),
            # "base-4bit": ("@@BASE4@@", True, False),
            "lora":  (os.path.join(RUNS, "Thermal-lora-@@TAG@@"), False, True),
            # new QLoRA run if present, else the earlier 4-bit run (same recipe, trained on the 4-bit base)
            "qlora": (first_existing(os.path.join(RUNS, "Thermal-qlora-@@TAG@@"),
                                     os.path.join(RUNS, "@@OLDQLORA@@")), True, True),
        })

        def __post_init__(self):
            if self.eval_split != "val":              # "test" (LYNRED unseen), "c3i", "flir", ...
                assert self.test_data_root, f"set test_data_root for eval_split={self.eval_split!r}"
            self.out_dir = self.out_dir or os.path.join(RUNS, f"eval-base-lora-qlora-{self.eval_split}")


    cfg = Config()                                  # test set: Config(eval_split="test", test_data_root="...", test_labels_dir="...")
    os.makedirs(cfg.out_dir, exist_ok=True)


    def expose_one_gpu(gpu=None):
        """Must run before torch is imported: restricts this kernel to a single physical GPU."""
        import subprocess, sys
        if "torch" in sys.modules:
            print("[WARNING] torch is already imported in this kernel: restart the kernel and run from the top, "
                  "otherwise the GPU choice is ignored")
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        free = {int(i): int(m) / 1024 for i, m in (line.split(",") for line in out.strip().splitlines())}
        gpu = gpu if gpu is not None else max(free, key=free.get)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print("free GPU memory (GB):", {i: round(f, 1) for i, f in free.items()}, f"-> this kernel uses physical GPU {gpu}")


    expose_one_gpu(cfg.gpu)
    print("split:", cfg.eval_split, "| out_dir:", cfg.out_dir)
    for name, (path, q4, adapter) in cfg.models.items():
        status = "found" if (not adapter or os.path.isdir(path)) else "MISSING (will be skipped)"
        print(f"{name:>10}: {'4-bit' if q4 else '16-bit'} | {path} | {status}")

    OBJECTS = {
        "person": {"plural": "people", "synonyms": ["person", "persons", "people", "pedestrian", "pedestrians"]},
        "car":    {"plural": "cars",   "synonyms": ["car", "cars"]},
        "pole":   {"plural": "poles",  "synonyms": ["pole", "poles"]},
    }
    YOLO_ID_TO_NAME = {0: "person", 1: "car", 2: "pole"}
    ''')

    code('''
    from unsloth import FastVisionModel   # import unsloth first

    import re, gc, json, time, random
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    from PIL import Image
    from tqdm.auto import tqdm

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    ''')

    md("## 2. Ground-truth counts and evaluation images (validation block or held-out test set)")
    code(src(8))
    code('''
    def load_frames(root, csv_name, max_images):
        df = pd.read_csv(os.path.join(root, csv_name))
        df["image"] = df["file_name"].map(lambda f: os.path.join(root, f))
        missing = ~df["image"].map(os.path.exists)
        if missing.any():
            print(f"[WARNING] dropping {int(missing.sum())} rows whose image file is missing")
        df = df[~missing].sort_values("file_name").reset_index(drop=True)
        return df.iloc[:max_images].reset_index(drop=True) if max_images else df


    if cfg.eval_split == "val":
        df = load_frames(cfg.data_root, cfg.captions_csv, cfg.max_images)
        df["counts"] = [get_counts(p, c) for p, c in zip(df["image"], df["caption"])]
        n_val = max(1, int(len(df) * cfg.val_fraction))
        val_df = df.iloc[-n_val:].reset_index(drop=True)
    else:
        val_df = load_frames(cfg.test_data_root, cfg.test_captions_csv, cfg.test_max_images)
        if "counts" in val_df.columns:             # human-box counts (JSON); absent class = unknown
            val_df["counts"] = [{k: int(v) for k, v in json.loads(c).items() if k in OBJECTS} for c in val_df["counts"]]
        elif cfg.test_labels_dir:
            val_df["counts"] = [counts_from_yolo(os.path.join(cfg.test_labels_dir, os.path.splitext(os.path.basename(p))[0] + ".txt"))
                                for p in val_df["image"]]
        else:
            val_df["counts"] = [counts_from_caption(c) for c in val_df["caption"]]
        used = pd.read_csv(os.path.join(cfg.data_root, cfg.captions_csv)).sort_values("file_name")
        used = used.iloc[: cfg.max_images] if cfg.max_images else used          # frames the checkpoints trained/validated on
        train_names = set(used["file_name"].map(os.path.basename))
        overlap = val_df["file_name"].map(os.path.basename).isin(train_names).sum()
        if overlap:
            print(f"[WARNING] {overlap} test file names also appear in the training captions csv -- check for leakage")

    print(f"{cfg.eval_split} set: {len(val_df)} images ({val_df['file_name'].iloc[0]} ... {val_df['file_name'].iloc[-1]})")
    for name in OBJECTS:
        print(f"{name:>7}: count known for {sum(name in c for c in val_df['counts'])}/{len(val_df)} images")
    ''')

    md("## 3. Fixed evaluation set\n\nBuilt once and saved; every model answers exactly these questions.")
    code(src(12).split("def make_example")[0])   # question templates + answer helpers from training
    code('''
    def build_eval_set(val_df, rng):
        items = {"caption": [], "count": [], "presence": [], "json": []}
        for row in val_df.itertuples():
            items["caption"].append(dict(image=row.image, object="", gt=row.caption,
                                         question="Write the caption for this thermal image."))
            for name, n in row.counts.items():
                items["count"].append(dict(image=row.image, object=name, gt=n,
                                           question=rng.choice(COUNT_Q).format(p=plural_of(name))))
                items["presence"].append(dict(image=row.image, object=name, gt=int(n > 0),
                                              question=rng.choice(PRESENCE_Q).format(p=plural_of(name), s=name)))
            if len(row.counts) == len(OBJECTS):
                items["json"].append(dict(image=row.image, object="all", gt=json.dumps(row.counts),
                                          question=rng.choice(JSON_Q)))
        caps = {"caption": cfg.max_caption_items, "count": cfg.max_count_items,
                "presence": cfg.max_presence_items, "json": cfg.max_json_items}
        rows = []
        for task, lst in items.items():
            if caps[task] and len(lst) > caps[task]:
                lst = rng.sample(lst, caps[task])
            rows += [{"task": task, **x} for x in lst]
        out = pd.DataFrame(rows)
        out.insert(0, "qid", range(len(out)))
        return out


    os.makedirs(SHARED, exist_ok=True)
    eval_path = os.path.join(SHARED, f"eval_set-{cfg.eval_split}.csv")   # shared by all model families
    if os.path.exists(eval_path):
        eval_set = pd.read_csv(eval_path, keep_default_na=False)
        print("loaded existing", eval_path)
    else:
        eval_set = build_eval_set(val_df, random.Random(cfg.seed))
        eval_set.to_csv(eval_path, index=False)
        print("saved", eval_path)
    print(eval_set["task"].value_counts().to_string())
    print(eval_set.groupby(["task", "object"]).size().to_string())
    ''')

    md("## 4. Answer parsing and metrics")
    code('''
    WORD2NUM = {"no": 0, "none": 0, "zero": 0, **NUMBER_WORDS, "thirteen": 13, "fourteen": 14, "fifteen": 15,
                "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20}
    KEY_ALIASES = {s: name for name, spec in OBJECTS.items() for s in spec["synonyms"] + [spec["plural"]]}


    def parse_count(text):
        m = re.search(r"\\b\\d+\\b", text)
        if m:
            return int(m.group())
        for w in re.findall(r"[a-z]+", text.lower()):
            if w in WORD2NUM:
                return WORD2NUM[w]
        return None


    def parse_yesno(text):
        t = text.strip().lower()
        if t.startswith("yes"):
            return 1
        if t.startswith("no"):
            return 0
        n = parse_count(t)
        return None if n is None else int(n > 0)


    def parse_json_counts(text):
        """Returns {object: int} from the first {...} block (handles ```json fences), or None if invalid."""
        m = re.search(r"\\{.*?\\}", text, flags=re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group())
        except json.JSONDecodeError:
            return None
        out = {}
        for k, v in obj.items():
            name = KEY_ALIASES.get(str(k).strip().lower())
            if name is not None:
                try:
                    out[name] = int(v)
                except (TypeError, ValueError):
                    pass
        return out


    def bootstrap_ci(values, stat=np.mean, n=1000, seed=0):
        values = np.asarray(values, dtype=float)
        if len(values) == 0:
            return (np.nan, np.nan)
        rng = np.random.default_rng(seed)
        boots = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n)]
        return tuple(np.percentile(boots, [2.5, 97.5]))
    ''')
    code('''
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider

    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        meteor_score([["a"]], ["a"])
        HAVE_METEOR = True
    except Exception as e:
        print("METEOR disabled:", e)
        HAVE_METEOR = False


    def _tok(s):
        return re.findall(r"[a-z0-9]+", str(s).lower())


    def caption_metrics(refs, hyps):
        """COCO caption metrics (pycocoevalcap): corpus BLEU-1..4, ROUGE-L, CIDEr; one reference per image."""
        if not any(str(r).strip() for r in refs):          # dataset without reference captions (C3I, FLIR)
            keys = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr"] + (["METEOR"] if HAVE_METEOR else [])
            return {k: float("nan") for k in keys}
        R, H = [_tok(r) for r in refs], [_tok(h) for h in hyps]
        gts = {i: [" ".join(r)] for i, r in enumerate(R)}
        res = {i: [" ".join(h) or "<empty>"] for i, h in enumerate(H)}   # pycocoevalcap rejects empty strings
        bleu_score, _ = Bleu(4).compute_score(gts, res, verbose=0)
        out = {f"BLEU-{k + 1}": float(b) for k, b in enumerate(bleu_score)}   # BLEU-4 = bleu_score[3]
        out["ROUGE-L"] = float(Rouge().compute_score(gts, res)[0])
        out["CIDEr"] = float(Cider().compute_score(gts, res)[0])
        if HAVE_METEOR:
            out["METEOR"] = float(np.mean([meteor_score([r], h) for r, h in zip(R, H)]))
        return out
    ''')

    md("## 5. Run each model (cached)")
    code('''
    def pick_gpu():
        """Index of the visible GPU with the most free memory (normally the only one, see expose_one_gpu)."""
        free = [torch.cuda.mem_get_info(i)[0] / 1024**3 for i in range(torch.cuda.device_count())]
        gpu = int(np.argmax(free))
        print(f"cuda:{gpu} has {free[gpu]:.1f} GB free")
        torch.cuda.set_device(gpu)                  # "cuda", synchronize() and memory stats now refer to this GPU
        return gpu


    def load(path, load_in_4bit, gpu):
        model, tokenizer = FastVisionModel.from_pretrained(path, load_in_4bit=load_in_4bit, device_map={"": gpu})
        FastVisionModel.for_inference(model)
        devices = {p.device for p in model.parameters()}
        assert devices == {torch.device("cuda", gpu)}, f"model is spread over {devices}; free GPU memory and retry"
        return model, tokenizer


    def check_precision(name, model, load_in_4bit, path, is_adapter):
        n4 = sum(1 for m in model.modules() if m.__class__.__name__ == "Linear4bit")
        assert (n4 > 0) == load_in_4bit, f"{name}: expected {'4-bit' if load_in_4bit else '16-bit'} base, found {n4} Linear4bit layers"
        if is_adapter:
            with open(os.path.join(path, "adapter_config.json")) as f:
                base = json.load(f)["base_model_name_or_path"]
            assert ("bnb-4bit" in base) == load_in_4bit, f"{name}: adapter was trained on {base}"
            print(f"{name}: adapter trained on {base}")


    @torch.inference_mode()
    def ask(model, tokenizer, image_path, question, max_new_tokens):
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tokenizer(images=image, text=prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = out[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new, skip_special_tokens=True).strip(), dt, len(new)


    def run_model(name, path, load_in_4bit, is_adapter):
        mdir = os.path.join(cfg.out_dir, name)
        pred_path, info_path = os.path.join(mdir, "predictions.csv"), os.path.join(mdir, "run_info.json")
        if os.path.exists(pred_path) and os.path.exists(info_path):
            print(f"[{name}] cached -> {pred_path}")
            return
        if is_adapter and not os.path.isdir(path):
            print(f"[{name}] SKIPPED: {path} not found (train it first)")
            return
        os.makedirs(mdir, exist_ok=True)

        gpu = pick_gpu()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = load(path, load_in_4bit, gpu)
        check_precision(name, model, load_in_4bit, path, is_adapter)
        vram_load = torch.cuda.max_memory_allocated() / 1024**3

        ask(model, tokenizer, eval_set["image"].iloc[0], "Describe this image.", 8)   # warm-up (not timed)
        rows = []
        for r in tqdm(eval_set.itertuples(), total=len(eval_set), desc=name):
            mnt = cfg.caption_max_new_tokens if r.task == "caption" else cfg.short_max_new_tokens
            text, dt, ntok = ask(model, tokenizer, r.image, r.question, mnt)
            rows.append({"qid": r.qid, "pred_raw": text, "latency_s": dt, "new_tokens": ntok})
        pd.DataFrame(rows).to_csv(pred_path, index=False)

        info = {"model": name, "path": path, "load_in_4bit": load_in_4bit, "adapter": is_adapter,
                "gpu": torch.cuda.get_device_name(gpu), "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "vram_after_load_gb": vram_load,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3}
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
        print(f"[{name}] saved {pred_path} | load {vram_load:.1f} GB | peak {info['peak_vram_gb']:.1f} GB")

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


    for name, (path, q4, adapter) in cfg.models.items():
        run_model(name, path, q4, adapter)
    ''')

    md("## 6. Scores")
    code('''
    def score_model(name):
        mdir = os.path.join(cfg.out_dir, name)
        pred_path = os.path.join(mdir, "predictions.csv")
        if not os.path.exists(pred_path):
            return None, None
        p = eval_set.merge(pd.read_csv(pred_path, keep_default_na=False), on="qid")
        with open(os.path.join(mdir, "run_info.json")) as f:
            info = json.load(f)
        s = {"model": name, "base": "4-bit" if info["load_in_4bit"] else "16-bit", "adapter": "yes" if info["adapter"] else "no"}

        c = p[p.task == "count"].copy()
        c["gt"] = c["gt"].astype(int)
        c["pred"] = c["pred_raw"].map(parse_count)
        c["correct"] = c["pred"] == c["gt"]
        c["abs_err"] = (c["pred"] - c["gt"]).abs()
        s["count_acc"] = c["correct"].mean()
        s["count_acc_lo"], s["count_acc_hi"] = bootstrap_ci(c["correct"])
        s["count_mae"] = c["abs_err"].mean()                  # over parsed answers
        s["count_mae_lo"], s["count_mae_hi"] = bootstrap_ci(c["abs_err"].dropna())
        s["count_parse_rate"] = c["pred"].notna().mean()
        for obj in OBJECTS:
            sub = c[c.object == obj]
            s[f"acc_{obj}"], s[f"mae_{obj}"] = sub["correct"].mean(), sub["abs_err"].mean()

        pr = p[p.task == "presence"].copy()
        pr["pred"] = pr["pred_raw"].map(parse_yesno)
        s["presence_acc"] = (pr["pred"] == pr["gt"].astype(int)).mean()
        s["presence_parse_rate"] = pr["pred"].notna().mean()

        j = p[p.task == "json"].copy()
        if len(j):
            j["pred"] = j["pred_raw"].map(parse_json_counts)
            j["gt_d"] = j["gt"].map(json.loads)
            s["json_valid"] = j["pred"].notna().mean()
            j["correct"] = [pj is not None and all(pj.get(k) == v for k, v in g.items())
                            for pj, g in zip(j["pred"], j["gt_d"])]
            s["json_exact"] = j["correct"].mean()
            for obj in OBJECTS:
                s[f"json_acc_{obj}"] = np.mean([pj is not None and pj.get(obj) == g[obj] for pj, g in zip(j["pred"], j["gt_d"])])

        # Top-1 accuracy: greedy answer exactly correct, pooled over all closed-form questions
        pr["correct"] = pr["pred"] == pr["gt"].astype(int)
        top1 = pd.concat([c["correct"], pr["correct"]] + ([j["correct"]] if len(j) else [])).astype(float)
        s["top1_acc"] = top1.mean()
        s["top1_acc_lo"], s["top1_acc_hi"] = bootstrap_ci(top1)
        s["top1_n"] = len(top1)

        cap = p[p.task == "caption"]
        s.update(caption_metrics(cap["gt"].tolist(), cap["pred_raw"].tolist()))

        s["latency_short_s"] = p.loc[p.task != "caption", "latency_s"].median()
        s["latency_caption_s"] = cap["latency_s"].median()
        s["tokens_per_s"] = p["new_tokens"].sum() / p["latency_s"].sum()
        s["vram_after_load_gb"], s["peak_vram_gb"] = info["vram_after_load_gb"], info["peak_vram_gb"]
        c.to_csv(os.path.join(mdir, "count_scored.csv"), index=False)
        return s, c


    scores, scored_counts = [], {}
    for name in cfg.models:
        s, c = score_model(name)
        if s is None:
            print(f"[{name}] no predictions yet")
            continue
        scores.append(s)
        scored_counts[name] = c

    results = pd.DataFrame(scores).set_index("model")
    results.to_csv(os.path.join(cfg.out_dir, "results_full.csv"))
    pd.set_option("display.precision", 3)
    display(results.T)
    ''')

    md("""## 7. Paper metrics: Top-1 Acc, BLEU-4, CIDEr, ROUGE-L

    `paper_results[model_name]` has the same structure as the paper script; values are raw fractions (CIDEr unscaled).
    The table shows them x100, as is standard for COCO caption metrics.""")
    code('''
    paper_results = {}
    for model_name, r in results.iterrows():
        paper_results[model_name] = {
            "Top-1 Acc": float(r["top1_acc"]),
            "BLEU-4": float(r["BLEU-4"]),
            "CIDEr": float(r["CIDEr"]),
            "ROUGE-L": float(r["ROUGE-L"]),
        }

    with open(os.path.join(cfg.out_dir, "paper_results.json"), "w") as f:
        json.dump({"split": cfg.eval_split, "n_images": int(eval_set["image"].nunique()),
                   "n_top1_questions": int(results["top1_n"].iloc[0]), "n_captions": int((eval_set.task == "caption").sum()),
                   "results": paper_results}, f, indent=2)

    LABELS = {"base": "Base (zero-shot)", "base-4bit": "Base 4-bit (zero-shot)", "lora": "LoRA", "qlora": "QLoRA"}
    paper_table = pd.DataFrame(paper_results).T.mul(100)
    paper_table.insert(1, "Top-1 95% CI", [f"[{100*r.top1_acc_lo:.1f}, {100*r.top1_acc_hi:.1f}]" for r in results.itertuples()])
    paper_table.index = [LABELS.get(n, n) for n in paper_table.index]
    paper_table.index.name = "Model"
    display(paper_table.round(2))

    paper_table.round(2).to_csv(os.path.join(cfg.out_dir, "table_paper_metrics.csv"))
    with open(os.path.join(cfg.out_dir, "table_paper_metrics.tex"), "w") as f:
        f.write(paper_table.to_latex(escape=True, float_format="%.2f",
                                     caption=f"@@LABEL@@: Base vs LoRA vs QLoRA on the thermal {cfg.eval_split} set "
                                             f"(Top-1 Acc in %; BLEU-4, CIDEr, ROUGE-L x100).",
                                     label="tab:base_lora_qlora_@@TAGLOW@@"))
    print("saved paper_results.json and table_paper_metrics.{csv,tex} to", cfg.out_dir)
    ''')

    md("## 8. Detailed tables (CSV + LaTeX)")
    code('''
    def fmt_ci(v, lo, hi, pct=False):
        if pd.isna(v):
            return "--"
        k = 100 if pct else 1
        return f"{v*k:.1f} [{lo*k:.1f}, {hi*k:.1f}]" if pct else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


    def col(k):
        return results[k] if k in results else pd.Series(np.nan, index=results.index)


    main = pd.DataFrame({
        "Base": results["base"],
        "Adapter": results["adapter"],
        "Top-1 Acc. (%)": [fmt_ci(r.top1_acc, r.top1_acc_lo, r.top1_acc_hi, pct=True) for r in results.itertuples()],
        "Count Acc. (%)": [fmt_ci(r.count_acc, r.count_acc_lo, r.count_acc_hi, pct=True) for r in results.itertuples()],
        "Count MAE": [fmt_ci(r.count_mae, r.count_mae_lo, r.count_mae_hi) for r in results.itertuples()],
        "Presence Acc. (%)": (100 * results["presence_acc"]).round(1),
        "JSON valid (%)": (100 * col("json_valid")).round(1),
        "JSON exact (%)": (100 * col("json_exact")).round(1),
    }, index=results.index)

    per_class = pd.concat({obj: pd.DataFrame({"Acc. (%)": (100 * col(f"acc_{obj}")).round(1),
                                              "MAE": col(f"mae_{obj}").round(2)}) for obj in OBJECTS}, axis=1)

    cap_cols = [c for c in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "CIDEr"] if c in results]
    captions = (results[cap_cols] * 100).round(1)

    eff = pd.DataFrame({
        "VRAM load (GB)": results["vram_after_load_gb"].round(1),
        "Peak VRAM (GB)": results["peak_vram_gb"].round(1),
        "Latency short (s)": results["latency_short_s"].round(2),
        "Latency caption (s)": results["latency_caption_s"].round(2),
        "Tokens/s": results["tokens_per_s"].round(1),
    })

    for title, t in [("main", main), ("per_class", per_class), ("captions", captions), ("efficiency", eff)]:
        print(f"\\n=== {title} ===")
        display(t)
        t.to_csv(os.path.join(cfg.out_dir, f"table_{title}.csv"))
        with open(os.path.join(cfg.out_dir, f"table_{title}.tex"), "w") as f:
            f.write(t.to_latex(escape=True, na_rep="--", float_format="%.2f"))
    print("\\ntables saved to", cfg.out_dir)
    ''')

    md("## 9. Plots")
    code('''
    COLORS = {"base": "#8c8c8c", "base-4bit": "#bdbdbd", "lora": "tab:blue", "qlora": "tab:orange"}
    names = list(results.index)
    objs = list(OBJECTS)


    def grouped(ax, keys, labels, scale=1, title="", ylabel="", ylim=None):
        w = 0.8 / len(names)
        x = np.arange(len(keys))
        for i, n in enumerate(names):
            vals = [results.loc[n, k] * scale if k in results else np.nan for k in keys]
            b = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, label=n, color=COLORS.get(n))
            ax.bar_label(b, fmt="%.1f" if scale == 100 else "%.2f", fontsize=7, padding=1)
        ax.set_xticks(x, labels)
        ax.set(title=title, ylabel=ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3, axis="y")


    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    grouped(ax[0, 0], ["count_acc"] + [f"acc_{o}" for o in objs], ["all"] + objs, 100, "Count exact-match accuracy", "%", (0, 105))
    grouped(ax[0, 1], ["count_mae"] + [f"mae_{o}" for o in objs], ["all"] + objs, 1, "Count MAE (lower is better)", "objects / image")
    grouped(ax[0, 2], ["top1_acc", "presence_acc", "json_valid", "json_exact"], ["Top-1", "presence", "JSON valid", "JSON exact"], 100,
            "Top-1, presence and JSON accuracy", "%", (0, 105))
    grouped(ax[1, 0], cap_cols, cap_cols, 100, "Caption metrics (x100)", "score")
    grouped(ax[1, 1], ["vram_after_load_gb", "peak_vram_gb"], ["after load", "peak"], 1, "GPU memory", "GB")
    grouped(ax[1, 2], ["latency_short_s", "latency_caption_s"], ["short answer", "caption"], 1, "Median latency", "s")
    ax[0, 0].legend()
    plt.suptitle(f"@@LABEL@@, thermal {cfg.eval_split} set: base vs LoRA vs QLoRA", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "base_lora_qlora_summary.png"), dpi=150)
    plt.show()

    # predicted vs true counts per model
    fig, ax = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5), sharex=True, sharey=True)
    for a, n in zip(np.atleast_1d(ax), names):
        ok = scored_counts[n].dropna(subset=["pred"])
        jit = np.random.default_rng(0).uniform(-0.15, 0.15, size=(len(ok), 2))
        for o in objs:
            m = (ok["object"] == o).values
            a.scatter(ok["gt"][m] + jit[m, 0], ok["pred"][m] + jit[m, 1], alpha=0.5, label=o, s=14)
        top = max(1, ok["gt"].max() if len(ok) else 1) + 1
        a.plot([0, top], [0, top], "k--", lw=1)
        a.set(title=f"{n}: acc {results.loc[n, 'count_acc']:.2f}", xlabel="true count", ylabel="predicted", ylim=(-0.5, top + 2))
        a.grid(alpha=0.3)
    np.atleast_1d(ax)[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "count_scatter.png"), dpi=150)
    plt.show()
    ''')

    md("## 10. Qualitative side-by-side (from cached predictions)")
    code('''
    preds = {n: pd.read_csv(os.path.join(cfg.out_dir, n, "predictions.csv"), keep_default_na=False).set_index("qid")["pred_raw"]
             for n in names}
    rng_q = random.Random(cfg.seed)
    for img in rng_q.sample(sorted(eval_set["image"].unique()), 6):
        plt.figure(figsize=(6, 4.5))
        plt.imshow(Image.open(img).convert("RGB"))
        plt.axis("off")
        plt.title(os.path.basename(img))
        plt.show()
        for r in eval_set[eval_set.image == img].itertuples():
            print(f"[{r.task}] Q: {r.question}\\n   GT: {str(r.gt)[:200]}")
            for n in names:
                print(f"   {n:>9}: {preds[n][r.qid][:200]}")
            print()
    ''')

    nb = {"cells": cells, "metadata": train_nb["metadata"], "nbformat": 4, "nbformat_minor": 5}
    for c in nb["cells"]:
        c.pop("id", None)
    text = json.dumps(nb, indent=1)
    for k, v in {"@@LABEL@@": m["label"], "@@RUNS@@": m["runs"], "@@TAG@@": m["tag"], "@@TAGLOW@@": m["tag"].lower(),
                 "@@BASE16@@": m["base16"], "@@ROOTDIR@@": THERMVLADAS_ROOT, "@@DATADIR@@": DATASETS_ROOT, "@@BASE4@@": m["base4"], "@@OLDQLORA@@": m["old_qlora"]}.items():
        text = text.replace(k, v)
    assert "@@" not in text
    out_path = f"{NB}/validation/{nb_name}"
    if TEST_MODE:                                   # copy configured for the unseen LYNRED test set
        old = 'cfg = Config()  '
        assert old in text
        sp = SPLITS[SPLIT]
        text = text.replace(old, f'cfg = Config(eval_split=\\"{SPLIT}\\", test_data_root=\\"{sp["root"]}\\", gpu={m["test_gpu"]}{sp["extra"]})  ', 1)
        sub = {"test": "lynred_test"}.get(SPLIT, SPLIT)
        os.makedirs(f"{NB}/testing/{sub}", exist_ok=True)
        out_path = f"{NB}/testing/{sub}/" + nb_name.replace(".ipynb", f"-{SPLIT}.ipynb")
    open(out_path, "w").write(text)
    print("wrote", out_path, "with", len(cells), "cells")


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--") and a not in SPLITS]
    for nb_name, m in MODELS.items():
        if not names or nb_name in names:
            build(nb_name, m)
