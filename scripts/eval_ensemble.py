"""Ensemble testing: every QLoRA VLM grounds the unseen test frames itself, its boxes are fused with YOLO
(as in Thermal VLM Studio) and the same VLM answers the fall-back questions.

Step 1 (GPU, one process per model, resumable):
    python eval_ensemble.py --ground Qwen2.5-VL-7B --gpu 0
Step 2 (CPU, after the grounding runs):
    python eval_ensemble.py --analyze
Outputs: final-test-results/ensemble_testing/ (CSV, LaTeX, report, visual gallery).
Grounding uses the app's own loader (4-bit), prompt, greedy decoding (512 new tokens) and box parser.
"""
import os
import sys

if "--gpu" in sys.argv:                                   # must happen before torch / unsloth are imported
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1]
elif "--analyze" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
import time  # noqa: E402

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import eval_grounding as eg  # noqa: E402  (imports thermal_vlm_studio as eg.app)

app = eg.app
ROOT = eg.ROOT
CACHE = os.path.join(ROOT, "eval_test", "grounding")
OUT = os.path.join(ROOT, "final-test-results", "ensemble_testing")
ADAPTERS = {
    "Gemma-3-4B": "GEMMA/Thermal-lora_Gemma-4B-2026",
    "Qwen3-VL-4B": "QWEN-4B/Thermal-lora_Qwen-4B-2026",
    "Qwen2.5-VL-7B": "QWEN/Thermal-lora_Qwen-7B-2026",
    "Llama-3.2-11B-Vision": "LLAMA/Thermal-lora_Llama-11B-2026",
    "Pixtral-12B": "PIXTRAL/Thermal-lora_Pixtral-2026",
}
PROMPT = (f"Locate every {app.GROUNDING_CLASSES} in this thermal image and output the bounding box of each one in JSON: "
          '[{"bbox_2d": [x1, y1, x2, y2], "label": "<class>"}]')        # identical to app.detect_vlm


def cache_path(fam):
    return os.path.join(CACHE, f"ground_{fam}.json")


def ground(fam):
    files = list(pd.read_csv(os.path.join(eg.TEST_ROOT, "captions.csv")).file_name)
    path = cache_path(fam)
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [f for f in files if f not in done]
    print(f"[{fam}] {len(done)} cached, {len(todo)} to go", flush=True)
    if not todo:
        return
    print(app.load_model(os.path.join(ROOT, ADAPTERS[fam])), flush=True)
    app.vlm_generate(Image.open(os.path.join(eg.TEST_ROOT, todo[0])).convert("RGB"), "Describe this image.", 8)  # warm-up
    t_start = time.time()
    for i, f in enumerate(todo, 1):
        img = Image.open(os.path.join(eg.TEST_ROOT, f)).convert("RGB")
        t0 = time.perf_counter()
        text, size = app.vlm_generate(img, PROMPT, max_new_tokens=512)
        done[f] = {"text": text, "model_size": size, "img_size": list(img.size), "latency_s": time.perf_counter() - t0}
        if i % 10 == 0 or i == len(todo):
            with open(path + ".tmp", "w") as fh:
                json.dump(done, fh)
            os.replace(path + ".tmp", path)
            rate = (time.time() - t_start) / i
            print(f"[{fam}] {len(done)}/{len(files)} frames | {rate:.1f} s/frame | ETA {rate * (len(todo) - i) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    if "--ground" in sys.argv:
        ground(sys.argv[sys.argv.index("--ground") + 1])
    elif "--analyze" in sys.argv:
        import ensemble_analysis
        ensemble_analysis.main()
    else:
        print(__doc__)
