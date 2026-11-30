
# ThermVLADAS — Grounded Vision-Language Understanding for LWIR Driving Scenes

<p align="center">
  <img src="images/social-preview-visual.png" alt="Thermal detections from the LYNRED, C3I and FLIR ADAS test sets" width="100%">
</p>


Code for adapting vision-language models (VLMs) to long-wave infrared (LWIR) thermal driving scenes,
combining them with a thermal YOLO detector in a **dual pathway**, evaluating every configuration on three
thermal test sets, and running the result in an interactive tool, **Thermal VLM Studio**.

**Project page:** <https://mali-farooq.github.io/ThermVLADAS/>

- **Models:** five VLM backbones (Llama-3.2-11B-Vision, Qwen2.5-VL-7B, Qwen3-VL-4B, Gemma-3-4B, Pixtral-12B).
  Each is fine-tuned with one identical **QLoRA** recipe: a 4-bit NF4 frozen base, LoRA r = 8, α = 16.
- **Dual pathway:** counting and presence questions are answered **deterministically from detector boxes**;
  the adapted VLM answers everything else.
- **Evaluation:**
  - unseen LYNRED sequences (311 frames);
  - C3I (300 frames);
  - FLIR ADAS v2 test videos (300 frames).
  
  It uses shared question sets, bootstrap confidence intervals and exact McNemar tests with Holm correction.

> Intensity values in this code are **relative 8-bit intensities**, not calibrated temperatures.
> The tool is a research prototype for driver situational awareness. It does not control a vehicle and is
> not validated for safety-critical use.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Installation](#2-installation)
3. [Datasets](#3-datasets)
4. [Set your paths](#4-set-your-paths)
5. [Fine-tuning the VLMs](#5-fine-tuning-the-vlms)
6. [Validation](#6-validation)
7. [Testing on the held-out and public test sets](#7-testing-on-the-held-out-and-public-test-sets)
8. [Thermal VLM Studio (interactive testing)](#8-thermal-vlm-studio-interactive-testing)
9. [Unit tests](#9-unit-tests)
10. [Reference results](#10-reference-results)
11. [Troubleshooting](#11-troubleshooting)
12. [Citation](#12-citation)

---

## 1. Repository layout

```
ThermVLADAS-code/
├── README.md                  this file
├── requirements.txt           pinned Python dependencies
├── scripts/
│   ├── tv_paths.py            shared paths (overridable with environment variables)
│   ├── set_paths.py           writes your paths into the notebooks and question sets
│   ├── prepare_data.py        builds the training folder and the 3 test sets from the original datasets
│   ├── improve_captions.py    optional: rebuilds grounded captions from LYNRED metadata + human boxes
│   ├── build_eval_nbs.py      regenerates the validation / testing notebooks
│   ├── compare_all_models.py  cross-model table after validation or testing
│   ├── eval_grounding.py      YOLO detection + dual-pathway answering (uses the Studio's own functions)
│   ├── eval_ensemble.py       per-VLM grounding + ensemble (YOLO + VLM boxes)
│   ├── ensemble_analysis.py   statistics for the ensemble study (called by eval_ensemble.py --analyze)
│   ├── paper_analysis.py      per-task breakdown and McNemar tests
│   ├── record_test_results.py final LYNRED test records (CSV, LaTeX, text report)
│   ├── record_c3i_results.py  final C3I / FLIR records
│   ├── make_visual_vqa.py     60-case visual VQA galleries
│   └── thermal_vlm_studio.py  Thermal VLM Studio (Gradio app)
├── notebooks/
│   ├── training/              one fine-tuning notebook per backbone (+ LoRA-vs-QLoRA notebook)
│   ├── validation/            Base vs LoRA vs QLoRA on the validation block
│   └── testing/
│       ├── lynred_test/       unseen LYNRED sequences 12 + 14
│       ├── c3i/               C3I cross-dataset test
│       └── flir/              FLIR ADAS v2 cross-dataset test
├── data/lynred_captions/      training captions (original + grounded) for the LYNRED frames
├── test_sets/                 manifests of the 3 test sets (file lists, counts, boxes, README); no images
├── eval_sets/                 the fixed question sets every model is scored on
├── weights/
│   └── flir_yolov8n_finetuned.pt   thermal YOLOv8n detector (person, bicycle, car, dog)
├── results/                   the paper's result tables (CSV / LaTeX / text)
└── tests/                     CPU-only unit tests
```

The VLM adapter checkpoints (75–143 MB each) are **not** in this repository. They are published separately in
the [ThermVLADAS collection on Hugging Face](https://huggingface.co/collections/MAli-Farooq/thermvladas-6aec6f17c6db9fcb656cb555).
You can also train them with section 5. Place the adapters in the folders listed in
[Checkpoint layout](#checkpoint-layout).

> **Note:** the Llama-3.2-11B-Vision adapter is not released because of licence restrictions. The Llama 3.2
> Community License does not grant rights to its multimodal models to individuals or companies based in the
> European Union. The Llama results are reported in the paper, and the adapter can be reproduced with
> `notebooks/training/train_Llama-3.2-11B-Vision.ipynb`.

---

## 2. Installation

**Requirements**
- Linux.
- Python **3.11**.
- An NVIDIA GPU with a recent driver.
- Disk: about 20 GB for the base models in the Hugging Face cache, plus the datasets.

All experiments ran on NVIDIA RTX A6000 (48 GB) GPUs. The 4-bit (QLoRA) models fit on one such GPU. The
16-bit baselines of the 11B/12B models need most of it.

**Step 1: create an environment**
```bash
conda create -n thermvladas python=3.11 -y
conda activate thermvladas
```

**Step 2: install PyTorch for your CUDA version.** The paper used torch 2.11.0 with CUDA 13.0. Pick the
matching command from <https://pytorch.org/get-started/locally/>, for example:
```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

**Step 3: install the remaining dependencies**
```bash
pip install -r requirements.txt
```

**Step 4: check the installation**
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import unsloth, transformers, ultralytics, gradio; print('ok')"
```

**Step 5: log in to Hugging Face.** Some base models (Llama 3.2 Vision, Gemma 3) are gated: accept their
licences on the model pages first, then log in.
```bash
huggingface-cli login
```

---

## 3. Datasets

Download the datasets from their owners and accept their licences. **No images are redistributed here.**

| Dataset | Used for | Where to get it |
|---|---|---|
| LYNRED Mobility Dataset V1 (`LYNRED_multimodal_detection_V1`) | training, validation, unseen test | LYNRED |
| C3I Thermal Automotive Dataset (NUIG) | cross-dataset test | C3I / University of Galway |
| Teledyne FLIR ADAS v2 | cross-dataset test (detector held-out videos) | Teledyne FLIR (registration form) |

Put them under one folder (`/data/thermal` in the examples) with this layout:

```
/data/thermal/
├── LYNRED/LYNRED_multimodal_detection_V1/detection_dataset/
│   ├── infrared/              image_00000001.png ...
│   └── metadata/              ir_train.json, ir_test.json, ...
├── C3I Thermal Automotive Dataset/
│   └── extracted_annotated/   (unpacked "Annotated Data.7z": Daytime-M1/, Daytime-M2/, ...)
└── FLIR-V2/FLIR_ADAS_v2/
    └── video_thermal_test/    data/, index.json, ...
```

Then build the training folder and the three test sets. Frames are copied (or symlinked) from your
downloads and match the paper's sets exactly:

```bash
python scripts/prepare_data.py --datasets /data/thermal
```

This creates:
- `.../detection_dataset/infrared_aligned_tag_captions_base2.0_Model_Updated_Captions/`: training frames and `captions.csv`.
- `.../detection_dataset/lynred_unseen_test_seq12_14/`: 311 frames from sequences 12 and 14. These are official test-split frames that were never used for training.
- `C3I Thermal Automotive Dataset/c3i_test_300/`: 300 frames (day / evening / night; roadside and vehicle-mounted).
- `FLIR-V2/flir_test_300/`: 300 frames from `video_thermal_test` (night fog, night rain, day, dawn).

Each test set has a `README.md` describing how it was sampled and annotated.

*Optional:* rebuild grounded captions from LYNRED metadata and human boxes. The original captions are noisy:
day frames captioned as night, people missed, and tagger lists appended.
```bash
python scripts/improve_captions.py --show 5
python scripts/improve_captions.py --export-dir /data/thermal/LYNRED/LYNRED_multimodal_detection_V1/detection_dataset/infrared_aligned_grounded_captions
```

---

## 4. Set your paths

The scripts read three environment variables. Put them in your shell profile or set them per session:

```bash
export THERMVLADAS_ROOT=$PWD                 # this repository: checkpoints, eval_sets/, results
export THERMVLADAS_DATA=/data/thermal        # the datasets folder from section 3
export THERMVLADAS_YOLO=$PWD/weights/flir_yolov8n_finetuned.pt   # optional (this is the default)
```

The notebooks and question sets contain the placeholders `/path/to/ThermVLADAS` and `/path/to/datasets`.
Replace them once:

```bash
python scripts/set_paths.py --datasets /data/thermal              # --root defaults to this repository
```

`set_paths.py` remembers the last values, so you can run it again whenever you move the data.

### Checkpoint layout

Training writes adapters under `$THERMVLADAS_ROOT/<FAMILY>/`. The evaluation notebooks, scripts and the
Studio look for them here:

| Backbone | Folder | QLoRA adapter used in the paper |
|---|---|---|
| Llama-3.2-11B-Vision | `LLAMA/` | `Thermal-lora_Llama-11B-2026` |
| Qwen2.5-VL-7B | `QWEN/` | `Thermal-lora_Qwen-7B-2026` |
| Qwen3-VL-4B | `QWEN-4B/` | `Thermal-lora_Qwen-4B-2026` |
| Gemma-3-4B | `GEMMA/` | `Thermal-lora_Gemma-4B-2026` |
| Pixtral-12B | `PIXTRAL/` | `Thermal-lora_Pixtral-2026` |

The name `Thermal-lora_*` is historical: these adapters were trained on 4-bit bases, so they are QLoRA.

---

## 5. Fine-tuning the VLMs

```bash
jupyter lab notebooks/training/
```

| Notebook | Backbone |
|---|---|
| `train_Llama-3.2-11B-Vision.ipynb` | Llama-3.2-11B-Vision |
| `train_Qwen2.5-VL-7B.ipynb` | Qwen2.5-VL-7B |
| `train_Qwen3-VL-4B.ipynb` | Qwen3-VL-4B |
| `train_Gemma-3-4B.ipynb` | Gemma-3-4B |
| `train_Pixtral-12B.ipynb` | Pixtral-12B |
| `train_Llama-3.2-11B-Vision_LoRA_or_QLoRA.ipynb` | Llama, with `finetune_method = "lora"` (16-bit base) or `"qlora"` (4-bit base) |

Each notebook does the following, top to bottom:
1. Sets the **`Config`** (first code cell). Defaults reproduce the paper:
   - `max_images=3000`, `val_fraction=0.05` (the last 5 % of the sorted frames form a *block* validation split, which avoids near-duplicate leakage);
   - `qa_per_image=2`, `epochs=1`, `batch_size=1`, `grad_accum=4`;
   - `learning_rate=2e-4`, `lora_r=8`, `lora_alpha=16`, `seed=3407`.
2. Builds training examples: captions, plus synthetic counting, presence, multi-object and JSON-count questions for **person, car and pole**. Counts come from the captions, or from YOLO-format labels if you set `labels_dir`.
3. Loads the base model in 4-bit and attaches LoRA adapters.
4. Trains with supervised fine-tuning and plots the training and validation curves.
5. Runs a quick counting check on validation questions.
6. Saves the adapter.

**Where the adapter goes:**
- In the per-backbone notebooks, `output_dir` (checkpoints) and `save_dir` (final adapter) are relative to the notebook's working directory. Move the final adapter into the matching folder from the [Checkpoint layout](#checkpoint-layout), or set `save_dir` to that path before training.
- The LoRA/QLoRA notebook writes to `<runs_root>/Thermal-<method>-<run_tag>` directly.

Only run one notebook per GPU. If a GPU is shared, choose it before importing torch, for example
`os.environ["CUDA_VISIBLE_DEVICES"] = "0"`.

---

## 6. Validation

The validation notebooks compare **zero-shot base (16-bit)**, **LoRA (16-bit base)** and **QLoRA (4-bit
base)** on the validation block of each backbone, using one shared question set
(`eval_sets/eval_set-val.csv`).

```bash
jupyter lab notebooks/validation/
```

Run `Thermal-<Backbone>-Eval.ipynb` from top to bottom. Adapters that are missing are reported and
skipped.

**Metrics:**
- Top-1 accuracy;
- counting, presence and JSON exact match;
- count MAE;
- caption BLEU-4, CIDEr and ROUGE-L;
- latency and GPU memory.

Outputs go to `$THERMVLADAS_ROOT/<FAMILY>/eval-base-lora-qlora-val/` (`results_full.csv`, `predictions.csv` per model, plots).

Compare all backbones:
```bash
python scripts/compare_all_models.py                 # -> eval_sets/all_models_val.{csv,tex,png}
python scripts/paper_analysis.py --split val
```

Validation counts are parsed from captions, so they overstate counting ability. Report the test sets in section 7.

---

## 7. Testing on the held-out and public test sets

### 7.1 VLMs alone (zero-shot vs QLoRA)

```bash
jupyter lab notebooks/testing/
```

| Folder | Test set | Questions |
|---|---|---|
| `lynred_test/` | unseen LYNRED sequences 12 + 14 (311 frames, human-box counts for person / car) | 1,188 |
| `c3i/` | C3I, 300 frames, person / car / pole, JSON counts | 1,800 |
| `flir/` | FLIR ADAS v2 test videos, 300 frames, person / car | 1,200 |

Run `Thermal-<Backbone>-Eval-<split>.ipynb` for each backbone. Results go to
`$THERMVLADAS_ROOT/<FAMILY>/eval-base-lora-qlora-<split>/`.

You can regenerate the notebooks at any time, for example after changing paths. This clears their outputs.
```bash
python scripts/build_eval_nbs.py                      # validation notebooks
python scripts/build_eval_nbs.py --test               # LYNRED test notebooks
python scripts/build_eval_nbs.py --split c3i          # C3I notebooks
python scripts/build_eval_nbs.py --split flir         # FLIR notebooks
python scripts/build_eval_nbs.py --split flir Thermal-Qwen-4B-Eval.ipynb   # one backbone only
```

### 7.2 Detector and dual pathway (YOLO + VLM)

These scripts import the Studio's own detection and answering functions, so what is evaluated is exactly
what the tool runs.

```bash
# YOLO detection + dual-pathway answering on the LYNRED test set (CPU is enough for YOLO)
CUDA_VISIBLE_DEVICES="" python scripts/eval_grounding.py

# add VLM grounding + ensemble for one adapter (GPU)
python scripts/eval_grounding.py --vlm QWEN-4B/Thermal-lora_Qwen-4B-2026
```

### 7.3 Ensemble: each VLM grounds itself

```bash
python scripts/eval_ensemble.py --ground Qwen3-VL-4B --gpu 0       # repeat per backbone
python scripts/eval_ensemble.py --analyze                          # statistics, CPU only
```
Writes to `$THERMVLADAS_ROOT/final-test-results/ensemble_testing/`.

### 7.4 Final records, statistics and visual galleries

Run these after the testing notebooks of section 7.1 have finished for all backbones:

```bash
python scripts/compare_all_models.py --split test
python scripts/paper_analysis.py --split test
python scripts/record_test_results.py                       # LYNRED -> final-test-results/
python scripts/record_c3i_results.py                        # C3I    -> final-test-results/c3i/
python scripts/record_c3i_results.py --split flir           # FLIR   -> final-test-results/flir/
python scripts/make_visual_vqa.py --split test              # 60-case galleries (also --split c3i / flir)
```

Each record folder holds CSV and LaTeX tables and a plain-text report:
- Top-1 with bootstrap 95 % CIs;
- per-task breakdown;
- count bias by true count;
- McNemar tests (QLoRA vs base; dual vs each single pathway);
- detection precision and recall;
- latency and memory.

---

## 8. Thermal VLM Studio (interactive testing)

```bash
python scripts/thermal_vlm_studio.py
# open http://127.0.0.1:7860
```

Options (environment variables):
- `STUDIO_HOST=0.0.0.0` makes the app reachable from other machines on your network. It is local only by default.
- `STUDIO_PORT=7861` changes the port.
- `THERMVLADAS_YOLO=...` uses other detector weights.

**What to try:**
1. **Load a model.** Pick an adapter from the dropdown (paths from the [Checkpoint layout](#checkpoint-layout)) and click *Load model*. The YOLO detector loads by itself.
2. **Find objects.** Upload a thermal frame (for example from `lynred_unseen_test_seq12_14/`) and choose an object finder:
   - *YOLO detector* takes about 0.1 s;
   - *VLM grounding* uses the VLM's own boxes;
   - *Ensemble* fuses YOLO and VLM boxes with class-normalized IoU suppression.
3. **Explore the tabs:**
   - *Objects*: per-object table with relative intensity statistics, exportable as CSV;
   - *Object inspector*: crop, heatmap, histogram;
   - *Scene thermal*: scene heatmap and per-class distributions.
4. **Ask the model.** Whole-scene counting, presence and JSON questions (for example "How many people are visible?") are answered **from the detections** and labelled as such. Other questions, and questions about a selected object, go to the VLM.
5. **Batch folder.** Run an object finder over a folder and export one CSV row per frame.
6. **Live camera.** Run the YOLO detector on a webcam stream at about 2.5 fps for display. The VLM is not run on the live stream.

**Grounding coordinates:** Qwen3-VL returns grounding boxes on a 0–1000 grid. The app rescales them
accordingly.

---

## 9. Unit tests

CPU only; they need no GPU and no model:
```bash
python -m pytest -q tests/
```

---

## 10. Reference results

`results/` contains the tables reported in the paper:

| Path | Test set |
|---|---|
| `results/` (top level) | LYNRED unseen test |
| `results/c3i/` | C3I |
| `results/flir/` | FLIR ADAS v2 |
| `results/ensemble_testing/` | ensemble study |
| `results/cross_dataset_summary.csv` | all three test sets side by side |

Your own runs are written to `$THERMVLADAS_ROOT/final-test-results/` and can be compared with these
reference tables.

Main findings:
- **QLoRA vs zero-shot:**
  - QLoRA removes zero-shot hedging and improves presence accuracy.
  - The adapted VLMs under-count dense scenes, because the training captions mention only salient objects.
  - Across datasets, QLoRA helps the hedging models (Gemma, Pixtral) but can hurt the strongest zero-shot model (Qwen3-VL-4B).
- **Dual pathway vs single pathways:**
  - The dual pathway is significantly better than the adapted VLM alone on every dataset and backbone (15 of 15).
  - It also beats the detector alone on LYNRED.
  - On FLIR, the detector's own sensor, the detector alone is best.
- **Ensemble:** fine-tuning erased box grounding in several backbones. Only Qwen3-VL-4B keeps useful grounding. Its ensemble with YOLO is not significantly better than YOLO + fallback.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` at import | Unsloth probes every visible GPU. Expose a free one: `export CUDA_VISIBLE_DEVICES=1`. |
| Gemma-3 crash with tensors on `cuda:0` and `cuda:1` | Load on a single GPU (`device_map={"": 0}`; the evaluation notebooks already do this). |
| `FileNotFoundError: /path/to/...` | Run `python scripts/set_paths.py --datasets <your datasets folder>` (section 4). |
| Adapter shown as `MISSING (will be skipped)` | Put the adapter in the folder from the [Checkpoint layout](#checkpoint-layout). |
| Gated model download fails (Llama, Gemma) | Accept the licence on Hugging Face, then `huggingface-cli login`. |
| Pixtral tokenizer regex warning | Harmless, it comes from the upstream tokenizer. |
| Studio not reachable from another machine | Start it with `STUDIO_HOST=0.0.0.0` (only on a trusted network). |

---

## 12. Citation

```bibtex
@article{thermvladas2026,
  title   = {ThermVLADAS: Hybrid Vision–Language and Detector Ensembling for Thermal Scene Understanding in Autonomous Driving},
  author  = {Muhammad Ali Farooq, Fatima Khalid, and Peter Corcoran},
  journal = {[IEEE Transactions Journal]},
  year    = {2026}
}
```

Please also cite the datasets (LYNRED Mobility Dataset V1, C3I Thermal Automotive Dataset, Teledyne FLIR
ADAS v2) and respect their licences. The base VLMs are subject to their own licences.

**License:** [add your licence here, e.g. MIT or Apache-2.0]
