"""Builds the training folder and the three test sets from the original public datasets.

Images are not redistributed in this repository; only manifests (file lists, captions, counts, boxes).
This script copies the listed frames out of your downloads, so the result is identical to the paper's sets.

Expected layout under --datasets (the names the notebooks and scripts use):
    LYNRED/LYNRED_multimodal_detection_V1/detection_dataset/infrared/image_XXXXXXXX.png
    C3I Thermal Automotive Dataset/extracted_annotated/<set>/...        (unpacked "Annotated Data.7z")
    FLIR-V2/FLIR_ADAS_v2/video_thermal_test/data/video-*.jpg

Usage:
    python scripts/prepare_data.py --datasets /data/thermal              # everything that is available
    python scripts/prepare_data.py --datasets /data/thermal --only lynred
"""
import argparse
import os
import shutil

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LYNRED_DET = "LYNRED/LYNRED_multimodal_detection_V1/detection_dataset"
TRAIN_DIR = f"{LYNRED_DET}/infrared_aligned_tag_captions_base2.0_Model_Updated_Captions"


def copy_frames(df, src_of, dst_dir, link=False):
    os.makedirs(dst_dir, exist_ok=True)
    missing = 0
    for _, r in df.iterrows():
        src, dst = src_of(r), os.path.join(dst_dir, r["file_name"])
        if not os.path.exists(src):
            missing += 1
            continue
        if os.path.lexists(dst):
            continue
        os.symlink(src, dst) if link else shutil.copy2(src, dst)
    return len(df) - missing, missing


def copy_manifest(name, dst_dir):
    for f in os.listdir(f"{REPO}/test_sets/{name}"):
        shutil.copy2(f"{REPO}/test_sets/{name}/{f}", dst_dir)


def lynred(root):
    infrared = f"{root}/{LYNRED_DET}/infrared"
    if not os.path.isdir(infrared):
        return print(f"[LYNRED] skipped: {infrared} not found")
    # training folder: frames + the captions the released checkpoints were trained on (symlinks, no extra disk)
    cap = pd.read_csv(f"{REPO}/data/lynred_captions/captions.csv")
    ok, miss = copy_frames(cap, lambda r: f"{infrared}/{r['file_name']}", f"{root}/{TRAIN_DIR}", link=True)
    for f in ["captions.csv", "captions_grounded.csv", "caption_audit.json"]:
        shutil.copy2(f"{REPO}/data/lynred_captions/{f}", f"{root}/{TRAIN_DIR}/{f}")
    print(f"[LYNRED] training folder: {ok} frames linked, {miss} missing -> {root}/{TRAIN_DIR}")
    # unseen test set (official test split, sequences 12 and 14)
    name, dst = "lynred_unseen_test_seq12_14", f"{root}/{LYNRED_DET}/lynred_unseen_test_seq12_14"
    df = pd.read_csv(f"{REPO}/test_sets/{name}/captions.csv")
    ok, miss = copy_frames(df, lambda r: f"{infrared}/{r['file_name']}", dst)
    copy_manifest(name, dst)
    print(f"[LYNRED] unseen test set: {ok} frames, {miss} missing -> {dst}")


def c3i(root):
    base = f"{root}/C3I Thermal Automotive Dataset"
    if not os.path.isdir(f"{base}/extracted_annotated"):
        return print(f"[C3I] skipped: {base}/extracted_annotated not found (unpack 'Annotated Data.7z' there)")
    name, dst = "c3i_test_300", f"{base}/c3i_test_300"
    df = pd.read_csv(f"{REPO}/test_sets/{name}/captions.csv")
    ok, miss = copy_frames(df, lambda r: f"{base}/extracted_annotated/{r['source_image']}", dst)
    copy_manifest(name, dst)
    print(f"[C3I] test set: {ok} frames, {miss} missing -> {dst}")


def flir(root):
    base = f"{root}/FLIR-V2"
    if not os.path.isdir(f"{base}/FLIR_ADAS_v2/video_thermal_test"):
        return print(f"[FLIR] skipped: {base}/FLIR_ADAS_v2/video_thermal_test not found")
    name, dst = "flir_test_300", f"{base}/flir_test_300"
    df = pd.read_csv(f"{REPO}/test_sets/{name}/captions.csv")
    ok, miss = copy_frames(df, lambda r: f"{base}/FLIR_ADAS_v2/video_thermal_test/{r['source_image']}", dst)
    copy_manifest(name, dst)
    print(f"[FLIR] test set: {ok} frames, {miss} missing -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--only", choices=["lynred", "c3i", "flir"])
    a = ap.parse_args()
    root = os.path.abspath(a.datasets)
    for name, fn in [("lynred", lynred), ("c3i", c3i), ("flir", flir)]:
        if a.only in (None, name):
            fn(root)
