"""Point the notebooks and the shared question sets at your local folders.

The released notebooks and eval_sets/*.csv contain two placeholders:
    /path/to/ThermVLADAS   -> this repository (checkpoints, eval_sets, results)
    /path/to/datasets      -> folder that holds LYNRED/, C3I Thermal Automotive Dataset/, FLIR-V2/

Usage (run once after cloning; safe to re-run with new paths):
    python scripts/set_paths.py --datasets /data/thermal
    python scripts/set_paths.py --datasets /data/thermal --root /work/ThermVLADAS
"""
import argparse
import glob
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STATE = os.path.join(REPO, ".paths.json")       # remembers the current values so the script can be re-run
DEFAULT = {"root": "/path/to/ThermVLADAS", "datasets": "/path/to/datasets"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", required=True, help="folder containing LYNRED/, 'C3I Thermal Automotive Dataset'/, FLIR-V2/")
    ap.add_argument("--root", default=REPO, help="checkpoint / results root (default: this repository)")
    a = ap.parse_args()

    old = json.load(open(STATE)) if os.path.exists(STATE) else DEFAULT
    new = {"root": os.path.abspath(a.root).rstrip("/"), "datasets": os.path.abspath(a.datasets).rstrip("/")}
    files = glob.glob(f"{REPO}/notebooks/**/*.ipynb", recursive=True) + glob.glob(f"{REPO}/eval_sets/*.csv")
    changed = 0
    for f in files:
        t = open(f, encoding="utf-8").read()
        u = t.replace(old["root"], new["root"]).replace(old["datasets"], new["datasets"])
        if u != t:
            open(f, "w", encoding="utf-8").write(u)
            changed += 1
    json.dump(new, open(STATE, "w"), indent=1)
    print(f"updated {changed} of {len(files)} files")
    print(f"  root     = {new['root']}")
    print(f"  datasets = {new['datasets']}")
    if not os.path.isdir(new["datasets"]):
        print("  warning: the datasets folder does not exist yet")


if __name__ == "__main__":
    main()
