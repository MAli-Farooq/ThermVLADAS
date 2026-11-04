"""Rebuild LYNRED thermal captions so they agree with the human annotations.

The original captions (RGB captioner + anime-style tagger) contradict the LYNRED metadata:
"night" on day frames, "no humans" on frames with annotated people, colours and lighting
that LWIR cannot observe, and a tag list glued to the end of the text.

For every image this script writes a grounded caption:
  1. time of day (metadata) + scene type (salvaged from the original caption)
  2. object counts from the human boxes (non-aligned `annotations`; the frames are the 640x480 infrared/ images), riders and crowd groups
  3. where the safety-relevant objects are (left / centre / right, near / mid / far) and occlusion
  4. at most two context sentences from the original caption that survive the filters below

Season and ambient temperature are kept as CSV columns only: they cannot be read from an
8-bit LWIR frame, so putting them in the text would teach the model to guess them.

Usage:
    python improve_captions.py                # writes captions_grounded.csv + caption_audit.json
    python improve_captions.py --show 5       # also prints 5 before/after examples
    python improve_captions.py --export-dir <LYNRED>/infrared_aligned_grounded_captions
        # self-contained training folder: image_*.png + image_*.txt (new caption) + captions*.csv
"""
from tv_paths import DATASETS_ROOT  # noqa: E402  (edit paths via env vars, see README)
import argparse
import collections
import json
import os
import random
import re
import shutil

import pandas as pd

LYNRED = DATASETS_ROOT + "/LYNRED/LYNRED_multimodal_detection_V1/detection_dataset"
IMG_DIR = os.path.join(LYNRED, "infrared_aligned_tag_captions_base2.0_Model_Updated_Captions")
IMG_W, IMG_H = 640, 480

# LYNRED class -> (singular, plural) used in the text
NOUNS = {
    "person": ("person", "people"), "car": ("car", "cars"), "bicycle": ("bicycle", "bicycles"),
    "motorcycle": ("motorcycle", "motorcycles"), "truck": ("truck", "trucks"), "bus": ("bus", "buses"),
    "train": ("tram/train", "trams/trains"), "animal": ("animal", "animals"),
    "construction machine": ("construction machine", "construction machines"),
}
VULNERABLE = ["person", "bicycle", "motorcycle", "animal"]          # described with position + range
ORDER = ["person", "bicycle", "motorcycle", "car", "truck", "bus", "train", "construction machine", "animal"]

# ---------------------------------------------------------------- sentence filters (original captions)
OBJECT_WORDS = (r"person|persons|people|pedestrians?|man|men|woman|women|figures?|boys?|girls?|child(?:ren)?|"
                r"humans?|cyclists?|riders?|officers?|police|crowd|group|individuals?|someone|anyone|"
                r"cars?|vehicles?|trucks?|bus(?:es)?|bicycles?|bikes?|motorcycles?|motorbikes?|vans?|taxis?|"
                r"trains?|trams?|animals?|dogs?|cats?|horses?|headlights?|traffic")
DROP_RULES = {
    # restated from annotations instead
    "objects/counts": rf"\b({OBJECT_WORDS})\b",
    # restated from metadata instead
    "time of day": r"\b(night|nighttime|night-time|day|daytime|evening|dusk|dawn|sunset|sunrise|sun|moon|stars?|dark)\b",
    # LWIR has no colour and does not image visible light
    "colour": r"\b(red|blue|green|yellow|orange|silver|purple|pink|brown|white|black|gr[ae]y|colou?rs?|colou?rful|monochrome|grayscale)\b",
    "visible light": r"(glow|illuminat|\blit\b|dimly|brightly|shadows?|lighting|reflect|shin(e|ing)|sunlight|bright|light)",
    "image artefacts": r"\b(watermark|blurr?(y|ed)?|out of focus|grainy|resolution|black and white)\b",
    "camera boilerplate": r"(taken from|low angle|high angle|looking (up|down)|from a distance|from above|captured|the image is|the photo)",
    "mood": r"\b(serene|eerie|peaceful|mysterious|somber|sombre|reflective|tranquil|calm|atmosphere|mood|quiet|lonely|ominous)\b",
    "emptiness claims": r"\b(empty|deserted|no one|nobody|in sight|absence)\b",
    "unverifiable weather": r"\b(fog|foggy|mist|misty|haze|hazy|smoke|rain|rained|raining|wet|puddles?|clouds?|cloudy)\b",
}
SNOW = r"\b(snow|snowy|snow-covered|ice|icy|frost)\b"

SCENE_NOUNS = (r"street|road|highway|motorway|intersection|crossroads?|roundabout|parking lot|car park|bridge|tunnel|"
               r"avenue|boulevard|alley|square|plaza|neighbou?rhood|residential area|city|town|village|countryside|"
               r"rural road|forest|park|parking area|campus|industrial area|construction site|train station|tram stop")
SCENE_ADJ_OK = r"\b(city|urban|suburban|residential|rural|country|narrow|wide|busy|quiet|tree-lined|multi-lane|two-lane|one-way|main|small|large|long|straight|curved|winding)\b"
SCENE_RE = re.compile(rf"\b((?:[a-z\-]+\s+){{0,2}}?(?:{SCENE_NOUNS}))\b")


def is_tag_list(text):
    """'outdoors, night, 1girl, car' -> True: >= 3 short comma-separated items, no sentence punctuation."""
    items = [t.strip() for t in text.strip().rstrip(".").split(",")]
    return len(items) >= 3 and all(0 < len(t) <= 40 and not re.search(r"[.!?]", t) for t in items)


def strip_tag_tail(text):
    """Remove a tag list glued after the last sentence ('...the cars.outdoors, night, car')."""
    cut = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    tail = text[cut + 1:]
    if cut < 0 and is_tag_list(text):
        return ""
    return text[: cut + 1] if cut >= 0 and is_tag_list(tail) else text


def split_original(caption):
    """Return the descriptive sentences of an original caption, without the appended tag list."""
    text = str(caption).replace("\\n", "\n")
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if lines and is_tag_list(lines[-1]):
        lines = lines[:-1]                                         # tag list on its own line
    text = strip_tag_tail(" ".join(lines))                         # tag list glued after the last period
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]


def filter_sentences(sentences, season, stats):
    kept, seen = [], []
    for s in sentences:
        low = s.lower()
        reason = next((r for r, pat in DROP_RULES.items() if re.search(pat, low)), None)
        if reason is None and re.search(SNOW, low) and season != "winter":
            reason = "snow outside winter"
        if reason is None:
            toks = set(re.findall(r"[a-z]+", low))
            if any(len(toks & t) / max(1, len(toks | t)) > 0.6 for t in seen):
                reason = "duplicate"
            seen.append(toks)
        stats[reason or "kept"] += 1
        if reason is None:
            kept.append(s if s.endswith((".", "!", "?")) else s + ".")
    return kept


def scene_phrase(sentences, season):
    for s in sentences[:2]:
        m = SCENE_RE.search(s.lower())
        if m:
            words = m.group(1).split()
            noun = words[-1]
            for i in range(len(words) - 1):                         # keep only safe adjectives
                if re.fullmatch(SCENE_ADJ_OK, words[i]) or (season == "winter" and re.fullmatch(SNOW, words[i])):
                    noun = " ".join(words[i:])
                    break
            if " ".join(words[-2:]) in ("parking lot", "car park", "residential area", "rural road", "train station"):
                noun = " ".join(words[-2:]) if noun == words[-1] else noun
            return noun
    return "road scene"


# ---------------------------------------------------------------- grounded facts (annotations)
def num(n):
    return ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] if n <= 10 else str(n)


def phrase(cls, n):
    sing, plur = NOUNS[cls]
    return f"{num(n)} {sing if n == 1 else plur}"


def join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def region(box):
    cx = box[0] + box[2] / 2
    return "on the left" if cx < IMG_W / 3 else "on the right" if cx > 2 * IMG_W / 3 else "in the center"


def rng_band(box):
    h = box[3]                                  # box height as a distance proxy
    return "at close range" if h >= IMG_H / 4 else "at mid range" if h >= IMG_H / 10 else "far away"


def object_sentences(anns, rng):
    """Counts, riders/groups, positions and occlusion from the human boxes."""
    by_cls = collections.defaultdict(list)
    for a in anns:
        by_cls[a["cls"]].append(a)

    people = [a for a in by_cls["person"] if not a["special"]]
    groups = [a for a in by_cls["person"] if a["special"]]
    counts = {c: len(by_cls[c]) for c in ORDER}
    counts["person"] = len(people)
    counts["person_groups"] = len(groups)

    parts = [phrase(c, counts[c]) for c in ORDER if counts[c]]
    if groups:
        parts.append("a group of people" if len(groups) == 1 else f"{num(len(groups))} groups of people")
    if not parts:
        return [rng.choice(["No people or vehicles are visible.", "There are no people or vehicles in the frame."])], counts

    out = [rng.choice(["The frame contains {}.", "Visible in the frame: {}.", "The scene shows {}."]).format(join(parts))]

    riders = [a for a in people if a["rider"]]
    if riders:
        out.append(f"{'One' if len(riders) == 1 else num(len(riders)).capitalize()} of them "
                   f"{'is' if len(riders) == 1 else 'are'} riding a bicycle or motorcycle."
                   if len(riders) < len(people) else
                   f"{'The person is' if len(people) == 1 else 'All of them are'} riding a bicycle or motorcycle.")

    for cls in VULNERABLE:
        objs = people + groups if cls == "person" else by_cls[cls]
        if not objs:
            continue
        sides = collections.Counter(region(a["bbox"]) for a in objs)
        nearest = max(objs, key=lambda a: a["bbox"][3])
        noun = "people" if cls == "person" else NOUNS[cls][1]
        if len(objs) == 1:
            out.append(f"The {'person' if cls == 'person' else NOUNS[cls][0]} is {region(nearest['bbox'])} "
                       f"of the frame, {rng_band(nearest['bbox'])}.")
        elif len(sides) == 1:
            out.append(f"All {num(len(objs))} {noun} are {region(nearest['bbox'])}; "
                       f"the nearest is {rng_band(nearest['bbox'])}.")
        else:
            where = join([f"{num(n)} {side}" for side, n in sorted(sides.items(), key=lambda kv: -kv[1])])
            out.append(f"Of the {noun}, {where}; the nearest is {region(nearest['bbox'])}, "
                       f"{rng_band(nearest['bbox'])}.")

    vehicles = [a for c in ("car", "truck", "bus") for a in by_cls[c]]
    if len(vehicles) >= 2:
        side, n = collections.Counter(region(a["bbox"]) for a in vehicles).most_common(1)[0]
        if n / len(vehicles) >= 0.6:
            out.append(f"Most vehicles are {side} of the frame.")
    occl = sum(a["occlusion"] in ("partial", "heavy") for a in anns)
    if occl:
        out.append(f"{num(occl).capitalize()} of the objects {'is' if occl == 1 else 'are'} partially or heavily occluded.")
    return out, counts


def load_annotations():
    meta, anns = {}, collections.defaultdict(list)
    for split in ("train", "test"):
        with open(os.path.join(LYNRED, "metadata", f"ir_{split}.json")) as f:
            j = json.load(f)
        cats = {c["id"]: c["name"] for c in j["categories"]}
        id2file = {}
        for im in j["images"]:
            id2file[im["id"]] = im["file_name"]
            meta[im["file_name"]] = {"split": split, "time_of_day": im["time_of_day"], "season": im["season"],
                                     "tamb": im["tamb"], "sequence_id": im["sequence_id"]}
        for a in j["annotations"]:          # boxes for the 640x480 non-aligned frames (the images actually used)
            at = a.get("attributes", {})
            anns[id2file[a["image_id"]]].append({
                "cls": cats[a["category_id"]], "bbox": a["bbox"],
                "special": at.get("special") == "True", "rider": at.get("rider") == "True",
                "occlusion": at.get("occlusion", "none"),
            })
    return meta, anns


def build_caption(row, meta, anns, rng, stats):
    m = meta[row.file_name]
    sentences = split_original(row.caption)
    tod = "daytime" if m["time_of_day"] == "day" else "night-time"
    head = rng.choice([f"A {tod} thermal (LWIR) image of a {{}}.", f"{tod.capitalize()} long-wave infrared view of a {{}}.",
                       f"A {tod} thermal frame showing a {{}}."]).format(scene_phrase(sentences, m["season"]))
    obj, counts = object_sentences(anns[row.file_name], rng)
    context = filter_sentences(sentences, m["season"], stats)[:2]
    return " ".join([head, *obj, *context]), counts


# ---------------------------------------------------------------- audit (same checks before and after)
def audit(captions, meta_df):
    c = captions.str.lower()
    has_people = meta_df["n_person_boxes"] > 0
    says_none = c.str.contains(r"no humans|no people|no pedestrians|empty street|street is empty|road is empty|no people or vehicles")
    says_people = c.str.contains(r"\b(?:person|people|pedestrians?|man|woman|figure|cyclists?|men|women|group)\b")
    night = c.str.contains(r"\bnight\b|night-time|nighttime")
    return {
        "n": int(len(c)),
        "appended_tag_list": float(captions.map(lambda s: strip_tag_tail(str(s).replace("\\n", "\n").strip()) != str(s).replace("\\n", "\n").strip()).mean()),
        "anime_tags (1girl, 2boys, solo ...)": float(c.str.contains(r"\b(?:1girl|1boy|\dgirls|\dboys|male focus|solo|no pants)\b").mean()),
        "says_night_on_day_frames": float((night & (meta_df["time_of_day"] == "day")).sum() / max(1, (meta_df["time_of_day"] == "day").sum())),
        "colour_words": float(c.str.contains(DROP_RULES["colour"]).mean()),
        "visible_light_claims": float(c.str.contains(r"headlights? on|glow|illuminat|dimly lit|brightly lit").mean()),
        "says_no_people_but_people_annotated": float((says_none & has_people).sum() / max(1, has_people.sum())),
        "people_annotated_but_not_mentioned": float((has_people & ~says_people).sum() / max(1, has_people.sum())),
        "mean_words": float(c.str.split().str.len().mean()),
    }


def export_folder(out, export_dir, src_img_dir):
    """Copy every image next to a .txt with its grounded caption; write full / train / test CSVs."""
    os.makedirs(export_dir, exist_ok=True)
    cols = ["file_name", "caption", "split", "time_of_day", "season", "tamb", "sequence_id", "counts"]
    for r in out.itertuples():
        shutil.copy2(os.path.join(src_img_dir, r.file_name), os.path.join(export_dir, r.file_name))
        with open(os.path.join(export_dir, os.path.splitext(r.file_name)[0] + ".txt"), "w") as f:
            f.write(r.caption + "\n")
    out[cols].to_csv(os.path.join(export_dir, "captions.csv"), index=False)
    for split in ("train", "test"):
        out.loc[out["split"] == split, cols].to_csv(os.path.join(export_dir, f"captions_{split}.csv"), index=False)
    with open(os.path.join(export_dir, "README.md"), "w") as f:
        f.write(f"""# LYNRED aligned IR frames with grounded captions

Generated by `improve_captions.py` from `{src_img_dir}`.

- `image_XXXXXXXX.png`: 8-bit aligned LWIR frame (copied unchanged)
- `image_XXXXXXXX.txt`: grounded caption (same text as the `caption` column)
- `captions.csv`: all {len(out)} images; `captions_train.csv` / `captions_test.csv`: official LYNRED split
  ({(out.split == 'train').sum()} / {(out.split == 'test').sum()} images, sequence-disjoint)

Columns: file_name, caption, split, time_of_day, season, tamb (ambient temperature, deg C), sequence_id,
counts (JSON, human boxes from metadata `annotations` (non-aligned, matching these 640x480 frames); `person` excludes crowd boxes, which are
counted separately in `person_groups`).

Captions state time of day (metadata), object counts, rider/crowd info, position (left/center/right) and
range (box height) of people, bicycles, motorcycles and animals, occlusion, plus up to two context
sentences kept from the original captions after filtering. Season and tamb are metadata only and are
not written into the caption text. The original captions are in `{src_img_dir}/captions.csv`.

Train on `captions_train.csv` only; `captions_test.csv` is the held-out test set.
""")
    print(f"exported {len(out)} images + captions to {export_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(IMG_DIR, "captions.csv"))
    ap.add_argument("--out", default=os.path.join(IMG_DIR, "captions_grounded.csv"))
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--export-dir", default=None, help="also write a self-contained image + caption folder here")
    args = ap.parse_args()

    meta, anns = load_annotations()
    df = pd.read_csv(args.src).sort_values("file_name").reset_index(drop=True)
    missing = ~df["file_name"].isin(meta)
    if missing.any():
        raise SystemExit(f"{missing.sum()} images have no LYNRED metadata, e.g. {df.file_name[missing].iloc[0]}")

    rng, stats = random.Random(args.seed), collections.Counter()
    built = [build_caption(r, meta, anns, rng, stats) for r in df.itertuples()]

    out = pd.DataFrame({
        "file_name": df["file_name"],
        "caption": [b[0] for b in built],
        "caption_original": df["caption"],
        **{k: [meta[f][k] for f in df["file_name"]] for k in ("split", "time_of_day", "season", "tamb", "sequence_id")},
        "counts": [json.dumps(b[1]) for b in built],
        "n_person_boxes": [sum(a["cls"] == "person" for a in anns[f]) for f in df["file_name"]],
    })
    out.to_csv(args.out, index=False)

    report = {"before": audit(out["caption_original"], out), "after": audit(out["caption"], out),
              "original_sentences": dict(stats), "split": out["split"].value_counts().to_dict()}
    rpath = os.path.join(os.path.dirname(args.out), "caption_audit.json")
    with open(rpath, "w") as f:
        json.dump(report, f, indent=2)

    print(f"wrote {args.out} ({len(out)} rows) and {rpath}\n")
    print(pd.DataFrame({"before": report["before"], "after": report["after"]}).round(3).to_string())
    total = sum(stats.values())
    print("\noriginal sentences:", {k: f"{v} ({v / total:.0%})" for k, v in stats.most_common()})
    if args.export_dir:
        export_folder(out, args.export_dir, os.path.dirname(args.src))
    for r in out.sample(args.show, random_state=args.seed).itertuples() if args.show else []:
        print(f"\n=== {r.file_name} | {r.split} | {r.time_of_day} | {r.season} | {r.counts}")
        print("BEFORE:", str(r.caption_original)[:600])
        print("AFTER :", r.caption)


if __name__ == "__main__":
    main()
