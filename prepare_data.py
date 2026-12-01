"""Prepare identity-disjoint TIMIT clips or official FaceForensics++ splits."""
import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2

from preprocessing import DecodeError, ROOT, SETTINGS, sample_faces
from timit import build_videos

SPLITS = ("train", "val", "test")
FOLDERS = ("original_sequences/youtube", "manipulated_sequences/Deepfakes")
FIELDS = ["path", "video_id", "source_id", "target_id", "label", "split",
          "usable_frames", "indices", "status"]


def split_map(directory):
    mapping = {}
    for split in SPLITS:
        pairs = json.loads((directory / f"{split}.json").read_text())
        for pair in pairs:
            if len(pair) != 2 or any(not isinstance(i, str) or not i.isdigit() for i in pair):
                raise ValueError(f"Invalid sequence pair in {split}.json: {pair}")
            for seq in pair:
                if mapping.setdefault(seq, split) != split:
                    raise ValueError(f"Sequence {seq} appears in multiple official splits.")
    return mapping


def check_leakage(rows):
    seen = {}
    for row in rows:
        for seq in filter(None, (row["target_id"], row["source_id"])):
            if seen.setdefault(seq, row["split"]) != row["split"]:
                raise ValueError(f"Sequence leakage across splits: {seq}")


def select_videos(root, mapping, limits, seed):
    groups = defaultdict(list)
    for label, folder in enumerate(FOLDERS):
        for path in sorted((root / folder / "c23/videos").glob("*.mp4")):
            pattern = r"(\d+)" if label == 0 else r"(\d+)_(\d+)"
            match = re.fullmatch(pattern, path.stem)
            if not match or any(seq not in mapping for seq in match.groups()):
                print(f"Excluded ambiguous or unknown ID: {path.name}")
                continue
            target, *source = match.groups()
            split = mapping[target]
            if source and mapping[source[0]] != split:
                print(f"Excluded cross-split endpoints: {path.name}")
                continue
            groups[split, label].append(dict(path=path.relative_to(root).as_posix(),
                video_id=path.stem, target_id=target, source_id=source[0] if source else "",
                label=label, split=split))
    rows = []
    rng = random.Random(seed)
    for split, limit in zip(SPLITS, limits):
        counts = [len(groups[split, label]) for label in (0, 1)]
        print(f"{split} available: {counts[0]} original, {counts[1]} manipulated")
        if min(counts) == 0:
            raise ValueError(f"Missing class in {split}. Download clips covering both classes in every split.")
        n = min(*counts, limit) if limit else min(counts)
        for label in (0, 1):
            rows.extend(rng.sample(groups[split, label], n))
    check_leakage(rows)
    return rows


def crop_dir(cache, row):
    return cache / row["split"] / str(row["label"]) / row["video_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["timit", "faceforensics"], default="timit")
    parser.add_argument("--dataset", type=Path, help="Root for the chosen dataset")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--output", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--seed", type=int, default=42)
    for split, default in zip(SPLITS, (100, 25, 25)):
        parser.add_argument(f"--{split}-limit", type=int, default=default, help="Per class, 0 for all balanced pairs")
    args = parser.parse_args()
    limits = [args.train_limit, args.val_limit, args.test_limit]
    if min(limits) < 0:
        parser.error("Limits must be nonnegative.")
    if args.dataset is None:
        args.dataset = ROOT / "data" / args.format
    if args.format == "timit":
        rows = build_videos(args.dataset, limits, args.seed)
    else:
        rows = select_videos(args.dataset, split_map(args.splits), limits, args.seed)
    check_leakage(rows)
    print(f"Preparing {len(rows)} selected clips", flush=True)
    def prepare(row):
        try:
            faces = sample_faces(args.dataset / row["path"])
            status = "kept" if len(faces) >= SETTINGS["minimum"] else "insufficient"
        except DecodeError as exc:
            faces, status = [], "decode_error"
            print(row["path"], exc)
        row.update(status=status, usable_frames=len(faces), indices=" ".join(str(f.index) for f in faces))
        if status == "kept" and row["split"] != "test":
            directory = crop_dir(args.output, row)
            directory.mkdir(parents=True, exist_ok=True)
            for face in faces:
                face.image.save(directory / f"{face.index}.png")
        return row

    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(prepare, rows))
    counts = Counter((r["split"], r["label"], r["status"]) for r in rows)
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output / "manifest.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, args.output / "manifest.csv")
    for split in SPLITS:
        for label in (0, 1):
            print(split, label, {k: counts[split, label, k] for k in ("kept", "insufficient", "decode_error")})


if __name__ == "__main__":
    main()

