"""Build matched H.264 clips from the two official TIMIT releases."""
import random
import re
import subprocess
import tarfile
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from download_timit import ARCHIVE, DOWNLOADS, FAKE_PATTERN

SPLITS = ("train", "val", "test")


def select_recordings(names, limits, seed):
    by_pair = defaultdict(list)
    partners = {}
    for name in sorted(names):
        match = FAKE_PATTERN.fullmatch(name)
        if not match:
            continue
        target, sentence, source = match.groups()
        if target == source or partners.setdefault(target, source) != source:
            raise ValueError(f"Ambiguous speaker pair in {name}")
        by_pair[tuple(sorted((target, source)))].append((target, sentence, source, name))
    if len(by_pair) != 16 or any(partners.get(b) != a for a, b in partners.items()):
        raise ValueError("Expected 16 disjoint, reciprocal identity pairs.")
    pairs = sorted(by_pair)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    selected = []
    for split, subset, limit in zip(SPLITS, (pairs[:10], pairs[10:13], pairs[13:]), limits):
        # Round-robin across shuffled speakers so a reduced subset still covers identities.
        by_speaker = defaultdict(list)
        for pair in subset:
            for rec in by_pair[pair]:
                by_speaker[rec[0]].append(rec)
        groups = list(by_speaker.values())
        for group in groups:
            rng.shuffle(group)
        recordings = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]
        selected.extend((split, *rec) for rec in recordings[:limit or None])
    return selected


def jpeg_sequence(subject, sentence):
    prefix = f"{subject}/video/{sentence}/"
    with zipfile.ZipFile(DOWNLOADS / f"{subject}.zip") as archive:
        frames = [(int(n[len(prefix):]), n) for n in archive.namelist()
                  if n.startswith(prefix) and re.fullmatch(r"\d+", n[len(prefix):])]
        if not frames:
            raise ValueError(f"Missing original sentence: {subject}/{sentence}")
        return b"".join(archive.read(n) for _, n in sorted(frames))


def encode(payload, input_options, destination, crf):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".partial.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *input_options,
           "-i", "pipe:0", "-map", "0:v:0", "-an", "-threads", "2", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(temp)]
    try:
        subprocess.run(cmd, input=payload, check=True)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def build_videos(root, limits, seed):
    with tarfile.open(ARCHIVE) as archive:
        selected = select_recordings(archive.getnames(), limits, seed)
        payloads = {name: archive.extractfile(name).read() for _, _, _, _, name in selected}

    def convert(rec):
        split, target, sentence, source, name = rec
        rows = []
        for label, folder in enumerate(("original", "manipulated")):
            video_id = f"{target}_{sentence}"
            if label:
                video_id += f"_{source}"
            relative = Path(folder, "crf23", video_id + ".mp4")
            payload = None
            for crf in ((23, 40) if split == "test" else (23,)):
                destination = root / folder / f"crf{crf}" / relative.name
                if destination.exists():
                    continue
                if payload is None:
                    payload = payloads[name] if label else jpeg_sequence(target, sentence)
                options = ["-f", "avi"] if label else ["-f", "image2pipe", "-framerate", "25", "-c:v", "mjpeg"]
                encode(payload, options, destination, crf)
            rows.append(dict(path=relative.as_posix(), video_id=video_id, source_id=source if label else "",
                             target_id=target, label=label, split=split))
        return rows

    with ThreadPoolExecutor(max_workers=3) as pool:
        return [row for group in pool.map(convert, selected) for row in group]

