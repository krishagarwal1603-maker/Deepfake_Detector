"""Score held-out clips and compare their matched compression encodings."""
import argparse
import csv
from pathlib import Path
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from detector import CHECKPOINT, analyze_path, load_model
from prepare_data import FOLDERS, check_leakage
from preprocessing import DecodeError, ROOT


def measure(path, row, level, model, threshold, dataset):
    result = dict(video_id=row["video_id"], label=int(row["label"]), compression=level,
                  path=path.relative_to(dataset).as_posix(),
                  score=None, frames_analyzed=0, status="decode_error", prediction=None)
    try:
        analysis = analyze_path(path, model, threshold)
    except DecodeError:
        return result
    score = analysis["score"]
    result.update(score=score, frames_analyzed=analysis["frames_analyzed"],
                  status="insufficient" if score is None else "scored",
                  prediction=None if score is None else int(score >= threshold))
    return result


def coverage(rows):
    scored = sum(r["status"] == "scored" for r in rows)
    insufficient = sum(r["status"] == "insufficient" for r in rows)
    percent = f"{scored / len(rows):.1%}" if rows else "undefined"
    return (f"{scored}/{len(rows)} scored ({percent}), {insufficient} insufficient, "
            f"{len(rows) - scored - insufficient} decode errors.")


def metrics(rows, output, title):
    if not rows:
        return "No scored videos. Classification metrics are undefined."
    labels = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    scores = [r["score"] for r in rows]
    matrix = confusion_matrix(labels, pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(matrix, display_labels=["Original", "Manipulated"])
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title(title)
    display.figure_.savefig(output, bbox_inches="tight", dpi=160)
    plt.close(display.figure_)
    auc = f"{roc_auc_score(labels, scores):.4f}" if len(set(labels)) == 2 else "undefined (one class)"
    return (f"Scored videos: {len(rows)}. Precision {precision_score(labels, pred, zero_division=0):.4f}, "
            f"recall {recall_score(labels, pred, zero_division=0):.4f}, "
            f"F1 {f1_score(labels, pred, zero_division=0):.4f}, ROC-AUC {auc}. "
            f"Flagged {matrix[0, 1]} original videos and missed {matrix[1, 0]} manipulated videos.\n\n"
            f"![{title}]({output.name})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=["timit", "faceforensics"], default="timit")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--manifest", type=Path, default=ROOT / "data/prepared/manifest.csv")
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--output", type=Path, default=ROOT / "reports/results")
    p.add_argument("--compare-compression", "--compare-c40", action="store_true")
    args = p.parse_args()
    if args.dataset is None:
        args.dataset = ROOT / "data" / args.format
    low, high = ("crf23", "crf40") if args.format == "timit" else ("c23", "c40")
    with args.manifest.open(encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    check_leakage(manifest)
    test = [r for r in manifest if r["split"] == "test"]
    if not test:
        p.error("Manifest contains no test videos.")
    model, threshold = load_model(args.checkpoint)
    development = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("development_ids", [])
    if set(development).intersection(identity for r in test for identity in (r["source_id"], r["target_id"])):
        p.error("Test identities overlap the checkpoint's training or validation identities.")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline, compressed, matched = [], [], []
    for row in test:
        original = measure(args.dataset / row["path"], row, low, model, threshold, args.dataset)
        baseline.append(original)
        if args.format == "timit":
            c40 = args.dataset / Path(row["path"]).parent.parent / high / (row["video_id"] + ".mp4")
        else:
            c40 = args.dataset / FOLDERS[int(row["label"])] / "c40/videos" / (row["video_id"] + ".mp4")
        if args.compare_compression and c40.is_file():
            compressed.append(measure(c40, row, high, model, threshold, args.dataset))
            matched.append(original)
    with (args.output / "videos.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=baseline[0].keys())
        writer.writeheader()
        writer.writerows(baseline + compressed)
    n_original = sum(r["label"] == 0 for r in baseline)
    report = ["# Held-out video results", f"Subset from {args.manifest.name}: {n_original} original "
              f"and {len(test)-n_original} manipulated videos. Fixed validation threshold {threshold:.8g}.",
              f"## {low} test set", coverage(baseline),
              metrics([r for r in baseline if r["score"] is not None],
                      args.output / f"confusion_{low}.png", f"{low} test videos"),
              "## How does increased video compression affect detection?"]
    if matched:
        report.append(f"{len(matched)} matched video IDs, {len(test)-len(matched)} missing counterparts.")
        common = [(a, b) for a, b in zip(matched, compressed) if None not in (a["score"], b["score"])]
        for i, (level, rows) in enumerate([(low, matched), (high, compressed)]):
            report.extend([f"### {level}", "Matched coverage: " + coverage(rows),
                           metrics([pair[i] for pair in common], args.output / f"common_{level}.png",
                                   f"{level} jointly scored videos")])
    else:
        report.append("No matched clips evaluated. The compression effect is unmeasured.")
    report.append("Positive class: manipulated. Undefined precision or recall is reported as zero. "
                  "ROC-AUC uses continuous mean scores.")
    content = "\n\n".join(report)
    (args.output / "results.md").write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()

