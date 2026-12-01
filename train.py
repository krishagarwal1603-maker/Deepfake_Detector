"""Fit a frozen ResNet-18 head and select a checkpoint using validation videos."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.metrics import precision_recall_curve

from detector import CHECKPOINT, CLASSES, make_model
from preprocessing import ROOT, SETTINGS, input_transform
from prepare_data import check_leakage, crop_dir


class FaceDataset(Dataset):
    def __init__(self, rows, cache, split):
        self.items = []
        self.transform = input_transform()
        for row in rows:
            if row["split"] == split and row["status"] == "kept":
                for index in row["indices"].split():
                    self.items.append((crop_dir(cache, row) / f"{index}.png",
                                       int(row["label"]), row["path"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label, video = self.items[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label, video


@torch.inference_mode()
def encode_faces(backbone, loader, device, with_flips=False):
    """Cache fixed backbone features. Horizontal flips are an optional training view."""
    features, flipped, targets, videos = [], [], [], []
    for crops, labels, paths in loader:
        crops = crops.to(device)
        features.append(backbone(crops).flatten(1).cpu())
        if with_flips:
            flipped.append(backbone(crops.flip([3])).flatten(1).cpu())
        targets.append(labels)
        videos.extend(paths)
    return torch.cat(features), torch.cat(flipped) if flipped else None, torch.cat(targets), videos


@torch.inference_mode()
def validate(head, validation, device):
    scores, labels = defaultdict(list), {}
    features, _, targets, videos = validation
    probabilities = head(features.to(device)).softmax(1)[:, 1].tolist()
    for video, target, score in zip(videos, targets.tolist(), probabilities):
        scores[video].append(score)
        labels[video] = target
    precision, recall, thresholds = precision_recall_curve(
        [labels[v] for v in scores], [np.mean(s) for s in scores.values()])
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = np.argmax(f1)
    return float(f1[best]), float(thresholds[best])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        p.error("Epochs, batch size and learning rate must be positive.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use CPU or install a CUDA-enabled PyTorch build.")
    torch.manual_seed(args.seed)
    with (args.prepared / "manifest.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    check_leakage(rows)
    for split in ("train", "val"):
        if {r["label"] for r in rows if r["split"] == split and r["status"] == "kept"} != {"0", "1"}:
            p.error(f"{split} needs usable videos from both classes. Increase the subset.")
    train_faces = DataLoader(FaceDataset(rows, args.prepared, "train"), args.batch_size)
    val = DataLoader(FaceDataset(rows, args.prepared, "val"), args.batch_size)
    model = make_model(pretrained=True).to(device)
    backbone = torch.nn.Sequential(*list(model.children())[:-1]).eval()
    print(f"Encoding {len(train_faces.dataset)} training and {len(val.dataset)} validation crops on {device}", flush=True)
    features, flipped, targets, _ = encode_faces(backbone, train_faces, device, with_flips=True)
    train = DataLoader(TensorDataset(features, flipped, targets), args.batch_size, shuffle=True)
    validation = encode_faces(backbone, val, device)
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.eval()  # Keep batch normalization fixed along with the backbone weights.
        model.fc.train()
        for regular, mirrored, targets in train:
            use_flip = torch.rand(len(targets), 1) < 0.5
            features = torch.where(use_flip, mirrored, regular)
            optimizer.zero_grad()
            loss = criterion(model.fc(features.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
        f1, threshold = validate(model.fc, validation, device)
        print(f"Epoch {epoch} | validation video F1 {f1:.4f} | threshold {threshold:.6f}")
        if f1 > best:
            best = f1
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temp = args.checkpoint.with_suffix(".tmp")
            torch.save(dict(weights=model.state_dict(), threshold=threshold, classes=CLASSES,
                       architecture="resnet18", preprocessing=SETTINGS, epoch=epoch,
                       validation_f1=f1, seed=args.seed, learning_rate=args.lr,
                       batch_size=args.batch_size, development_ids=sorted({
                           identity for r in rows if r["split"] in ("train", "val")
                           for identity in (r["target_id"], r["source_id"]) if identity})), temp)
            temp.replace(args.checkpoint)


if __name__ == "__main__":
    main()

