"""Local model loading and the dashboard's bytes-to-result entry point."""
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from preprocessing import (ROOT, SETTINGS, INSUFFICIENT, crop_face, face_detector,
                           input_transform, sample_faces)

CHECKPOINT = ROOT / "artifacts" / "detector.pt"
CLASSES = {"original": 0, "manipulated": 1}
MAX_BYTES = 100 * 1024 * 1024
MAX_PHOTO_PIXELS = 20_000_000
NO_FACE = "No face detected"


def make_model(pretrained=False):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


@lru_cache(maxsize=1)
def _load(path, modified):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["preprocessing"] != SETTINGS or checkpoint["classes"] != CLASSES
                or checkpoint["architecture"] != "resnet18"):
            raise ValueError("Incompatible model configuration")
        threshold = float(checkpoint["threshold"])
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")
        model = make_model()
        model.load_state_dict(checkpoint["weights"])
        return model.eval(), threshold
    except Exception as exc:
        raise RuntimeError("Cannot load this checkpoint. Regenerate it with train.py.") from exc


def load_model(path=CHECKPOINT):
    if not path.is_file():
        raise RuntimeError("Trained weights are missing. Run prepare_data.py and train.py first.")
    return _load(path, path.stat().st_mtime_ns)


def crop_scores(crops, model):
    if model is None:  # Explicit dashboard test stub: brightness exercises both verdict branches.
        return [float(np.asarray(crop).mean() / 255) for crop in crops]
    transform = input_transform()
    batch = torch.stack([transform(crop) for crop in crops])
    with torch.inference_mode():
        return model(batch).softmax(1)[:, 1].tolist()


def verdict_for(score, threshold):
    return "Likely manipulated" if score >= threshold else "Likely original"


def analyze_path(path, model, threshold):
    faces = sample_faces(path)
    result = dict(verdict=INSUFFICIENT, score=None, frame_scores=[], frame_timestamps=[],
                  frames_analyzed=len(faces))
    if len(faces) < SETTINGS["minimum"]:
        return result
    scores = crop_scores([face.image for face in faces], model)
    score = float(np.mean(scores))
    result.update(score=score, frame_scores=scores, frame_timestamps=[f.seconds for f in faces],
                  verdict=verdict_for(score, threshold))
    return result


def stub_mode():
    return os.environ.get("DEEPFAKE_TEST_STUB") == "1"


def decode_photo(photo_bytes):
    """Validate, decode and orient a single JPEG, PNG or WebP upload."""
    if not photo_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(photo_bytes) > MAX_BYTES:
        raise ValueError("Choose a photo of 100 MiB or less.")
    try:
        with Image.open(BytesIO(photo_bytes), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PHOTO_PIXELS:
                raise ValueError("Choose a photo of 20 megapixels or less.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Choose a still photo.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Choose a photo of 20 megapixels or less.") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("Cannot decode this photo. Choose a valid JPEG, PNG, or WebP.") from exc


def analyze_photo(photo):
    """Score a decoded RGB photo using the largest face and video cutoff."""
    frame = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
    crop = crop_face(frame, face_detector())
    if crop is None:
        return dict(verdict=NO_FACE, score=None, frames_analyzed=0)
    model, threshold = (None, 0.5) if stub_mode() else load_model()
    score, = crop_scores([crop], model)
    return dict(verdict=verdict_for(score, threshold), score=score, frames_analyzed=1)


def analyze_video(video_bytes):
    if not video_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(video_bytes) > MAX_BYTES:
        raise ValueError("Choose a video of 100 MiB or less.")
    if b"ftyp" not in video_bytes[:32]:
        raise ValueError("Cannot decode this file as an MP4. Choose a valid MP4 video.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "upload.mp4"
        path.write_bytes(video_bytes)
        return analyze_path(path, *((None, 0.5) if stub_mode() else load_model()))

