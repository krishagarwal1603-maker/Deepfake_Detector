"""Shared video sampling, face crops and ResNet input preparation."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
SETTINGS = dict(samples=16, minimum=4, size=224, margin=0.15, search_width=320,
                detector="haarcascade_frontalface_default.xml",
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
INSUFFICIENT = "Insufficient face footage"


class DecodeError(ValueError):
    pass


@dataclass
class Face:
    index: int
    seconds: float
    image: Image.Image


def input_transform(training=False):
    steps = [transforms.RandomHorizontalFlip()] if training else []
    return transforms.Compose(steps + [transforms.ToTensor(),
        transforms.Normalize(SETTINGS["mean"], SETTINGS["std"])])


def face_detector():
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + SETTINGS["detector"])
    if detector.empty():
        raise RuntimeError("OpenCV's frontal-face cascade is missing.")
    return detector


def crop_face(frame, detector):
    """Return the largest frontal face in a BGR frame as a resized RGB image."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, SETTINGS["search_width"] / gray.shape[1])
    min_face = max(20, round(30 * scale))
    if round(min(gray.shape) * scale) < min_face:
        return None
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    boxes = detector.detectMultiScale(gray, 1.1, 5, minSize=(min_face, min_face))
    if len(boxes) == 0:
        return None
    box = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
    x, y, w, h = (round(float(value) / scale) for value in box)
    dx, dy = round(w * SETTINGS["margin"]), round(h * SETTINGS["margin"])
    crop = frame[max(0, y-dy):min(frame.shape[0], y+h+dy),
                 max(0, x-dx):min(frame.shape[1], x+w+dx)]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((SETTINGS["size"],) * 2, Image.Resampling.BILINEAR)


def sample_faces(path):
    """Fail the whole clip if any requested frame cannot be decoded."""
    detector = face_detector()
    cap = cv2.VideoCapture(str(path))
    try:
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite([total, fps]).all() or total < 1 or fps <= 0:
            raise DecodeError("Cannot decode this MP4. Check the file and its video codec.")
        count = int(total)
        indices = np.linspace(0, count - 1, min(count, SETTINGS["samples"]), dtype=int)
        faces = []
        for index in indices:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                raise DecodeError("Cannot seek to a sampled video frame.")
            ok, frame = cap.read()
            if not ok:
                raise DecodeError(f"Cannot decode frame {index}. The video may be damaged.")
            image = crop_face(frame, detector)
            if image is None:
                continue
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(timestamp) or timestamp < 0 or (faces and timestamp <= faces[-1].seconds):
                timestamp = int(index) / fps
            faces.append(Face(int(index), timestamp, image))
        return faces
    except cv2.error as exc:
        raise DecodeError("OpenCV could not read the video frames.") from exc
    finally:
        cap.release()

