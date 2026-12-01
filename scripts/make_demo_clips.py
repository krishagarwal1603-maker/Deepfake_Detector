"""Make clearly labeled UI fixtures from Matplotlib's sample portrait of Grace Hopper."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from matplotlib.cbook import get_sample_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/demo"))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    portrait = cv2.imread(str(get_sample_data("grace_hopper.jpg", asfileobj=False)))
    for name, image in [("stub-dark", portrait * 0.55), ("stub-bright", portrait * 0.72 + 65),
                        ("stub-no-face", np.zeros_like(portrait))]:
        target = args.output / f"{name}.mp4"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.mp4"
            h, w = portrait.shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (w, h))
            if not writer.isOpened():
                raise RuntimeError("OpenCV cannot encode the demo MP4.")
            try:
                for i in range(12):
                    writer.write(np.uint8(np.clip(image + i * 0.4, 0, 255)))
            finally:
                writer.release()
            if shutil.which("ffmpeg"):
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path),
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(target)], check=True)
            else:
                shutil.copyfile(path, target)
        print(target)


if __name__ == "__main__":
    main()

