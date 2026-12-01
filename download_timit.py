"""Download official DeepfakeTIMIT and matching VidTIMIT subjects with checksum verification."""
import hashlib
import json
import os
import re
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data/timit"
DOWNLOADS = DATA / "downloads"
ARCHIVE = DOWNLOADS / "DeepfakeTIMIT.tar.gz"
FAKE_PATTERN = re.compile(r"DeepfakeTIMIT/higher_quality/(\w+)/(s\w+)-video-(\w+)\.avi")


def fetch(path, url, checksum):
    def matches(file):
        if not file.is_file():
            return False
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "md5").hexdigest() == checksum

    if matches(path):
        return
    partial = path.with_suffix(path.suffix + ".partial")
    if matches(partial):
        partial.replace(path)
        return
    temp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    for attempt in range(3):
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "2", "--max-time", "600", url, "-o", str(temp)], check=True)
        if matches(temp):
            temp.replace(path)
            print(f"Verified {path.name}", flush=True)
            return
    raise IOError(f"Checksum mismatch: {path.name}")


def main():
    DOWNLOADS.mkdir(exist_ok=True, parents=True)
    fetch(ARCHIVE, "https://zenodo.org/records/4068245/files/DeepfakeTIMIT.tar.gz?download=1",
          "79b5dcee896ab825db43f1dfbdc8fdb5")
    with tarfile.open(ARCHIVE) as archive:
        subjects = {m[1] for name in archive.getnames() if (m := FAKE_PATTERN.fullmatch(name))}
    if len(subjects) != 32:
        raise ValueError("Expected 32 subjects in the HQ release.")
    with urlopen("https://zenodo.org/api/records/158963", timeout=60) as response:
        files = {f["key"]: f for f in json.load(response)["files"]}
    def original(subject):
        name = subject + ".zip"
        fetch(DOWNLOADS / name, f"https://zenodo.org/records/158963/files/{name}?download=1",
              files[name]["checksum"].removeprefix("md5:"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(original, sorted(subjects, reverse=True)))


if __name__ == "__main__":
    main()

