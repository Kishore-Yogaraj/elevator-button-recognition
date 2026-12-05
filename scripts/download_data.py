"""Download the public elevator-button dataset into data/raw/elevator_buttons.

Dataset: "Elevator Button Recognition" (Sun Moon University, Roboflow Universe,
CC BY 4.0) - 2,019 panel images, every button labelled with its text.
  https://universe.roboflow.com/sun-moon-university/elevator-button-recognition
We fetch the YOLO export that is mirrored on GitHub (no Roboflow account needed):
  https://github.com/isharadilshanra/YOLOv10-Elevator-Button-Detection

Usage:
    python scripts/download_data.py
If the download fails, download the repo ZIP in a browser from the GitHub link
above and run:
    python scripts/download_data.py --zip path/to/YOLOv10-Elevator-Button-Detection-main.zip
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/isharadilshanra/YOLOv10-Elevator-Button-Detection/archive/refs/heads/main.zip"
INNER = "elevator button dataset"
DEST = ROOT / "data" / "raw" / "elevator_buttons"


def _progress(blocks, bsize, total):
    done = blocks * bsize / 1e6
    print(f"\r  downloaded {done:6.1f} MB", end="", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="use an already-downloaded repo zip")
    ap.add_argument("--force", action="store_true", help="re-download even if data exists")
    args = ap.parse_args()

    if (DEST / "data.yaml").exists() and not args.force:
        print(f"Dataset already present at {DEST} (use --force to re-download).")
        return

    with tempfile.TemporaryDirectory() as tmp:
        zpath = args.zip
        if zpath is None:
            zpath = Path(tmp) / "dataset.zip"
            print(f"Downloading {URL}\n  (about 110 MB)")
            try:
                urllib.request.urlretrieve(URL, zpath, _progress)
            except Exception as e:  # noqa: BLE001
                sys.exit(f"\nDownload failed: {e}\nDownload the zip manually (see this file's docstring).")
            print()
        print("Extracting ...")
        with zipfile.ZipFile(zpath) as zf:
            members = [m for m in zf.namelist() if f"/{INNER}/" in m]
            if not members:
                sys.exit(f"'{INNER}' folder not found in {zpath}")
            zf.extractall(tmp, members)
        src = next(Path(tmp).glob(f"*/{INNER}"))
        if DEST.exists():
            shutil.rmtree(DEST)
        DEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, DEST)

    n = sum(1 for _ in DEST.glob("*/images/*"))
    print(f"Done: {n} images in {DEST}")
    print("Next: python scripts/prepare_data.py")


if __name__ == "__main__":
    main()
