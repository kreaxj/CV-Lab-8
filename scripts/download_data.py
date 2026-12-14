"""Скачивание и распаковка наборов данных COCO128 и Pascal VOC 2007."""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
VOC2007_TEST_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar"


def download(url: str, destination: Path) -> None:
    """Скачивает файл с индикатором прогресса, если его ещё нет."""
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[skip] {destination} уже скачан")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}\n           -> {destination}")

    def report(blocks: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(blocks * block_size, total_size)
        percent = 100.0 * downloaded / total_size
        print(f"\r           {percent:5.1f}%  {downloaded / 1e6:7.1f} / {total_size / 1e6:.1f} MB", end="")

    urllib.request.urlretrieve(url, destination, reporthook=report)
    print()


def extract_zip(archive: Path, destination: Path) -> None:
    print(f"[extract] {archive.name} -> {destination}")
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(destination)


def extract_tar(archive: Path, destination: Path) -> None:
    print(f"[extract] {archive.name} -> {destination}")
    with tarfile.open(archive) as tar_file:
        tar_file.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", "coco128", "voc2007"],
        default="all",
        help="какой набор скачать",
    )
    args = parser.parse_args()

    if args.dataset in {"all", "coco128"}:
        archive = config.DATA_DIR / "coco128.zip"
        download(COCO128_URL, archive)
        if not (config.DATA_DIR / "coco128").exists():
            extract_zip(archive, config.DATA_DIR)
        print(f"[ok] изображения COCO128: {config.TRAIN_IMAGES_DIR}")

    if args.dataset in {"all", "voc2007"}:
        archive = config.DATA_DIR / "VOCtest_06-Nov-2007.tar"
        download(VOC2007_TEST_URL, archive)
        if not (config.DATA_DIR / "VOCdevkit" / "VOC2007").exists():
            extract_tar(archive, config.DATA_DIR)
        print(f"[ok] изображения VOC2007: {config.BASE_IMAGES_DIR}")


if __name__ == "__main__":
    main()
