import argparse
import tarfile
import urllib.request
import zipfile
from pathlib import Path

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
VOC2012_URL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"


def download(url: str, dst: Path) -> Path:
    if dst.exists():
        print(f"Уже существует: {dst}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачивание: {url}")
    urllib.request.urlretrieve(url, dst)
    return dst


def extract_zip(archive: Path, out_dir: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)


def extract_tar(archive: Path, out_dir: Path) -> None:
    with tarfile.open(archive) as tf:
        try:
            tf.extractall(out_dir, filter="data")
        except TypeError:
            tf.extractall(out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--dataset", choices=["coco128", "voc2012", "all"], default="all")
    args = parser.parse_args()

    root = Path(args.data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("coco128", "all"):
        archive = download(COCO128_URL, root / "coco128.zip")
        extract_zip(archive, root)
        print("COCO128 images:", root / "coco128/images/train2017")

    if args.dataset in ("voc2012", "all"):
        archive = download(VOC2012_URL, root / "VOCtrainval_11-May-2012.tar")
        extract_tar(archive, root)
        print("VOC2012 images:", root / "VOCdevkit/VOC2012/JPEGImages")


if __name__ == "__main__":
    main()