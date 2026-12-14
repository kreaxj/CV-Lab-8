"""Обучение словаря визуальных слов (K-Means) на SIFT-дескрипторах COCO128."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.dataset import list_images, relative_to_base, sample_images  # noqa: E402
from src.features import BowEncoder, create_sift, extract_descriptors  # noqa: E402


def collect_descriptors(
    images: list[Path],
    max_per_image: int,
    seed: int,
) -> tuple[np.ndarray, list[dict]]:
    """Извлекает SIFT-дескрипторы и объединяет их в один массив."""
    rng = np.random.default_rng(seed)
    sift = create_sift()
    chunks: list[np.ndarray] = []
    per_image: list[dict] = []

    for path in tqdm(images, desc="SIFT по обучающим изображениям", unit="img"):
        descriptors = extract_descriptors(path, sift=sift)
        total = len(descriptors)
        if total > max_per_image:
            indices = rng.choice(total, size=max_per_image, replace=False)
            descriptors = descriptors[indices]
        if len(descriptors):
            chunks.append(descriptors)
        per_image.append({"image": path.name, "descriptors": int(total)})

    if not chunks:
        raise RuntimeError("Не удалось извлечь ни одного SIFT-дескриптора")

    return np.concatenate(chunks, axis=0), per_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images-dir",
        type=Path,
        nargs="+",
        default=[config.TRAIN_IMAGES_DIR],
        help="одна или несколько директорий с обучающими изображениями",
    )
    parser.add_argument(
        "--exclude-csv",
        type=Path,
        default=None,
        help="CSV с базой; изображения из неё не попадут в обучение",
    )
    parser.add_argument("--n-clusters", type=int, default=config.BOW_N_CLUSTERS)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=config.BOW_TRAIN_SAMPLE_SIZE,
        help="сколько дескрипторов оставить для обучения K-Means",
    )
    parser.add_argument(
        "--max-per-image",
        type=int,
        default=config.BOW_MAX_DESCRIPTORS_PER_IMAGE,
        help="ограничение дескрипторов с одного изображения",
    )
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=config.CODEBOOK_PATH)
    args = parser.parse_args()

    started = time.perf_counter()
    images: list[Path] = []
    for directory in args.images_dir:
        images.extend(list_images(directory))

    if args.exclude_csv is not None and args.exclude_csv.exists():
        import pandas as pd

        excluded = set(pd.read_csv(args.exclude_csv)["image_path"].astype(str))
        before = len(images)
        images = [
            path for path in images if relative_to_base(path) not in excluded
        ]
        print(f"Исключено изображений, уже входящих в базу: {before - len(images)}")

    images = sample_images(images, args.max_images, args.seed)
    print(f"Обучающих изображений: {len(images)}")
    if len(images) > 1:
        print(f"Директории: {', '.join(str(path) for path in args.images_dir)}")
    print(f"Кластеров (размер словаря): {args.n_clusters}")

    descriptors, per_image = collect_descriptors(images, args.max_per_image, args.seed)
    total_descriptors = len(descriptors)
    print(f"Всего извлечено дескрипторов: {total_descriptors:,}")

    rng = np.random.default_rng(args.seed)
    if total_descriptors > args.sample_size:
        indices = rng.choice(total_descriptors, size=args.sample_size, replace=False)
        descriptors = descriptors[indices]
    print(f"Дескрипторов для обучения K-Means: {len(descriptors):,}")

    print("Обучение MiniBatchKMeans...")
    kmeans = MiniBatchKMeans(
        n_clusters=args.n_clusters,
        batch_size=4096,
        n_init=3,
        max_iter=200,
        random_state=args.seed,
        verbose=0,
    )
    kmeans.fit(descriptors)

    metadata = {
        "n_clusters": int(kmeans.n_clusters),
        "descriptor_dim": int(descriptors.shape[1]),
        "train_images": len(images),
        "train_images_dirs": [relative_to_base(path) for path in args.images_dir],
        "total_descriptors": int(total_descriptors),
        "sample_size": int(len(descriptors)),
        "max_descriptors_per_image": int(args.max_per_image),
        "sift_params": config.SIFT_PARAMS,
        "sift_image_max_side": config.SIFT_IMAGE_MAX_SIDE,
        "sift_use_root": config.SIFT_USE_ROOT,
        "inertia": float(kmeans.inertia_),
        "seed": int(args.seed),
        "per_image_descriptors": per_image,
    }
    encoder = BowEncoder(kmeans, metadata=metadata)
    encoder.save(args.output)

    elapsed = time.perf_counter() - started
    print(f"Словарь сохранён: {args.output}")
    print(f"Время обучения: {elapsed:.1f} с")


if __name__ == "__main__":
    main()
