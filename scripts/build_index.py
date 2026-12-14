"""Построение базы изображений: BoW-векторы для всех изображений базы.

Результат:
  * artifacts/database.csv   — колонки id, image_path, vector;
  * artifacts/bow_vectors.npy — матрица векторов для быстрой загрузки;
  * artifacts/index_meta.json — служебная информация об индексе.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.dataset import list_images, relative_to_base, sample_images  # noqa: E402
from src.features import BowEncoder, create_sift  # noqa: E402


def vector_to_string(vector: np.ndarray, precision: int = 6) -> str:
    """Компактное строковое представление вектора для CSV."""
    return " ".join(f"{value:.{precision}f}" for value in vector)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=config.BASE_IMAGES_DIR)
    parser.add_argument("--codebook", type=Path, default=config.CODEBOOK_PATH)
    parser.add_argument("--output-csv", type=Path, default=config.DATABASE_CSV_PATH)
    parser.add_argument("--output-vectors", type=Path, default=config.VECTORS_PATH)
    parser.add_argument("--output-meta", type=Path, default=config.INDEX_META_PATH)
    parser.add_argument(
        "--max-images",
        type=int,
        default=2000,
        help="сколько изображений взять в базу (None — все)",
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    started = time.perf_counter()
    encoder = BowEncoder.load(args.codebook)
    images = sample_images(list_images(args.images_dir), args.max_images, args.seed)
    print(f"Изображений в базе: {len(images)}")
    print(f"Размер словаря: {encoder.n_clusters}")

    sift = create_sift()
    rows: list[dict] = []
    vectors: list[np.ndarray] = []
    skipped = 0

    for image_id, path in enumerate(
        tqdm(images, desc="Кодирование базы", unit="img")
    ):
        vector = encoder.encode_image(path, sift=sift)
        if not np.any(vector):
            skipped += 1
            continue
        rows.append(
            {
                "id": len(rows),
                "image_path": relative_to_base(path),
                "vector": vector_to_string(vector),
            }
        )
        vectors.append(vector)

    if not rows:
        raise RuntimeError("Не удалось построить ни одного BoW-вектора")

    matrix = np.stack(vectors).astype(np.float32)
    args.output_vectors.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_vectors, matrix)

    dataframe = pd.DataFrame(rows, columns=["id", "image_path", "vector"])
    dataframe.to_csv(args.output_csv, index=False)

    metadata = {
        "database_size": int(len(rows)),
        "requested_images": int(len(images)),
        "skipped_images": int(skipped),
        "n_clusters": int(encoder.n_clusters),
        "vector_dim": int(matrix.shape[1]),
        "base_images_dir": relative_to_base(args.images_dir),
        "database_csv": relative_to_base(args.output_csv),
        "vectors_npy": relative_to_base(args.output_vectors),
        "seed": int(args.seed),
        "build_seconds": round(time.perf_counter() - started, 2),
    }
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)
    args.output_meta.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"CSV с базой: {args.output_csv}")
    print(f"Матрица векторов: {args.output_vectors} {matrix.shape}")
    print(f"Пропущено изображений без дескрипторов: {skipped}")
    print(f"Готово за {time.perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()
