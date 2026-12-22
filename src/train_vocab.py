import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm

from .features import extract_sift_descriptors
from .utils import list_images, read_image


def collect_descriptors(images, max_descriptors: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arrays = []

    for path in tqdm(images, desc="Извлечение SIFT"):
        try:
            image = read_image(path)
            descriptors = extract_sift_descriptors(image)
        except Exception as exc:
            print(f"Пропуск {path}: {exc}")
            continue

        if len(descriptors) > 0:
            arrays.append(descriptors)

    if not arrays:
        raise RuntimeError("Не удалось извлечь ни одного SIFT-дескриптора")

    all_descriptors = np.concatenate(arrays, axis=0)
    print(f"Всего дескрипторов: {len(all_descriptors)}")

    if max_descriptors and len(all_descriptors) > max_descriptors:
        indices = rng.choice(len(all_descriptors), size=max_descriptors, replace=False)
        all_descriptors = all_descriptors[indices]
        print(f"Случайно выбрано: {len(all_descriptors)}")

    return all_descriptors.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True, help="Директория с обучающими изображениями")
    parser.add_argument("--output", default="artifacts/kmeans.pkl")
    parser.add_argument("--n-clusters", type=int, default=512)
    parser.add_argument("--max-descriptors", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    images = list_images(args.train_dir)
    if args.limit:
        images = images[: args.limit]

    print(f"Обучающих изображений: {len(images)}")
    descriptors = collect_descriptors(images, args.max_descriptors, args.seed)

    kmeans = KMeans(
        n_clusters=args.n_clusters,
        random_state=args.seed,
        n_init=args.n_init,
        verbose=1,
    )
    kmeans.fit(descriptors)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(kmeans, f)

    print(f"Модель K-Means сохранена: {args.output}")


if __name__ == "__main__":
    main()