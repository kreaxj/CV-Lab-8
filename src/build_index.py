import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .features import image_to_bow_vector
from .utils import list_images, read_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True, help="Директория с базой изображений")
    parser.add_argument("--kmeans", default="artifacts/kmeans.pkl")
    parser.add_argument("--output", default="artifacts/index.csv")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.kmeans, "rb") as f:
        kmeans = pickle.load(f)

    images = list_images(args.images_dir)
    if args.limit:
        images = images[: args.limit]

    rows = []
    for path in tqdm(images, desc="Индексация"):
        try:
            image = read_image(path)
            vector = image_to_bow_vector(image, kmeans)
        except Exception as exc:
            print(f"Пропуск {path}: {exc}")
            continue

        rows.append(
            {
                "id": len(rows),
                "path": str(path),
                "vector": json.dumps(vector.tolist()),
            }
        )

    df = pd.DataFrame(rows, columns=["id", "path", "vector"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Индекс сохранён: {args.output}, изображений: {len(df)}")


if __name__ == "__main__":
    main()