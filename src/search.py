import json
import pickle

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .features import image_to_bow_vector


class ImageSearchIndex:
    def __init__(self, kmeans, df: pd.DataFrame, vectors: np.ndarray, nn: NearestNeighbors):
        self.kmeans = kmeans
        self.df = df.reset_index(drop=True)
        self.vectors = vectors
        self.nn = nn

    @classmethod
    def from_files(cls, index_csv: str, kmeans_path: str) -> "ImageSearchIndex":
        with open(kmeans_path, "rb") as f:
            kmeans = pickle.load(f)

        df = pd.read_csv(index_csv)
        if df.empty:
            raise RuntimeError("Индекс пуст")

        vectors = np.array([json.loads(v) for v in df["vector"]], dtype=np.float32)
        if vectors.ndim != 2:
            raise RuntimeError("Некорректная размерность векторов индекса")

        nn = NearestNeighbors(metric="cosine", algorithm="brute")
        nn.fit(vectors)

        return cls(kmeans=kmeans, df=df, vectors=vectors, nn=nn)

    def search(self, image_bgr: np.ndarray, k: int = 5) -> list[dict]:
        query = image_to_bow_vector(image_bgr, self.kmeans).astype(np.float32)
        if np.linalg.norm(query) == 0:
            return []

        n_neighbors = min(k, len(self.df))
        distances, indices = self.nn.kneighbors(
            query.reshape(1, -1),
            n_neighbors=n_neighbors,
        )

        results = []
        for distance, index in zip(distances[0], indices[0]):
            row = self.df.iloc[int(index)]
            results.append(
                {
                    "id": int(row["id"]),
                    "path": str(row["path"]),
                    "distance": float(distance),
                    "similarity": float(1.0 - distance),
                }
            )
        return results