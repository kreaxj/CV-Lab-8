"""Поиск K ближайших изображений в базе BoW-векторов."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from . import config
from .dataset import resolve_path
from .features import BowEncoder, ImageSource, create_sift


@dataclass(frozen=True)
class SearchResult:
    """Одно найденное изображение."""

    id: int
    image_path: str
    absolute_path: Path
    distance: float
    similarity: float


class ImageSearcher:
    """Загружает словарь, базу векторов и выполняет поиск по косинусному расстоянию."""

    def __init__(
        self,
        codebook_path: Union[str, Path] = config.CODEBOOK_PATH,
        database_csv_path: Union[str, Path] = config.DATABASE_CSV_PATH,
        vectors_path: Union[str, Path] = config.VECTORS_PATH,
    ):
        self.encoder = BowEncoder.load(codebook_path)

        vectors = np.load(vectors_path).astype(np.float32)
        dataframe = pd.read_csv(database_csv_path)
        if len(dataframe) != len(vectors):
            raise ValueError(
                "Количество строк в database.csv не совпадает с числом векторов"
            )

        # На случай, если векторы сохранялись без нормировки.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = vectors / norms

        self.paths = dataframe["image_path"].astype(str).tolist()
        self.ids = dataframe["id"].astype(int).tolist()
        self.path_to_id = dict(zip(self.paths, self.ids))

        self.neighbors = NearestNeighbors(
            n_neighbors=min(len(self.vectors), 100),
            metric="cosine",
            algorithm="brute",
        )
        self.neighbors.fit(self.vectors)
        self.sift = create_sift()

    def __len__(self) -> int:
        return len(self.vectors)

    @property
    def vocabulary_size(self) -> int:
        return self.encoder.n_clusters

    def encode(self, image: ImageSource) -> np.ndarray:
        return self.encoder.encode_image(image, sift=self.sift)

    def search(
        self,
        image: ImageSource,
        k: int = 10,
        exclude_id: Optional[int] = None,
    ) -> tuple[np.ndarray, list[SearchResult]]:
        """Возвращает BoW-вектор запроса и список из k ближайших изображений.

        exclude_id позволяет исключить само изображение из выдачи, например
        когда запросом служит картинка, уже находящаяся в базе.
        """
        query = self.encode(image)
        if not np.any(query):
            return query, []

        k = max(1, min(int(k), len(self.vectors)))
        n_neighbors = min(
            len(self.vectors), k + (1 if exclude_id is not None else 0)
        )
        distances, indices = self.neighbors.kneighbors(
            query.reshape(1, -1), n_neighbors=n_neighbors
        )

        results: list[SearchResult] = []
        for distance, index in zip(distances[0], indices[0]):
            index = int(index)
            if exclude_id is not None and self.ids[index] == exclude_id:
                continue
            distance = float(distance)
            results.append(
                SearchResult(
                    id=self.ids[index],
                    image_path=self.paths[index],
                    absolute_path=resolve_path(self.paths[index]),
                    distance=distance,
                    similarity=1.0 - distance,
                )
            )
            if len(results) >= k:
                break

        return query, results
