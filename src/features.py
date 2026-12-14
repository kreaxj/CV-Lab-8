"""Извлечение SIFT-дескрипторов и кодирование изображений в BoW-вектор."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config

ImageSource = Union[str, Path, Image.Image, np.ndarray]


def create_sift() -> cv2.SIFT:
    """Создаёт экстрактор SIFT с параметрами из config."""
    return cv2.SIFT_create(**config.SIFT_PARAMS)


def load_rgb_image(
    source: ImageSource,
    max_side: int = config.SIFT_IMAGE_MAX_SIDE,
) -> np.ndarray:
    """Загружает изображение в RGB, применяя EXIF-ориентацию и уменьшение.

    source может быть путём, PIL-изображением (например, из Streamlit) или
    готовым numpy-массивом.
    """
    if isinstance(source, np.ndarray):
        rgb = source
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        elif rgb.shape[2] == 4:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
    else:
        if isinstance(source, Image.Image):
            image = source
        else:
            image = Image.open(source)
        image = ImageOps.exif_transpose(image).convert("RGB")
        rgb = np.asarray(image)

    if max_side and max(rgb.shape[:2]) > max_side:
        height, width = rgb.shape[:2]
        scale = max_side / max(height, width)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)

    return np.ascontiguousarray(rgb)


def to_root_sift(descriptors: np.ndarray) -> np.ndarray:
    """Преобразование SIFT -> RootSIFT (L1-нормировка и поэлементный корень)."""
    descriptors = descriptors.astype(np.float32, copy=True)
    descriptors /= descriptors.sum(axis=1, keepdims=True) + 1e-7
    np.sqrt(descriptors, out=descriptors)
    return descriptors


def extract_descriptors(
    image: ImageSource,
    sift: Optional[cv2.SIFT] = None,
    max_side: int = config.SIFT_IMAGE_MAX_SIDE,
) -> np.ndarray:
    """Возвращает (N, 128) float32 дескрипторы SIFT (или RootSIFT)."""
    rgb = load_rgb_image(image, max_side=max_side)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sift = sift or create_sift()
    _, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 128), dtype=np.float32)
    descriptors = descriptors.astype(np.float32, copy=False)
    if config.SIFT_USE_ROOT:
        descriptors = to_root_sift(descriptors)
    return descriptors


class BowEncoder:
    """Кодирует изображение в нормированную гистограмму визуальных слов."""

    def __init__(self, kmeans: Any, metadata: Optional[Dict[str, Any]] = None):
        self.kmeans = kmeans
        self.metadata: Dict[str, Any] = metadata or {}
        self.n_clusters = int(kmeans.n_clusters)

    def encode_descriptors(self, descriptors: np.ndarray) -> np.ndarray:
        """Строит L2-нормированную гистограмму кластеров для дескрипторов."""
        histogram = np.zeros(self.n_clusters, dtype=np.float32)
        if descriptors is not None and len(descriptors) > 0:
            labels = self.kmeans.predict(descriptors.astype(np.float32, copy=False))
            counts = np.bincount(labels, minlength=self.n_clusters)
            histogram[: len(counts)] = counts.astype(np.float32)

        norm = float(np.linalg.norm(histogram))
        if norm > 0:
            histogram /= norm
        return histogram

    def encode_image(
        self,
        image: ImageSource,
        sift: Optional[cv2.SIFT] = None,
    ) -> np.ndarray:
        """Извлекает SIFT-дескрипторы и кодирует изображение в BoW-вектор."""
        descriptors = extract_descriptors(image, sift=sift)
        return self.encode_descriptors(descriptors)

    def save(self, path: Union[str, Path] = config.CODEBOOK_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Union[str, Path] = config.CODEBOOK_PATH) -> "BowEncoder":
        with Path(path).open("rb") as file:
            encoder = pickle.load(file)
        if not isinstance(encoder, cls):
            raise TypeError(f"В {path} лежит не BowEncoder")
        return encoder
