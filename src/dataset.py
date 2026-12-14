"""Работа со списками изображений на диске."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, List

from . import config


def list_images(directory: Path, recursive: bool = False) -> List[Path]:
    """Возвращает отсортированный список изображений из директории."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(
            f"Директория с изображениями не найдена: {directory}. "
            "Сначала запустите scripts/download_data.py"
        )

    pattern = "**/*" if recursive else "*"
    images = [
        path
        for path in directory.glob(pattern)
        if path.is_file() and path.suffix.lower() in config.IMAGE_EXTENSIONS
    ]
    return sorted(images)


def sample_images(
    images: Iterable[Path],
    limit: int | None,
    seed: int = config.RANDOM_SEED,
) -> List[Path]:
    """Случайно выбирает limit изображений (порядок стабилизирован seed)."""
    images = list(images)
    if limit is None or limit >= len(images):
        return images
    rng = random.Random(seed)
    return sorted(rng.sample(images, limit))


def relative_to_base(path: Path) -> str:
    """Путь относительно корня репозитория, с прямыми слэшами."""
    try:
        return Path(path).resolve().relative_to(config.BASE_DIR).as_posix()
    except ValueError:
        return Path(path).as_posix()


def resolve_path(relative_path: str) -> Path:
    """Превращает путь из базы обратно в абсолютный."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return (config.BASE_DIR / path).resolve()
