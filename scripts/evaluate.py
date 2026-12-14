"""Оценка качества поиска на Pascal VOC 2007 по классам объектов.

Для случайных изображений базы выполняется поиск с исключением самого
изображения, после чего считается доля найденных соседей, у которых есть
хотя бы один общий класс VOC.

Пример:
    python scripts/evaluate.py --queries 300 --k 10
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.dataset import resolve_path  # noqa: E402
from src.search import ImageSearcher  # noqa: E402


def read_voc_labels(image_path: str, annotations_dir: Path) -> set[str]:
    xml_path = annotations_dir / f"{Path(image_path).stem}.xml"
    if not xml_path.exists():
        return set()
    root = ET.parse(xml_path).getroot()
    return {
        obj.findtext("name", "").strip()
        for obj in root.findall("object")
        if obj.findtext("name")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument(
        "--output", type=Path, default=config.ARTIFACTS_DIR / "evaluation.json"
    )
    args = parser.parse_args()
    if args.k < 10:
        parser.error("--k должен быть не меньше 10 (метрика P@10)")

    searcher = ImageSearcher()
    annotations_dir = config.DATA_DIR / "VOCdevkit" / "VOC2007" / "Annotations"

    labels = [read_voc_labels(path, annotations_dir) for path in searcher.paths]
    valid_queries = [index for index, classes in enumerate(labels) if classes]
    rng = random.Random(args.seed)
    query_indices = rng.sample(valid_queries, min(args.queries, len(valid_queries)))

    hits_by_k = {rank: 0 for rank in (1, 5, 10) if rank <= args.k}
    hits_by_class: dict[str, list[float]] = defaultdict(list)
    queries_by_class: dict[str, int] = defaultdict(int)

    for query in tqdm(query_indices, desc="Оценка поиска", unit="запрос"):
        _, results = searcher.search(
            resolve_path(searcher.paths[query]),
            k=args.k,
            exclude_id=searcher.ids[query],
        )
        query_classes = labels[query]
        relevance = [
            bool(labels[searcher.path_to_id[result.image_path]] & query_classes)
            for result in results
        ]

        for rank in hits_by_k:
            hits_by_k[rank] += int(relevance[rank - 1]) if len(relevance) >= rank else 0

        for class_name in query_classes:
            queries_by_class[class_name] += 1
            hits_by_class[class_name].extend(
                float(is_relevant) for is_relevant in relevance[:10]
            )

    query_count = len(query_indices)
    metrics = {
        f"P@{rank}": round(hits / query_count, 4)
        for rank, hits in hits_by_k.items()
    }

    per_class = {}
    for class_name, entries in hits_by_class.items():
        per_class[class_name] = {
            "queries": queries_by_class[class_name],
            "P@10": round(sum(entries) / len(entries), 4),
        }

    sorted_classes = sorted(
        per_class.items(), key=lambda item: item[1]["queries"], reverse=True
    )
    table = pd.DataFrame(
        [
            {"класс": name, "запросов": values["queries"], "P@10": values["P@10"]}
            for name, values in sorted_classes
        ]
    )

    print(f"\nБаза: {len(searcher)} изображений, словарь: {searcher.vocabulary_size}")
    print(f"Запросов: {query_count}")
    for name, value in metrics.items():
        print(f"  {name}: {value:.3f}")
    print("\nP@10 по классам (только классы с 5+ запросами):")
    print(table[table["запросов"] >= 5].to_string(index=False))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "database_size": len(searcher),
                "vocabulary_size": searcher.vocabulary_size,
                "queries": query_count,
                "metrics": metrics,
                "per_class": per_class,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nРезультаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
