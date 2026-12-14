"""Streamlit-интерфейс системы поиска похожих изображений (SIFT + BoW)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src import config
from src.dataset import resolve_path
from src.search import ImageSearcher, SearchResult

st.set_page_config(
    page_title="Поиск похожих изображений · SIFT + BoW",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px; }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
        color: #f8fafc;
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 2.1rem; line-height: 1.15; }
    .hero p { margin: 0; opacity: .85; font-size: 1.02rem; }
    .badge {
        display: inline-block;
        padding: .18rem .6rem;
        margin: .45rem .3rem 0 0;
        border-radius: 999px;
        background: rgba(255,255,255,.14);
        border: 1px solid rgba(255,255,255,.22);
        font-size: .78rem;
        letter-spacing: .02em;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: .7rem .9rem;
    }
    div[data-testid="stMetric"] label { color: #475569; }
    .result-title { font-size: .9rem; font-weight: 600; margin-top: .35rem; }
    .muted { color: #64748b; font-size: .82rem; }
    .step-card {
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: .85rem 1rem;
        background: #ffffff;
        height: 100%;
    }
    .step-card b { color: #1d4ed8; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Загрузка модели и индекса
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_searcher() -> ImageSearcher:
    return ImageSearcher()


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    if config.INDEX_META_PATH.exists():
        return json.loads(config.INDEX_META_PATH.read_text(encoding="utf-8"))
    return {}


def artifacts_missing() -> list[str]:
    required = {
        "словарь визуальных слов": config.CODEBOOK_PATH,
        "CSV базы": config.DATABASE_CSV_PATH,
        "матрица векторов": config.VECTORS_PATH,
    }
    return [name for name, path in required.items() if not path.exists()]


def format_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


missing = artifacts_missing()
if missing:
    st.error("Не найдены артефакты: " + ", ".join(missing) + ".")
    st.markdown("Соберите их командами (из корня репозитория):")
    st.code(
        "python scripts/download_data.py\n"
        "python scripts/build_codebook.py --n-clusters 1024\n"
        "python scripts/build_index.py --max-images 2000",
        language="powershell",
    )
    st.stop()

try:
    searcher = load_searcher()
    metadata = load_metadata()
except Exception as error:  # noqa: BLE001
    st.error(f"Не удалось загрузить индекс: {error}")
    st.stop()


# ---------------------------------------------------------------------------
# Заголовок
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>🔎 Поиск похожих изображений</h1>
        <p>Загрузите изображение — система найдёт K ближайших изображений в базе
        по локальным признакам.</p>
        <span class="badge">SIFT / RootSIFT</span>
        <span class="badge">Bag of Visual Words</span>
        <span class="badge">K-Means · 1024 слова</span>
        <span class="badge">косинусный kNN</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Состояние интерфейса
# ---------------------------------------------------------------------------

state_defaults = {
    "sample_path": None,
    "sample_exclude_id": None,
    "uploader_version": 0,
}
for key, value in state_defaults.items():
    st.session_state.setdefault(key, value)

examples_dir = config.BASE_DIR / "assets" / "examples"
examples = sorted(examples_dir.glob("*.jpg")) if examples_dir.exists() else []


with st.sidebar:
    st.markdown("## ⚙️ Параметры")
    k = st.slider("Сколько изображений вернуть", 1, 24, 8)
    st.caption("Поиск выполняется по косинусному расстоянию.")

    st.divider()
    st.markdown("## 📦 База")
    col_a, col_b = st.columns(2)
    col_a.metric(
        "В базе",
        format_int(len(searcher)),
        help="Количество изображений в базе",
    )
    col_b.metric(
        "Слов",
        format_int(searcher.vocabulary_size),
        help="Размер словаря визуальных слов",
    )
    st.caption(
        f"Pascal VOC 2007 · {metadata.get('requested_images', len(searcher))} "
        "изображений"
    )
    st.caption("SIFT: RootSIFT, сторона до 640 px")

    st.divider()
    with st.expander("Как это работает", expanded=False):
        st.markdown(
            """
            1. **SIFT** находит ключевые точки и описывает их 128-мерными
               векторами.
            2. **K-Means** (1024 кластера) обучен на 200 000 дескрипторов —
               это словарь визуальных слов.
            3. Каждое изображение кодируется **гистограммой** частот слов,
               нормированной по L2.
            4. База проиндексирована **NearestNeighbors** из scikit-learn
               с косинусной метрикой.
            5. Запрос кодируется так же, и из базы возвращаются K ближайших
               векторов.
            """
        )
    with st.expander("Оценка качества", expanded=False):
        st.markdown(
            """
            На 300 запросах из базы (leave-one-out) доля соседей,
            совпадающих по классу VOC, составляет:

            * **P@1 ≈ 0.37**
            * **P@10 ≈ 0.34**

            Для класса *person* P@10 ≈ 0.57, для *horse* ≈ 0.50.
            Подробнее: `python scripts/evaluate.py`.
            """
        )


# ---------------------------------------------------------------------------
# Выбор запроса
# ---------------------------------------------------------------------------

st.markdown("### 1. Выберите изображение")
left, right = st.columns([1, 1], gap="large")

with left:
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Загрузите изображение",
            type=["png", "jpg", "jpeg", "webp", "tiff"],
            key=f"uploader_{st.session_state.uploader_version}",
        )
        st.caption("Поддерживаются PNG, JPG, JPEG, WEBP, TIFF.")

        action_col_1, action_col_2 = st.columns(2)
        with action_col_1:
            random_clicked = st.button(
                "🎲 Случайное",
                use_container_width=True,
                help="Возьмёт случайное изображение базы и исключит его из выдачи.",
            )
        with action_col_2:
            reset_clicked = st.button(
                "✖ Сброс",
                use_container_width=True,
            )

        if random_clicked:
            index = random.randrange(len(searcher))
            st.session_state.sample_path = str(resolve_path(searcher.paths[index]))
            st.session_state.sample_exclude_id = searcher.ids[index]
            st.session_state.uploader_version += 1
            st.rerun()

        if reset_clicked:
            st.session_state.sample_path = None
            st.session_state.sample_exclude_id = None
            st.session_state.uploader_version += 1
            st.rerun()


query_image: Image.Image | None = None
query_label = ""
query_origin = ""
exclude_id: int | None = None

if uploaded_file is not None:
    try:
        query_image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        query_label = uploaded_file.name
        query_origin = "Загруженный файл"
    except Exception as error:  # noqa: BLE001
        st.error(f"Не удалось открыть изображение: {error}")
elif st.session_state.sample_path:
    sample_path = Path(st.session_state.sample_path)
    if sample_path.exists():
        query_image = ImageOps.exif_transpose(Image.open(sample_path)).convert("RGB")
        query_label = sample_path.name
        exclude_id = st.session_state.sample_exclude_id
        query_origin = "Пример из базы" if exclude_id is not None else "Готовый пример"
    else:
        st.warning("Файл выбранного примера не найден. Загрузите изображение вручную.")


query_vector = np.zeros(searcher.vocabulary_size, dtype=np.float32)
results: list[SearchResult] = []
elapsed_ms = 0.0

if query_image is not None:
    with st.spinner("Извлекаю SIFT-дескрипторы и ищу ближайших соседей…"):
        started = time.perf_counter()
        query_vector, results = searcher.search(
            query_image, k=k, exclude_id=exclude_id
        )
        elapsed_ms = (time.perf_counter() - started) * 1000

with right:
    with st.container(border=True):
        st.markdown("#### Ваш запрос")
        if query_image is not None:
            st.image(
                query_image,
                caption=f"{query_label} · {query_origin}",
                use_container_width=True,
            )
            width, height = query_image.size
            st.caption(f"Размер: {width} × {height} px")
            if results:
                st.success(
                    f"Найдено {len(results)} похожих изображений "
                    f"за {elapsed_ms:.0f} мс."
                )
            else:
                st.warning(
                    "На изображении не найдено ключевых точек SIFT. "
                    "Попробуйте другой кадр."
                )
        else:
            st.markdown(
                """
                <div class="step-card" style="text-align:center; padding:3rem 1.2rem;">
                    <div style="font-size:3rem;">🖼️</div>
                    <h4 style="margin:.4rem 0;">Здесь появится запрос</h4>
                    <p class="muted">Загрузите файл, выберите пример
                    или возьмите случайное изображение из базы.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

if examples:
    with st.expander(
        "Или выберите готовый пример",
        expanded=query_image is None,
    ):
        for row_start in range(0, len(examples), 4):
            row = examples[row_start: row_start + 4]
            columns = st.columns(4)
            for column, example_path in zip(columns, row):
                with column:
                    st.image(str(example_path), use_container_width=True)
                    if st.button(
                        example_path.stem.title(),
                        key=f"example_{example_path.stem}",
                        use_container_width=True,
                    ):
                        st.session_state.sample_path = str(example_path)
                        st.session_state.sample_exclude_id = None
                        st.session_state.uploader_version += 1
                        st.rerun()


# ---------------------------------------------------------------------------
# Результаты
# ---------------------------------------------------------------------------

if query_image is not None and results:
    st.markdown("### 2. Похожие изображения")

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Время", f"{elapsed_ms:.0f} мс", help="SIFT + кодирование + kNN")
    metric_2.metric(
        "Слов", f"{np.count_nonzero(query_vector)}", help="Активных визуальных слов"
    )
    metric_3.metric(
        "Близость",
        f"{max(result.similarity for result in results):.3f}",
        help="Косинусная близость лучшего результата",
    )
    metric_4.metric(
        "Словарь", format_int(searcher.vocabulary_size), help="Размер BoW-вектора"
    )

    if not config.BASE_IMAGES_DIR.exists():
        st.warning(
            "Файлы изображений базы не найдены. Скачайте данные командой "
            "`python scripts/download_data.py` — пути в таблице при этом корректны."
        )

    gallery_tab, table_tab, vector_tab = st.tabs(
        ["🖼️ Галерея", "📋 Таблица", "📊 Вектор запроса"]
    )

    with gallery_tab:
        columns = st.columns(4)
        for position, result in enumerate(results):
            with columns[position % 4]:
                if result.absolute_path.exists():
                    st.image(
                        str(result.absolute_path),
                        use_container_width=True,
                    )
                else:
                    st.info("Файл изображения недоступен")

                st.markdown(
                    f'<div class="result-title">#{position + 1} · '
                    f"{Path(result.image_path).stem}</div>",
                    unsafe_allow_html=True,
                )
                st.progress(float(np.clip(result.similarity, 0.0, 1.0)))
                st.caption(f"косинусная близость {result.similarity:.3f}")

    with table_tab:
        table = pd.DataFrame(
            [
                {
                    "№": position + 1,
                    "id": result.id,
                    "близость": round(result.similarity, 4),
                    "косинусное расстояние": round(result.distance, 4),
                    "файл": result.image_path,
                }
                for position, result in enumerate(results)
            ]
        )
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption(
            "Косинусное расстояние = 1 − косинусная близость. "
            "Чем меньше расстояние, тем ближе изображение."
        )

    with vector_tab:
        active_words = np.flatnonzero(query_vector)
        if len(active_words) == 0:
            st.warning("Вектор запроса пуст.")
        else:
            top_words = active_words[
                np.argsort(-query_vector[active_words])[:40]
            ]
            chart = pd.DataFrame(
                {
                    "визуальное слово": [f"#{word}" for word in top_words],
                    "вес": query_vector[top_words],
                }
            ).set_index("визуальное слово")
            st.bar_chart(chart, height=340)
            st.caption(
                f"Показаны 40 самых весомых компонент из "
                f"{searcher.vocabulary_size}. Всего активных слов в запросе: "
                f"{len(active_words)}."
            )

elif query_image is not None:
    st.info(
        "Ключевые точки не найдены — BoW-вектор пуст. "
        "Попробуйте изображение с большим количеством деталей."
    )


if query_image is None:
    st.markdown("### Как устроена система")
    cards = st.columns(3)
    with cards[0]:
        st.markdown(
            """
            <div class="step-card">
                <b>1 · Признаки</b><br>
                SIFT находит устойчивые локальные особенности: углы, границы,
                текстуры. Descriptor = 128 чисел.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cards[1]:
        st.markdown(
            """
            <div class="step-card">
                <b>2 · Словарь</b><br>
                K-Means на 1024 кластера превращает дескрипторы в «визуальные
                слова». Изображение — нормированная гистограмма слов.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cards[2]:
        st.markdown(
            """
            <div class="step-card">
                <b>3 · Поиск</b><br>
                NearestNeighbors сравнивает вектор запроса с 2000 векторами базы
                по косинусному расстоянию и возвращает K соседей.
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
st.caption(
    "Лабораторная работа №8 · Компьютерное зрение · "
    "SIFT / RootSIFT + Bag of Visual Words + scikit-learn + Streamlit"
)
