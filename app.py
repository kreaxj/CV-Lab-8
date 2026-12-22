from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.config import INDEX_CSV_PATH, KMEANS_PATH
from src.search import ImageSearchIndex


st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
st.title("Поиск похожих изображений")
st.caption("SIFT + BoW + K-Means + cosine kNN")


@st.cache_resource
def load_index() -> ImageSearchIndex:
    return ImageSearchIndex.from_files(
        index_csv=str(INDEX_CSV_PATH),
        kmeans_path=str(KMEANS_PATH),
    )


try:
    index = load_index()
except Exception as exc:
    st.error(f"Не удалось загрузить индекс: {exc}")
    st.info(
        "Сначала обучите K-Means и постройте индекс:\n\n"
        "`python -m src.train_vocab ...`\n\n"
        "`python -m src.build_index ...`"
    )
    st.stop()


uploaded_file = st.file_uploader(
    "Выберите изображение",
    type=["png", "jpg", "jpeg", "webp", "tiff"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image = ImageOps.exif_transpose(image)

    st.subheader("Загруженное изображение")
    st.image(image, width=400)

    k = st.slider("Сколько похожих изображений вернуть", min_value=1, max_value=20, value=5)

    if st.button("Найти похожие"):
        image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        results = index.search(image_bgr, k=k)

        if not results:
            st.warning("На изображении не найдено SIFT-дескрипторов")
        else:
            st.subheader(f"Топ-{len(results)} похожих изображений")
            cols = st.columns(3)

            for i, result in enumerate(results):
                with cols[i % 3]:
                    path = Path(result["path"])
                    if path.exists():
                        st.image(
                            str(path),
                            caption=(
                                f"{path.name}\n"
                                f"cosine distance = {result['distance']:.4f}"
                            ),
                            width="stretch",
                        )
                    else:
                        st.write(f"Файл не найден: {path}")
                        st.write(f"distance = {result['distance']:.4f}")