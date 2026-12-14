# Поиск похожих изображений: SIFT + Bag of Visual Words

Учебный проект по компьютерному зрению: система принимает изображение и
возвращает **K наиболее похожих изображений** из базы. Поиск работает по
локальным признакам: ключевые точки SIFT → словарь визуальных слов K-Means →
нормированная BoW-гистограмма → косинусный kNN.

В репозитории уже лежат обученный словарь и проиндексированная база, поэтому
для запуска интерфейса достаточно установить зависимости, скачать изображения
базы и выполнить `streamlit run app.py`.

![Интерфейс Streamlit](docs/screenshot.png)

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-SIFT-5C3EE8?logo=opencv&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-KMeans%20%2B%20kNN-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white">
</p>

---

## Быстрый старт

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python scripts/download_data.py          # COCO128 + Pascal VOC 2007 test (~440 МБ)
python -m streamlit run app.py
```

Интерфейс откроется по адресу `http://localhost:8501`.

> Артефакты `artifacts/codebook.pkl`, `artifacts/database.csv` и
> `artifacts/bow_vectors.npy` уже закоммичены. Изображения базы в Git не
> хранятся (они весят сотни мегабайт) — их скачивает `scripts/download_data.py`.
> Без изображений поиск и таблица результатов работают, но превью в галерее
> будут недоступны.

---

## Как это работает

```mermaid
flowchart LR
    A[Обучающие изображения<br/>COCO128 + VOC] --> B[SIFT / RootSIFT]
    B --> C[200 000 дескрипторов]
    C --> D[K-Means<br/>1024 кластера]
    D --> E[(codebook.pkl)]

    F[Изображения базы<br/>2000 VOC] --> G[SIFT / RootSIFT]
    E --> H[BoW-кодирование]
    G --> H
    H --> I[(database.csv<br/>bow_vectors.npy)]

    Q[Запрос пользователя] --> R[SIFT / RootSIFT]
    R --> S[BoW-вектор]
    E --> S
    S --> T[NearestNeighbors<br/>cosine]
    I --> T
    T --> U[K изображений]
```

### Соответствие шагам задания

| Шаг | Что сделано | Где смотреть |
| --- | --- | --- |
| 1. Два набора данных | COCO128 — обучение словаря; Pascal VOC 2007 test — база | `scripts/download_data.py`, `src/config.py` |
| 2. SIFT-дескрипторы | 1200 обучающих изображений, 761 048 дескрипторов, случайная выборка 200 000 | `scripts/build_codebook.py` |
| 3. Кластеризация | `MiniBatchKMeans`, 1024 кластера, сохранение через `pickle` | `artifacts/codebook.pkl` |
| 4. Кодирование изображения | гистограмма частот кластеров, L2-нормировка | `src/features.py` (`BowEncoder`) |
| 5. Индексация базы | 2000 изображений, колонки `id`, `image_path`, `vector` | `artifacts/database.csv` |
| 6. Поиск K ближайших | `NearestNeighbors(metric="cosine", algorithm="brute")` | `src/search.py` |
| 7. Интерфейс | загрузка файла, примеры, галерея, таблица, визуализация вектора | `app.py` |

---

## Данные

| Набор | Роль | Размер |
| --- | --- | --- |
| [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) | обучение словаря | 128 изображений |
| [Pascal VOC 2007 test](https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar) | словарь + база | 4952 изображения |
| Итоговый обучающий набор | случайные 1200 из пула COCO128 + VOC (49 COCO + 1151 VOC) | 1200 изображений |
| Итоговая база | случайные 2000 VOC, seed 42 | 2000 изображений |

Изображения базы и обучающие изображения не пересекаются: при обучении словаря
используется `--exclude-csv artifacts/database.csv`. Сами файлы данных лежат в
`data/` и исключены из Git.

### Параметры

| Параметр | Значение |
| --- | --- |
| Детектор/дескриптор | SIFT, `contrastThreshold=0.04`, `edgeThreshold=10`, `sigma=1.6` |
| Нормализация дескрипторов | RootSIFT: L1-нормировка + поэлементный корень |
| Максимальная сторона изображения | 640 px |
| Словарь | 1024 кластера (`MiniBatchKMeans`, `batch_size=4096`, `n_init=3`) |
| Обучающая выборка | 200 000 дескрипторов из 761 048 |
| Вектор изображения | 1024-мерная L2-нормированная гистограмма |
| Метрика поиска | косинусное расстояние, точный brute-force |
| Время запроса | ~50–100 мс (SIFT + кодирование + kNN) |

---

## Артефакты

| Файл | Содержимое |
| --- | --- |
| `artifacts/codebook.pkl` | `BowEncoder`: обученный K-Means + метаданные (pickle) |
| `artifacts/database.csv` | `id`, `image_path`, `vector` — вектор записан строкой из 1024 чисел |
| `artifacts/bow_vectors.npy` | матрица `2000 × 1024` (`float32`) для быстрой загрузки |
| `artifacts/index_meta.json` | размер базы, размерность, параметры сборки |
| `artifacts/evaluation.json` | метрики P@K и P@10 по классам VOC |

`database.csv` удобно открывать через Pandas:

```python
import pandas as pd

df = pd.read_csv("artifacts/database.csv")
print(df.columns.tolist())        # ['id', 'image_path', 'vector']
print(df.iloc[0]["image_path"])
```

Вектор в CSV хранится через пробел, чтобы файл оставался табличным и
человекочитаемым. Приложение для скорости загружает `bow_vectors.npy`, а CSV
использует как переносимый источник путей и «сырое» представление базы.

---

## Воспроизведение с нуля

### 1. Данные

```bash
python scripts/download_data.py
```

Скрипт идемпотентен: уже скачанные архивы и распакованные папки пропускаются.

### 2. Словарь визуальных слов

Базовый вариант — только COCO128 (ровно как в первой части задания):

```bash
python scripts/build_codebook.py --n-clusters 1024
```

Расширенный вариант, которым собраны артефакты в репозитории: 1200 изображений
COCO128 + VOC, без пересечения с базой. Сначала нужен хотя бы один проход
`build_index.py`, чтобы появился `database.csv` для `--exclude-csv`:

```bash
# первый проход: база и словарь на COCO128
python scripts/build_codebook.py --n-clusters 1024
python scripts/build_index.py --max-images 2000

# второй проход: более разнообразный словарь на 1200 изображениях
python scripts/build_codebook.py --images-dir data/coco128/images/train2017 data/VOCdevkit/VOC2007/JPEGImages --exclude-csv artifacts/database.csv --max-images 1200 --n-clusters 1024 --sample-size 200000 --max-per-image 800

# пересобрать базу с новым словарём
python scripts/build_index.py --max-images 2000
```

### 3. Индексация базы

```bash
python scripts/build_index.py --max-images 2000
```

Скрипт кодирует изображения, пишет `database.csv`, `bow_vectors.npy` и
`index_meta.json`. Изображения без SIFT-точек пропускаются (в текущей базе
таких нет).

### 4. Оценка качества

```bash
python scripts/evaluate.py --queries 300 --k 10
```

Для случайных изображений базы выполняется поиск с исключением самого
изображения. Сосед считается релевантным, если у него есть хотя бы один общий
класс объекта Pascal VOC с запросом.

---

## Результаты

Оценка на 300 запросах из базы (leave-one-out):

| Метрика | Значение |
| --- | --- |
| P@1 | **0.367** |
| P@5 | **0.320** |
| P@10 | **0.337** |

Случайный выбор 10 изображений даёт P@10 ≈ 0.25, поэтому результат выше
случайного, но локальные признаки без пространственного контекста не решают
задачу семантического поиска полностью.

P@10 по классам (фрагмент, классы с 5+ запросами):

| Класс | Запросов | P@10 |
| --- | ---: | ---: |
| person | 132 | 0.572 |
| horse | 22 | 0.505 |
| bus | 8 | 0.438 |
| diningtable | 13 | 0.400 |
| bicycle | 16 | 0.394 |
| chair | 30 | 0.393 |
| car | 54 | 0.391 |
| sofa | 22 | 0.386 |
| dog | 33 | 0.233 |
| bird | 21 | 0.176 |

Люди, лошади, машины и интерьеры находятся заметно лучше, чем, например, птицы
или собаки: BoW описывает текстуры и локальные структуры, а не семантику
объекта. Это ограничение подхода, а не ошибка индексации.

### Что проверялось дополнительно

В ходе работы сравнивались варианты:

* TF-IDF-взвешивание слов — P@10 изменился в пределах шума (0.337 → 0.349);
* пространственная пирамида 1×1 + 2×2 — **ухудшила** P@10 (0.287);
* переранжирование шортлиста по числу SIFT-совпадений — не улучшило P@10 и
  добавило ~2 с на запрос;
* прямое SIFT-сопоставление со всей базой — P@10 ≈ 0.19, то есть заметно хуже
  BoW.

Поэтому в финальной версии оставлен классический BoW: он даёт лучшее качество
при простой и быстрой реализации.

---

## Интерфейс Streamlit

`app.py` реализует:

* загрузку изображения (`st.file_uploader`, поддерживаются PNG/JPG/JPEG/WEBP/TIFF);
* корректную ориентацию по EXIF (`ImageOps.exif_transpose`);
* выбор K слайдером (1–24);
* случайное изображение из базы и готовые примеры;
* галерею результатов с косинусной близостью и progress-bar;
* таблицу с `id`, расстоянием и путём до файла;
* график 40 самых весомых визуальных слов запроса;
* подсказки по запуску, если артефакты или изображения отсутствуют.

Запуск:

```bash
python -m streamlit run app.py
```

---

## Структура репозитория

```text
.
├── app.py                      # Streamlit-интерфейс
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml             # тема и настройки Streamlit
├── src/
│   ├── config.py               # пути и параметры SIFT/K-Means
│   ├── dataset.py              # поиск и сэмплирование изображений
│   ├── features.py             # SIFT, RootSIFT, BowEncoder, pickle
│   └── search.py               # ImageSearcher, косинусный kNN
├── scripts/
│   ├── download_data.py        # COCO128 + VOC 2007 test
│   ├── build_codebook.py       # обучение словаря
│   ├── build_index.py          # BoW-индексация базы
│   └── evaluate.py             # P@K и метрики по классам
├── artifacts/                  # словарь и индекс (закоммичены)
├── assets/examples/            # примеры для интерфейса
└── data/                       # датасеты (исключены из Git)
```

---

## Ограничения и направления развития

* BoW теряет пространственное расположение точек: две текстуры могут совпасть
  у разных объектов. Помогают spatial pyramid, VLAD/Fisher vectors или
  геометрическая верификация (RANSAC).
* Словарь обучался на COCO128 + VOC; для другого домена (медицина, документы,
  спутниковые снимки) его стоит переобучить на своих изображениях.
* Точный перебор 2000 × 1024 занимает десятки миллисекунд. При базе в миллионы
  изображений имеет смысл перейти на FAISS (IVF/HNSW) или приближённый поиск.
* Для семантического поиска можно добавить эмбеддинги CNN/CLIP и смешивать их
  с BoW, сохранив ключевые точки как отдельный канал признаков.

---

## Технологии

Python 3.12, OpenCV (SIFT), NumPy, scikit-learn (`MiniBatchKMeans`,
`NearestNeighbors`), Pandas, Pillow, Streamlit, tqdm.

Проект выполнен в рамках лабораторной работы №8 по компьютерному зрению.
