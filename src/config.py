"""Общие пути и параметры проекта."""

from pathlib import Path

# Корень репозитория (папка, в которой лежат app.py и README.md).
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Наборы данных.
TRAIN_IMAGES_DIR = DATA_DIR / "coco128" / "images" / "train2017"
BASE_IMAGES_DIR = DATA_DIR / "VOCdevkit" / "VOC2007" / "JPEGImages"

# Артефакты, которые создаются скриптами обучения и индексации.
CODEBOOK_PATH = ARTIFACTS_DIR / "codebook.pkl"
DATABASE_CSV_PATH = ARTIFACTS_DIR / "database.csv"
VECTORS_PATH = ARTIFACTS_DIR / "bow_vectors.npy"
INDEX_META_PATH = ARTIFACTS_DIR / "index_meta.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Параметры SIFT. Изображения уменьшаются, чтобы дескрипторы описывали
# сопоставимые по масштабу области и индексация шла достаточно быстро.
SIFT_IMAGE_MAX_SIDE = 640
SIFT_PARAMS = {
    "nfeatures": 0,
    "contrastThreshold": 0.04,
    "edgeThreshold": 10,
    "sigma": 1.6,
}
# RootSIFT (L1-нормировка + корень) заметно повышает устойчивость
# сопоставления дескрипторов и качество BoW-поиска.
SIFT_USE_ROOT = True

# Параметры словаря визуальных слов (K-Means).
BOW_N_CLUSTERS = 2048
BOW_TRAIN_SAMPLE_SIZE = 200_000
BOW_MAX_DESCRIPTORS_PER_IMAGE = 2_000

RANDOM_SEED = 42
