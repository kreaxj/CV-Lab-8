import cv2
import numpy as np


def extract_sift_descriptors(image_bgr: np.ndarray) -> np.ndarray:
    """Извлекает SIFT-дескрипторы. Возвращает массив (N, 128) float32."""
    if image_bgr is None or image_bgr.size == 0:
        return np.empty((0, 128), dtype=np.float32)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32)

    return descriptors.astype(np.float32)


def image_to_bow_vector(image_bgr: np.ndarray, kmeans) -> np.ndarray:
    """Кодирует изображение в нормированную гистограмму визуальных слов."""
    descriptors = extract_sift_descriptors(image_bgr)
    n_clusters = int(kmeans.n_clusters)

    if len(descriptors) == 0:
        return np.zeros(n_clusters, dtype=np.float32)

    labels = kmeans.predict(descriptors)
    histogram = np.bincount(labels, minlength=n_clusters).astype(np.float32)

    norm = np.linalg.norm(histogram)
    if norm > 0:
        histogram /= norm

    return histogram