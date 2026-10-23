"""KAZE keypoints + VGG descriptors and VLAD encoding for the SVM baseline (Deitsch et al. 2019, Sec. 3.1).

Feature extraction lives in a module (not the notebook) so joblib worker processes can import it on Windows.
"""

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

DESC_DIM = 120  # VGG_120 descriptor variant, as in the paper


def kaze_vgg(image: np.ndarray, kaze_threshold: float = 0.001) -> np.ndarray:
    """Detect KAZE keypoints and describe them with the 120-d VGG descriptor. Returns (n, 120) float32."""
    kaze = cv2.KAZE_create(threshold=kaze_threshold)
    vgg = cv2.xfeatures2d.VGG_create()  # default scale_factor 6.25 is the one recommended for KAZE keypoints
    kps = kaze.detect(image, None)
    if not kps:
        return np.zeros((0, DESC_DIM), np.float32)
    _, desc = vgg.compute(image, kps)
    return np.zeros((0, DESC_DIM), np.float32) if desc is None else desc.astype(np.float32)


def fit_codebook(descs: list, n_clusters: int, n_samples: int, seed: int) -> MiniBatchKMeans:
    """Mini-batch k-means on a random subset of the descriptors from the given images."""
    rng = np.random.default_rng(seed)
    pool = np.concatenate([d for d in descs if len(d)])
    pick = rng.choice(len(pool), size=min(n_samples, len(pool)), replace=False)
    return MiniBatchKMeans(n_clusters=n_clusters, batch_size=4096, n_init=3, random_state=seed).fit(pool[pick])


def vlad(desc: np.ndarray, km: MiniBatchKMeans, rho: float = 0.5) -> np.ndarray:
    """VLAD: per-cluster sum of residuals, then power normalisation and L2 normalisation."""
    centers = km.cluster_centers_
    v = np.zeros_like(centers)
    if len(desc):
        assign = km.predict(desc)
        np.add.at(v, assign, desc - centers[assign])
    v = v.ravel()
    v = np.sign(v) * np.abs(v) ** rho
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
