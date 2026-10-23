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


def load_or_extract(images, kaze_threshold: float, cache_dir, n_jobs: int = -1) -> list:
    """KAZE/VGG descriptors for every image, cached per threshold in cache_dir."""
    from joblib import Parallel, delayed

    path = cache_dir / f"kaze_vgg_t{kaze_threshold}.npz"
    if path.exists():
        z = np.load(path)
        return np.split(z["desc"], z["offsets"][1:-1])
    descs = Parallel(n_jobs=n_jobs)(delayed(kaze_vgg)(im, kaze_threshold) for im in images)
    offsets = np.cumsum([0] + [len(d) for d in descs])
    np.savez_compressed(path, desc=np.concatenate(descs), offsets=offsets)
    return descs


def encode_vlad(descs: list, train_idx: np.ndarray, K: int, n_codebooks: int, subset: float,
                n_samples: int, seed: int) -> np.ndarray:
    """Concatenated VLAD vectors from n_codebooks codebooks, each fitted on a random subset of training images."""
    rng = np.random.default_rng(seed)
    blocks = []
    for m in range(n_codebooks):
        pick = rng.choice(train_idx, size=int(subset * len(train_idx)), replace=False)
        km = fit_codebook([descs[j] for j in pick], K, n_samples, seed=seed + m)
        blocks.append(np.stack([vlad(d, km) for d in descs]).astype(np.float32))
    return np.concatenate(blocks, axis=1)


# PCA settings: (n_components, whiten). A float keeps that share of the variance.
PCA_MODES = {
    "whiten99": (0.99, True),   # paper-style whitening, 99 % variance
    "pca99": (0.99, False),     # same components, no whitening
    "whiten512": (512, True),   # whitening on the top 512 components only
}


def reduce_features(X: np.ndarray, train_idx: np.ndarray, mode: str, seed: int) -> np.ndarray:
    """PCA fitted on the training rows (optionally whitened), then L2 normalisation."""
    from sklearn.decomposition import PCA

    n_components, whiten = PCA_MODES[mode]
    Z = PCA(n_components=n_components, whiten=whiten, random_state=seed).fit(X[train_idx]).transform(X)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
