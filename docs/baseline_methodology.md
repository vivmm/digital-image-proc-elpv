# Baseline Methodology

This document describes how the two reference baselines from Deitsch et al. (2019) are reproduced: a fine-tuned VGG-19 CNN and a hand-crafted KAZE/VGG + VLAD + linear SVM pipeline. All later methods in [approch.md](approch.md) are checked against these numbers.

> Deitsch, S., Christlein, V., Berger, S., Buerhop-Lutz, C., Maier, A., Gallwitz, F., Riess, C. *Automatic classification of defective photovoltaic module cells in electroluminescence images.* Solar Energy 185 (2019), 455–468.

| Notebook | Method | Paper result |
|---|---|---|
| [02_baseline_vgg19](../notebooks/02_baseline_vgg19.ipynb) | VGG-19, ImageNet-pretrained, regression on defect probability | 88.42% accuracy |
| [03_baseline_svm](../notebooks/03_baseline_svm.ipynb) | KAZE keypoints + VGG descriptors, VLAD, linear SVM | 82.44% accuracy, 82.52% F1, 88.51% ROC AUC |

## 1. Data and split

Both baselines use the same data loading and split, defined in [elpv_common.py](../notebooks/elpv_common.py).

- **Dataset**: ELPV, 2,624 grayscale cells of 300×300 px from 44 modules. Each cell has a module type (mono or poly) and a defect probability p ∈ {0, 0.33, 0.67, 1.0}.
- **Label classes**: p is mapped to a class index 0–3 (`cls = round(3p)`); the 0.3333/0.6666 values in `labels.csv` are snapped to exact levels.
- **Binary view** (as in the paper, Table 2): a cell is *defective* if p > 0, otherwise *functional*. The two uncertain levels (0.33 and 0.67) get a **confidence weight** equal to p; confident labels (0 and 1) get weight 1.
- **Split**: one fixed 75/25 train/test split (1,968 / 656 cells), stratified jointly by module type and class, seed 42. It is created in [01_eda](../notebooks/01_eda.ipynb) and saved to `data/split.csv`. Every method reads this file, so all results use the same test cells.
- The test set is used **only** for the final evaluation. All tuning and early stopping happen inside the training set.

## 2. CNN baseline: VGG-19

### Model

- **Backbone**: torchvision VGG-19 convolutional layers, ImageNet weights (`IMAGENET1K_V1`).
- **Head**: global average pooling → FC 4096 → ReLU → FC 2048 → ReLU → FC 1 → sigmoid. The output is the predicted defect probability.
- **Input**: native 300×300 cells, no resizing (global average pooling handles the size). The grayscale channel is copied to 3 channels and normalized with ImageNet mean and std.

### Training

- **Target**: regression on the defect probability p.
- **Loss**: class-weighted MSE. Weights follow the paper's inverse-proportion rule c_j = S / (2 n_j), computed over two groups: functional (p = 0) and defective (p > 0). All three defective levels share the defective weight.
- **Augmentation** (training only): random horizontal and vertical flips, rotation by exactly 90° (p = 0.5), plus a small random affine: rotation ≤ ±3°, translation ≤ 2%, scaling ≤ 2%.
- **Stage 1 (head only)**: backbone frozen; Adam, lr 1e-3, β = (0.9, 0.999), ε = 1e-8.
- **Stage 2 (full fine-tune)**: all layers trainable; SGD, lr 5e-4, momentum 0.9.
- **Schedule**: batch size 16, at most 100 epochs per stage.
- **Early stopping**: 15% of the training cells (stratified) are held out as a validation set. A stage stops after 10 epochs without a drop of at least 1e-4 in validation loss (class-weighted MSE), and the best weights are restored before the next stage and before testing. Setting `val_frac = 0` trains on all 1,968 cells for the full 100 + 100 epochs instead.
- **Precision**: fp32. Mixed precision is off by default because it is about 7× slower on GTX 16xx GPUs.

### Prediction

- **4-class**: the predicted probability is snapped to the nearest of {0, 0.33, 0.67, 1}.
- **Binary**: predicted probability ≥ 0.5 means defective (the paper's 50% threshold).

### Choices not specified in the paper

ReLU in the head and a sigmoid output; no dropout, weight decay or learning-rate schedule; ImageNet normalization; the early-stopping rule and validation hold-out described above.

## 3. Hand-crafted baseline: KAZE/VGG + VLAD + linear SVM

This follows the best-performing configuration in the paper (Sec. 3.1 and 4.3). Feature code is in [svm_features.py](../notebooks/svm_features.py).

### Pipeline

1. **Preprocessing**: none. The paper's best configuration uses no masking of busbars or cell borders.
2. **Keypoints**: KAZE detector, OpenCV defaults except the detection threshold, which is searched (see *Setup search*).
3. **Descriptors**: OpenCV VGG descriptor, 120-d variant (`VGG_120`), with the default scale factor 6.25 recommended for KAZE keypoints. Descriptors are cached per threshold in `outputs/baseline_svm/`.
4. **Codebook**: mini-batch k-means with K clusters (K searched), fitted on up to 100,000 descriptors sampled from training images only.
5. **VLAD encoding**: for each cluster, sum the residuals of the assigned descriptors to the cluster center; then power normalization (ρ = 0.5) and L2 normalization. A cell with no keypoints gets an all-zero vector.
6. **Robustness**: 5 codebooks, each fitted on a different random 80% of the training images with a different seed. The 5 VLAD vectors are concatenated (5 × K × 120 dims, e.g. 38,400 for K = 64).
7. **PCA**: fitted on the training set, then L2 normalization. Whether to whiten, and how many components to keep, is searched.
8. **Classifier**: linear SVM (`LinearSVC`, Liblinear), L2 penalty, squared hinge loss.

### Setup search

With the defaults (threshold 0.001, K = 64, whitened PCA at 99% variance) a first run reached only 68.4% accuracy, far below the paper's 82.4%. Two causes showed up:

- **Whitening 1,656 components fitted on 1,968 cells** scales near-noise components up to the size of useful ones. The SVM then overfits (98% train accuracy, large C).
- **Too few keypoints** at the default threshold: about 50 per mono cell, and 113 cells with none.

The notebook therefore tries every combination of:

| Setting | Values |
|---|---|
| KAZE threshold | 0.001 (default), 0.0003, 0.0001 |
| K | 32, 64, 128 |
| PCA | `whiten99` (whitened, 99% variance), `pca99` (not whitened, 99% variance), `whiten512` (whitened, top 512 components) |

Each of the 27 setups gets its own C search. The setup with the best inner 5-fold CV macro-F1 on the training set is used for the test evaluation. The test set plays no part in choosing it. All results are saved to `outputs/baseline_svm/setup_search.csv`, and the winner to `chosen_setup.csv`.

### Training

- **Labels**: binary, functional (p = 0) vs. defective (p > 0).
- **Sample weights**: confidence weight × inverse-class weight c_j = S / (2 n_j).
- **Tuning**: C ∈ {10⁻³, 10⁻², …, 10⁴}, chosen together with the setup by stratified 5-fold CV on the training set, scored by macro-F1 (the paper's "average F1"). The paper's grid goes up to 10⁶, but Liblinear barely converges at such large C, and those values only win in the overfitting whitened setups.

### Choices not specified in the paper

The KAZE threshold, VLAD codebook size and PCA setting (all searched, see above), the size of each codebook's training subset (80%), and the number of descriptors sampled for k-means (100,000).

Codebooks and PCA are fitted once on the full training set, before the CV split. They are unsupervised, so this leaks no labels, but it makes the CV scores slightly optimistic.

## 4. Evaluation

Both baselines are evaluated once on the 656 held-out test cells and report results for **all cells**, **mono only** and **poly only** (the paper found poly cells harder).

| Metric | VGG-19 | SVM |
|---|---|---|
| 4-class accuracy and macro-F1 | yes | — (binary model) |
| Per-class F1 / recall by true level p | yes | yes (% predicted defective per p) |
| Binary accuracy | yes, at 0.5 | yes |
| Binary F1 | yes | macro-F1 (paper's "average F1") |
| ROC AUC | yes | yes |
| MAE on probability | yes | — |
| Confidence-weighted metrics | — | yes, alongside unweighted |
| Confusion matrix | 4-class, row-normalized | binary, row-normalized + ROC curve |

The SVM metrics are reported both unweighted and weighted by the confidence weights, since the paper down-weights uncertain labels "for the evaluation of the classifier performance".

Each notebook writes `test_predictions.csv` and `test_metrics.csv` to `outputs/baseline_vgg19/` or `outputs/baseline_svm/`.

## 5. Results

All results are on the same 656 test cells.

| Method | Subset | Accuracy | Macro-F1 | ROC AUC | Paper |
|---|---|---|---|---|---|
| VGG-19 (binary @0.5) | all | 88.57% | 81.78% | 92.33% | 88.42% accuracy |
| VGG-19 (binary @0.5) | mono | 86.19% | 81.93% | 92.63% | |
| VGG-19 (binary @0.5) | poly | 90.21% | 81.63% | 92.84% | |
| VGG-19 (4-class) | all | 66.92% | 50.59% | — | |
| VGG-19 (4-class) | mono | 56.34% | 48.04% | — | |
| VGG-19 (4-class) | poly | 74.23% | 51.41% | — | |
| SVM (binary) | all | 78.81% (w: 81.83%) | 77.78% (w: 80.26%) | 85.06% (w: 87.90%) | 82.44% (F1 82.52%, AUC 88.51%) |
| SVM (binary) | mono | 79.85% (w: 84.56%) | 78.93% (w: 83.44%) | 85.20% (w: 88.95%) | ROC AUC 93.96% |
| SVM (binary) | poly | 78.09% (w: 79.94%) | 76.99% (w: 78.01%) | 84.88% (w: 86.96%) | ROC AUC 83.24% |

**VGG-19.** The binary accuracy (88.57%) matches the paper's 88.42%, so the paper's figure is most likely binary accuracy, not 4-class. Binary macro-F1 is computed from `test_predictions.csv` to match the SVM's metric; the notebook's `f1_binary@0.5` (81.57% for all cells) is the F1 of the defective class only. Other results:

- **Binary recall**: functional 95.5%, defective 66.3% (all); mono 95.9 / 66.9%; poly 95.2 / 65.8%. At the 0.5 threshold the model leans towards "functional".
- **Share predicted defective, by true p** (all): 4.5% (p = 0), 25.7% (p = 0.33), 46.2% (p = 0.67), 86.0% (p = 1). Most missed defects are the uncertain p = 0.33 and 0.67 cells.
- **4-class F1 per level** (all): 0.785 (p = 0), 0.225 (p = 0.33), 0.200 (p = 0.67), 0.813 (p = 1). The two uncertain levels are the weak spot.
- **MAE on probability**: 0.164 (all), 0.190 (mono), 0.147 (poly).
- **Training**: stage 1 stopped after 17 epochs (best at epoch 7, val loss 0.100); stage 2 stopped after 50 epochs (best at its 40th epoch, val loss 0.054). Roughly 1 min per fine-tune epoch on an RTX 5050 Laptop GPU.
- Unlike the paper and the SVM, poly cells come out easier than mono here on accuracy, while ROC AUC is about the same for both.

**SVM.** Setup chosen by the search: KAZE threshold 0.0001, K = 128, PCA at 99% variance without whitening (1,801 dims), C = 1; CV macro-F1 0.799. "w" = weighted by the confidence weights. The default setup (threshold 0.001, K = 64, whitened) scored 68.4% accuracy on the same test set.

Paper reference for the SVM confusion matrices (Fig. 9, KAZE/VGG): functional / defective recall of 83.8 / 87.3% (mono), 72.8 / 72.8% (poly) and 77.5 / 78.8% (all).

## 6. Expected differences from the paper

- **Different split and seeds.** The paper's exact train/test cells are not published, so a gap of a few points is expected.
- **Unstated details.** The choices listed under each method above may shift results slightly.
- **Accuracy definition.** The paper does not say outright whether its 88.42% is 4-class or binary accuracy. Our VGG-19 binary accuracy (88.57%) matches it closely while 4-class accuracy (66.92%) is far off, so binary is the likely reading. Both are still reported.
- **Accuracy hides minority classes.** The p = 0 and p = 1 classes dominate, so macro-F1 and per-class scores for p = 0.33 and 0.67 should always be read alongside accuracy.

## 7. Reproducing

```bash
uv sync
git clone --depth 1 https://github.com/zae-bayern/elpv-dataset data/elpv-dataset
uv run jupyter lab   # run 01_eda, then 02_baseline_vgg19 and 03_baseline_svm
```

Set `SMOKE_TEST=1` to run the VGG-19 notebook for one epoch per stage as a quick pipeline check.
