# CLIP Linear-Probe Methodology

This document describes the CLIP experiment from Step 3 of [approch.md](approch.md): a frozen CLIP image encoder with a linear classifier trained on its embeddings. It tests whether a general foundation model transfers to electroluminescence (EL) images without any fine-tuning. Results are compared with the two baselines in [baseline_methodology.md](baseline_methodology.md).

> Radford, A., Kim, J. W., Hallacy, C., et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021.

| Notebook | Method | Reference result |
|---|---|---|
| [04_clip_linear_probe](../notebooks/04_clip_linear_probe.ipynb) | CLIP ViT-B/32 and ViT-B/16 (OpenAI weights), frozen; logistic regression and linear SVM probes; zero-shot side result | No paper number. Compared with the baselines: SVM 82.44% binary accuracy (paper), VGG-19 88.42% (paper) |

## 1. Data and split

Same data loading, labels and split as the baselines ([elpv_common.py](../notebooks/elpv_common.py)):

- **Dataset**: ELPV, 2,624 grayscale cells of 300×300 px. Each cell has a module type (mono or poly) and a defect probability p ∈ {0, 0.33, 0.67, 1.0}, mapped to class 0–3.
- **Binary view**: defective if p > 0. The uncertain levels 0.33 and 0.67 get a **confidence weight** equal to p; confident labels get weight 1.
- **Split**: the fixed 75/25 split in `data/split.csv` (1,968 train / 656 test).
- The test set is used **only** for the final evaluation. `C` and the choice of probe are fixed by cross-validation on the training set.

## 2. Features: frozen CLIP image embeddings

- **Backbones**: `open_clip` ViT-B/32 and ViT-B/16 with the `openai` weights. Both give 512-d image embeddings. The image encoders have 87.9 M (B/32) and 86.2 M (B/16) parameters.
- **QuickGELU**: the OpenAI weights were trained with QuickGELU, but open_clip's base `ViT-B-*` configs use standard GELU. The model is created with `force_quick_gelu=True`; without it the weights load into the wrong activation and the features are slightly wrong.
- **Input**: the grayscale cell is converted to RGB (3 identical channels) and passed through CLIP's own preprocessing: bicubic resize of the shorter side to 224 px, center crop to 224×224, CLIP mean/std normalization. 300 → 224 px is a downsampling; fine cracks lose some detail.
- **Dihedral averaging** (`dihedral_tta=True`): the encoder sees all 8 flips/90° rotations of each cell. Each view's embedding is L2-normalized, then the 8 are averaged. This makes the features independent of cell orientation, playing the role of the flip/rotation augmentation used for the CNNs.
- **No training** of the encoder: the embeddings of all 2,624 cells are computed once and cached in `outputs/clip_probe/feats_<model>_openai_d8.npz`.

## 3. Linear probes

### Pipeline

L2 normalization → standardization (`StandardScaler`) → linear classifier. Both scalers sit inside the scikit-learn pipeline, so they are re-fitted on each CV fold.

| Probe | Settings |
|---|---|
| Logistic regression | `LogisticRegression` (lbfgs, multinomial for 4 classes), L2 penalty, `max_iter=5000` |
| Linear SVM | `LinearSVC` (Liblinear), L2 penalty, squared hinge, one-vs-rest for 4 classes |

### Tasks

| Task | Target | Weights |
|---|---|---|
| **4-class** | p ∈ {0, 0.33, 0.67, 1} | `class_weight="balanced"` |
| **binary** | functional (p = 0) vs. defective (p > 0) | confidence weight × inverse-class weight c_j = S / (2 n_j), the same as the SVM baseline |

### Tuning

- C ∈ {10⁻⁴, 10⁻³, …, 10²}, chosen by stratified 5-fold CV on the training set, scored by macro-F1.
- For each task, the **headline probe** is the backbone × probe with the best CV macro-F1. The test set plays no part in choosing it.
- Every combination (2 backbones × 2 tasks × 2 probes) is still evaluated on the test set and reported, for comparison.

### Continuous scores (for ROC AUC)

- Binary probes: the decision function.
- 4-class logistic regression: the expected defect probability, `predict_proba @ [0, 0.33, 0.67, 1]`.
- 4-class linear SVM: a softmax over the one-vs-rest margins, then the same expectation. This is only a rough proxy, since SVM margins are not calibrated probabilities.

## 4. Zero-shot (side result)

No training. Each class gets four text prompts (e.g. "an electroluminescence image of a defect-free solar cell" vs. "a cracked solar cell with dark regions"). The prompt embeddings are averaged per class (prompt ensembling). A cell's defect probability is the softmax over the two class similarities (logit scale 100), and it is called defective if that probability exceeds 0.5. Only the binary task is tested.

## 5. Evaluation

All probes are evaluated once on the 656 test cells, for **all cells**, **mono only** and **poly only**.

| Metric | 4-class probes | Binary probes | Zero-shot |
|---|---|---|---|
| 4-class accuracy and macro-F1 | yes | — | — |
| Binary accuracy, macro-F1 ("average F1"), ROC AUC | yes (predicted level > 0) | yes | yes |
| Confidence-weighted binary metrics | yes, alongside unweighted | yes, alongside unweighted | — |
| Per-class recall by true level p | yes | % predicted defective per p | — |
| Confusion matrix | 4-class, row-normalized | binary, row-normalized | — |
| Cost: encoder parameters, ms per image, probe search time | yes | yes | — |

Outputs in `outputs/clip_probe/`: `probe_search.csv` (CV results), `test_metrics.csv`, `test_predictions_<backbone>_<task>_<probe>.csv` and `zero_shot.csv`.

## 6. Results

### Headline probes (chosen by CV)

ViT-B/16 + linear SVM had the best CV macro-F1 for both tasks.

| Task | Probe | C | CV macro-F1 | Subset | Accuracy | Macro-F1 | ROC AUC |
|---|---|---|---|---|---|---|---|
| binary | B/16 linear SVM | 0.01 | 0.815 | all | **83.08%** (w: 87.07%) | **82.11%** (w: 85.82%) | **90.68%** (w: 92.63%) |
| binary | B/16 linear SVM | | | mono | 85.07% (w: 88.39%) | 84.58% (w: 87.63%) | 93.15% (w: 94.25%) |
| binary | B/16 linear SVM | | | poly | 81.70% (w: 86.16%) | 80.26% (w: 84.46%) | 88.89% (w: 91.45%) |
| 4-class | B/16 linear SVM | 0.001 | 0.583 | all | **75.00%** | **57.59%** | 89.81% (binary view) |
| 4-class | B/16 linear SVM | | | mono | 73.13% | 56.51% | 91.25% |
| 4-class | B/16 linear SVM | | | poly | 76.29% | 57.88% | 88.82% |

"w" = weighted by the confidence weights. The 4-class probe's binary view (predicted level > 0) scores 82.16% accuracy and 81.73% macro-F1.

### All probes (test set, all cells)

| Backbone | Task | Probe | C | CV macro-F1 | 4-class acc | 4-class macro-F1 | Binary acc | Binary macro-F1 | ROC AUC |
|---|---|---|---|---|---|---|---|---|---|
| B/32 | 4-class | logreg | 0.1 | 0.547 | 69.66% | 54.63% | 78.05% | 77.99% | 88.14% |
| B/32 | 4-class | linear SVM | 0.01 | 0.571 | 73.78% | 55.14% | 81.25% | 80.83% | 89.56% |
| B/32 | binary | logreg | 1 | 0.808 | — | — | 81.86% | 81.22% | 89.37% |
| B/32 | binary | linear SVM | 0.1 | 0.809 | — | — | 82.32% | 81.70% | 89.30% |
| B/16 | 4-class | logreg | 0.1 | 0.564 | 69.82% | 54.71% | 77.90% | 77.83% | 88.38% |
| B/16 | 4-class | linear SVM | 0.001 | 0.583 | 75.00% | 57.59% | 82.16% | 81.73% | 89.81% |
| B/16 | binary | logreg | 0.1 | 0.813 | — | — | 82.77% | 81.89% | 90.71% |
| B/16 | binary | linear SVM | 0.01 | 0.815 | — | — | 83.08% | 82.11% | 90.68% |

### Per-level behavior

Per-class recall of the 4-class headline probe:

| True p | all | mono | poly |
|---|---|---|---|
| 0.00 | 84.9% | 84.4% | 85.2% |
| 0.33 | 36.5% | 27.6% | 42.2% |
| 0.67 | 42.3% | 50.0% | 33.3% |
| 1.00 | 74.9% | 73.1% | 76.2% |

% of cells called defective by the binary headline probe, per true level:

| | p = 0 | p = 0.33 | p = 0.67 | p = 1.0 |
|---|---|---|---|---|
| mono | 6.1% | 41.4% | 92.9% | 83.3% |
| poly | 8.3% | 31.1% | 66.7% | 83.2% |

Functional / defective recall: 93.9 / 74.4% (mono), 91.7 / 67.1% (poly), 92.6 / 70.3% (all). For reference, the paper's KAZE/VGG SVM reaches 77.5 / 78.8% (all), so the CLIP probe is more conservative: fewer false alarms, more missed defects.

### Zero-shot

| Backbone | Subset | Accuracy | Macro-F1 | ROC AUC | % called defective |
|---|---|---|---|---|---|
| B/32 | all | 44.21% | 33.43% | 67.53% | 97.7% |
| B/16 | all | 47.26% | 38.79% | 73.22% | 94.7% |
| B/16 | mono | 56.34% | 51.20% | 84.01% | 87.3% |
| B/16 | poly | 40.98% | 29.42% | 73.60% | 99.7% |

### Cost (GTX 1650)

| Backbone | Encoder params | Embedding time per cell (8 views, incl. CPU preprocessing) | Probe search (CV over 7 values of C) |
|---|---|---|---|
| B/32 | 87.9 M | 173 ms | 3 s (binary logreg) – 309 s (4-class SVM) |
| B/16 | 86.2 M | 529 ms | 3 s (binary logreg) – 302 s (4-class SVM) |

Embeddings are computed once (about 8 min for B/32 and 23 min for B/16 over all 2,624 cells); after that, every probe trains on 512-d vectors on the CPU. No GPU training is needed. At test time, a single view instead of 8 would cut the encoder time about 8×.

## 7. Observations

- **The frozen probe beats the hand-crafted baseline.** On the binary task, B/16 + linear SVM reaches 83.08% accuracy, 82.11% macro-F1 and 90.68% ROC AUC, against 78.81% / 77.78% / 85.06% for our KAZE/VGG + VLAD SVM on the same split. It also matches the paper's SVM numbers (82.44% / 82.52% / 88.51%).
- **4-class accuracy is higher than our VGG-19 reproduction** (75.00% vs. 66.92%, macro-F1 57.59% vs. 50.59%), without any fine-tuning. VGG-19 is trained as a regressor and snapped to the nearest level, which hurts the middle classes; the CLIP probe is a direct 4-class classifier with balanced weights.
- **The middle levels stay hard.** Recall for p = 0.33 and 0.67 is only 36–42%. These are the labels the annotators themselves were unsure about.
- **About 17% of clearly defective cells (p = 1.0) are missed** by the binary probe. Downsampling to 224 px and a global embedding both work against small, local defects. Check these cells in the "worst errors" figure.
- **B/16 vs. B/32**: a small gain (+0.8 points binary accuracy, +1.2 points 4-class accuracy) for about 3× the encoder time. The finer patch grid helps a little with local defects.
- **Linear SVM vs. logistic regression**: similar on the binary task; the SVM is clearly better on 4-class (+4–5 points accuracy). Both prefer strong regularization (small C), as expected with 512 features and ~2,000 cells.
- **Zero-shot is not usable**: it calls almost every cell defective (accuracy 44–47%). The ROC AUC of 68–73% (84% on mono) shows the embedding space carries some signal along the "defective" text direction, but far less than a trained probe can find.
- **CV agrees with test.** The CV macro-F1 of the headline binary probe (0.815) is close to its test macro-F1 (0.821), so there is no sign of overfitting C to the training folds.

## 8. Caveats

- **Binary definitions differ between notebooks.** The SVM baseline and this notebook call a cell defective if p > 0. The VGG-19 notebook's "binary @0.5" thresholds the predicted probability at 0.5, i.e. it treats p = 0.33 as functional. Its 88.57% binary accuracy is therefore not directly comparable to the binary numbers here.
- **One split, one seed.** Differences of about one point between probes (e.g. B/16 vs. B/32 on the binary task) are within the noise of a 656-cell test set.
- **Rough 4-class ROC AUC for the SVM.** The softmax over one-vs-rest margins is not a calibrated probability, so the ROC AUC of the 4-class SVM probes is only indicative.
- **Prompt choice.** The zero-shot result depends on the wording of the prompts, which was not tuned (tuning it on the test set would not be fair).

## 9. Reproducing

```bash
uv sync                # includes open-clip-torch
git clone --depth 1 https://github.com/zae-bayern/elpv-dataset data/elpv-dataset
uv run jupyter lab     # run 01_eda, then 04_clip_linear_probe
```

The CLIP weights (about 600 MB per model) are downloaded from the Hugging Face Hub on first run. Set `SMOKE_TEST=1` to run only ViT-B/32 with two values of C as a quick pipeline check. Delete `outputs/clip_probe/feats_*.npz` to recompute the embeddings.
