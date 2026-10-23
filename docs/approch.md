# Project Approch

Goal: compare a **traditional image-processing pipeline** (clean the image, extract hand-crafted features, classify with an SVM) against **deep-learning approaches** (a CNN trained from scratch, a fine-tuned ResNet-18, and CLIP) on the same data, split and metrics.

## Dataset

A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery
https://github.com/zae-bayern/elpv-dataset

- 2,624 cells, 300×300 grayscale, from 44 modules.
- Each cell has a defect probability label ∈ {0, 0.33, 0.67, 1.0} and a module type (mono or poly).
- The split is about 75/25 train/test (1,968 / 656), stratified by label and module type.
- imbalanced, ordinal labels

## Step 1: Reproduce the paper's baselines

Do this first, so later results can be checked against known numbers (Deitsch et al. 2019). Full details: [baseline_methodology.md](baseline_methodology.md).

| Notebook | Method | Paper result |
|---|---|---|
| [02_baseline_vgg19](../notebooks/02_baseline_vgg19.ipynb) | VGG-19, ImageNet-pretrained, regression on defect probability | 88.42% |
| [03_baseline_svm](../notebooks/03_baseline_svm.ipynb) | KAZE keypoints + VGG descriptors, VLAD encoding, linear SVM | 82.44% |

## Step 2: Traditional approach (clean → features → SVM)

**Image cleaning.** Define each step explicitly so it can be switched on and off:

- Contrast normalization (e.g. CLAHE).
- Denoising (e.g. median or bilateral filter).
- Masking busbars and cell borders, which show up as strong lines but are not defects.

**Feature extraction.** Start from the KAZE/VGG + VLAD baseline, then try simpler texture features:

- HOG (edges and crack directions).
- LBP / GLCM (texture of dark regions and inactive areas).
- Intensity statistics (mean, variance, dark-area fraction).

**Classifier.** SVM (linear and RBF) with class weights. Tune `C` and `gamma` with CV on the training set only.

**Ablation.** Report results with and without each cleaning step to show which steps help.

## Step 3: Deep-learning approach

| Model | Setup | What it shows |
|---|---|---|
| **Custom CNN** | Small CNN (a few conv blocks) trained from scratch | How far you get with no pretraining on ~2,000 images |
| **ResNet-18** | ImageNet-pretrained, fully fine-tuned | Value of transfer learning. Small enough for a GTX 16xx GPU |
| **CLIP** (ViT-B/32 or B/16) | Frozen image encoder + linear head or SVM | Whether a general foundation model transfers to EL images |

Notes:

- **CLIP zero-shot** (text prompts like "a cracked solar cell") is worth one run as a side result, but expect it to be weak. EL images are far from CLIP's training data. The main CLIP result should be the linear probe.
- The custom CNN will likely score lowest. That is an expected and useful result, as long as it gets the same augmentation as ResNet-18.

## Step 4: Separate features from classifier

To tell whether gains come from better features or from end-to-end training, also run an SVM on frozen deep features:

| Features | Classifier |
|---|---|
| Hand-crafted (KAZE/VGG+VLAD, HOG, LBP) | SVM |
| ResNet-18, ImageNet, frozen | SVM |
| CLIP, frozen | SVM / linear |
| ResNet-18, fine-tuned | end-to-end |
| Custom CNN | end-to-end |

Optional: feed the cleaned images (Step 2) into ResNet-18 to see whether cleaning helps deep models too, or only hand-crafted features.

## Fair-comparison rules

These apply to every method:

- **Same split**: [outputs/split.csv](../outputs/split.csv) from `01_eda`. If time allows, use 5-fold stratified CV with the same folds for all methods.
- **Same label setup**: pick one main formulation (4-class, or binary functional vs. defective) for the headline table. Regression on the defect probability (as the paper did) can be a secondary result.
- **Imbalance**: class-weighted loss (DL) or class weights (SVM).
- **Augmentation (DL)**: flips and 90° rotations (cells are symmetric), mild brightness/contrast changes, small shifts. No color jitter, since images are grayscale.
- **Input (pretrained models)**: replicate grayscale to 3 channels and use the model's own normalization.

## What to report

- **Accuracy** and **macro-F1** (main metrics).
- Per-class recall and a confusion matrix, especially for the 0.33 and 0.67 classes.
- Results split by **mono vs. poly** (the paper found poly harder).
- **Cost**: training time, inference time per image, model size / number of parameters. This is where the SVM is likely to win.
- Example errors per method (which cells each one gets wrong).

## Possible extensions (if time allows)

- Stronger backbones: ResNet-50, ConvNeXt-Tiny, DINOv2 (frozen + linear head).
- Ordinal losses (CORAL / CORN) for the ordered labels.
- Anomaly detection (PatchCore / PaDiM) trained on functional cells only, for heatmaps.
