# digital-image-proc-elpv

Defect classification of solar-cell electroluminescence images
([ELPV dataset](https://github.com/zae-bayern/elpv-dataset)). See [docs/approch.md](docs/approch.md) for the plan.

## Setup (uv)

```bash
uv sync                                  # creates .venv (Python 3.12, PyTorch 2.7.1 + CUDA 11.8)
git clone --depth 1 https://github.com/zae-bayern/elpv-dataset data/elpv-dataset
```

In VS Code, pick the `.venv` interpreter as the notebook kernel. Or run Jupyter with `uv run jupyter lab`.

PyTorch comes from the CUDA 11.8 wheel index (configured in `pyproject.toml`), which works with older NVIDIA drivers (≥ 452).

## Notebooks

| Notebook | What it does |
|---|---|
| [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) | Data checks, label/type distributions, sample cells, intensity stats. Creates the fixed 75/25 stratified split in `data/split.csv`. |
| [notebooks/02_baseline_vgg19.ipynb](notebooks/02_baseline_vgg19.ipynb) | Reproduces the paper's VGG-19 baseline (ImageNet-pretrained, regression on defect probability). Writes to `outputs/baseline_vgg19/`. |
| [notebooks/04_clip_linear_probe.ipynb](notebooks/04_clip_linear_probe.ipynb) | Frozen CLIP ViT-B/32 and B/16 embeddings + linear probes (logistic regression, linear SVM), 4-class and binary, plus a zero-shot side result. Writes to `outputs/clip_probe/`. |

Shared loading and split code: [notebooks/elpv_common.py](notebooks/elpv_common.py).

Run `01_eda` first. If it hasn't been run, `02` creates the same split anyway.
Set `SMOKE_TEST=1` to run `02` for a single epoch as a pipeline check.

Note: on GTX 16xx GPUs, mixed precision (AMP) is about 7× slower than fp32, so it is off by default.
