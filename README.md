# Efficient, Validation-Free Intrinsic Quality Estimation for Large-Scale Face Recognition Datasets

[![arXiv](https://img.shields.io/badge/arXiv-2605.29720-b31b1b.svg)](https://arxiv.org/abs/2605.29720)
[![Conference](https://img.shields.io/badge/ICML-2026-blue.svg)](https://arxiv.org/abs/2605.29720)

Official implementation of the core dataset sampling, controlled noise injection, subset construction, and **Intrinsic Quality (IQ)** evaluation scripts for the ICML 2026 paper:

> **Efficient, Validation-Free Intrinsic Quality Estimation for Large-Scale Face Recognition Datasets**  
> Zhichao Chen, Yongle Zhao, Kaicheng Yang, Meng Yang, Yin Xie, Ziyong Feng

---

## Overview

Evaluating large-scale face recognition (FR) datasets typically requires costly full-scale model training followed by benchmark validation. **Intrinsic Quality (IQ)** provides a lightweight, validation-free estimator of a dataset's downstream trainability directly from embeddings extracted by a pretrained proxy model on a small identity-stratified subset $\tilde{\mathcal{D}}$.

IQ combines two complementary geometric signals:

1. **Neighbor-Consistency ($\bar{c}$)** — Quantifies local identity label agreement via cosine $k$-NN retrieval (excluding self-matches), penalizing label corruption and identity fragmentation.
2. **Normalized Effective Rank ($\tilde{r}_{\text{ent}}$)** — Captures global representation subspace complexity and diversity via the log-normalized entropy effective rank $\tilde{r}_{\text{ent}} = \frac{\log r_{\text{ent}}}{\log Q}$, where $Q = \min(n, d)$.

The two signals are fused via a fixed convex combination:

$$\text{IQ} = \alpha \cdot \bar{c} + \beta \cdot \tilde{r}_{\text{ent}}, \quad \alpha + \beta = 1$$

with recommended default weights **$\alpha = 0.2, \beta = 0.8$** across datasets, noise regimes, and proxy backbones.

---

## Repository Structure

```text
.
├── backbones/                   # Proxy FR backbone definitions (adapted from InsightFace arcface_torch)
│   ├── __init__.py              # Model factory: get_model()
│   ├── iresnet.py               # IResNet-18/34/50/100/200
│   ├── iresnet2060.py           # IResNet-2060
│   ├── mobilefacenet.py         # MobileFaceNet / MobileFaceNet-Large
│   └── vit.py                   # Vision Transformer variants
├── sample_proxy_subset.py       # Identity-stratified proxy subset sampling (Sec. 3.2 & 4.3)
├── eval_intrinsic_quality.py    # Proxy embedding extraction & IQ / RankMe evaluation (Sec. 3 & 4.4)
├── inject_label_noise.py        # Controlled closed-set uniform label-flipping noise (Sec. 4.1 & 5.2)
├── sample_variance_subset.py    # WebFace12M-LowVar / HighVar subset construction (Sec. 5.4)
└── README.md
```

---

## Requirements

- Python >= 3.8
- PyTorch >= 1.8.1
- MXNet (e.g., `mxnet==1.9.1`) with **`numpy<2.0`** *(MXNet 1.9.x is incompatible with NumPy 2.0)*
- `scikit-learn`
- `tqdm`
- `timm` *(optional, required only when using `vit_*` backbones)*

Example installation:

```bash
pip install torch "numpy<2" mxnet scikit-learn tqdm timm
```

Datasets are expected in **MXNet IndexedRecordIO** format (`*.rec` + `*.idx`), as used by InsightFace / WebFace4M / WebFace12M / WebFace42M.

---

## Usage

### 1. Sample a Lightweight Proxy Subset (`sample_proxy_subset.py`)

For million-scale datasets, first sample a compact identity-stratified proxy subset $\tilde{\mathcal{D}}$ in a single pass over the source RecordIO (e.g., 1,000 identities capped at 10,000 images via reservoir sampling):

```bash
python sample_proxy_subset.py \
  --input_prefix /path/to/WebFace12M/train \
  --output_prefix /path/to/proxy_subsets/wf12m_1k \
  --total_ids 617970 \
  --sample_ids 1000 \
  --max_samples 10000 \
  --seed 42
```

- `--total_ids`: Total number of identities (`0..total_ids-1`) in the source dataset (required for single-pass sampling; e.g., `617970` for WebFace12M).
- `--sample_ids`: Number of identities to sample (default: `1000`).
- `--max_samples`: Maximum number of images to save across the sampled identities (default: `10000`). If fewer than `--max_samples` images match, all matched images are kept with a warning.
- Also writes `<output_prefix>_freq.txt` recording per-identity sample counts in the sampled subset.

---

### 2. Evaluate Intrinsic Quality (`eval_intrinsic_quality.py`)

Run a pretrained proxy model on the sampled subset to compute Neighbor-Consistency ($\bar{c}$), Effective Rank ($r_{\text{ent}}$, $\tilde{r}_{\text{ent}}$), RankMe baseline, and the final **IQ** score:

```bash
python eval_intrinsic_quality.py \
  --rec /path/to/proxy_subsets/wf12m_1k.rec \
  --model_path /path/to/weights/r100.pth \
  --model_name r100 \
  --num_features 1024 \
  --batch_size 256 \
  --k 10 \
  --beta 0.8
```

Key arguments:
- `--idx`: Optional path to `.idx` file (automatically inferred as `<rec_stem>.idx` if omitted).
- `--model_name`: Proxy backbone name (`r18`, `r34`, `r50`, `r100`, `r200`, `r2060`, `mbf`, `mbf_large`, `vit_t`, `vit_s`, `vit_b`, `vit_h`, etc. — see `backbones/__init__.py`).
- `--num_features`: Output embedding dimension of the proxy weights (default: `1024`; set to `512` for 512-d checkpoints).
- `--k`: Neighborhood size for cosine $k$-NN consistency (default: `10`, excluding self-matches and singleton classes).
- `--alpha`, `--beta`: Convex combination weights satisfying $\alpha + \beta = 1$ (default: `--beta 0.8`, `--alpha` auto-set to `1 - beta = 0.2`).
- `--save_eigen_values`: Optionally save extracted normalized features (`*_features.npy`) and covariance eigenvalues (`*_eigvals.npy`) for spectral diagnostics (Sec. 5.3).

---

### 3. Controlled Closed-Set Label Noise Injection (`inject_label_noise.py`)

Inject synthetic closed-set uniform label-flipping noise at noise ratios such as `{0.02, 0.05, 0.10, 0.20, 0.40}` (Sec. 4.1 & 5.2):

```bash
python inject_label_noise.py \
  --input_prefix /path/to/WebFace12M/train \
  --output_prefix /path/to/WebFace12M_noise10/train \
  --total_ids 617970 \
  --noise_rate 0.10 \
  --seed 42
```

- Preserves the exact image payloads and closed-set identity space `[0, total_ids - 1]`.
- Flipped labels are sampled uniformly from all identities other than the sample's original identity.

---

### 4. Variance-Based Candidate Subset Construction (`sample_variance_subset.py`)

Construct fixed-budget 12M-scale candidate subsets from WebFace42M ranked by identity-level intra-class feature variance (Sec. 5.4: `WebFace12M-LowVar` and `WebFace12M-HighVar`):

```bash
# Construct WebFace12M-LowVar (computes & caches intra_var.txt on first run)
python sample_variance_subset.py \
  --input_prefix /path/to/WebFace42M/train \
  --output_prefix /path/to/WebFace12M-LowVar/train \
  --strategy low_var \
  --intra_var_file /path/to/WebFace42M/intra_var.txt \
  --feature_file /path/to/WebFace42M/arcface-r100-glint360k-feat.npy \
  --label_file /path/to/WebFace42M/train_labels.txt \
  --target_samples 12720066

# Construct WebFace12M-HighVar (directly reuses cached intra_var.txt)
python sample_variance_subset.py \
  --input_prefix /path/to/WebFace42M/train \
  --output_prefix /path/to/WebFace12M-HighVar/train \
  --strategy high_var \
  --intra_var_file /path/to/WebFace42M/intra_var.txt \
  --target_samples 12720066
```

Notes on intermediate files:
- `train_labels.txt` (`--label_file`): Tab-separated `<key>\t<label>` aligned with `record.keys` and `--feature_file`. If omitted or missing, the script scans labels directly from `--input_prefix` (and saves them if `--label_file` is specified).
- `intra_var.txt` (`--intra_var_file`): Tab-separated `<label>\t<count>\t<intra_var>` storing per-identity mean intra-class feature variance; computed once from `--feature_file` + labels and shared across `low_var` and `high_var` runs.

---

## Citation

If you find this code or paper useful for your research, please consider citing:

```bibtex
@inproceedings{chen2026intrinsic,
  title     = {Efficient, Validation-Free Intrinsic Quality Estimation for Large-Scale Face Recognition Datasets},
  author    = {Chen, Zhichao and Zhao, Yongle and Yang, Kaicheng and Yang, Meng and Xie, Yin and Feng, Ziyong},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2605.29720},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

---

## Acknowledgements

The backbone implementations in `backbones/` and RecordIO data conventions are adapted from [InsightFace (`arcface_torch`)](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch).
