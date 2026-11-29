# GoEmotions Multi-Label Emotion Classification

**University:** Ho Chi Minh City University of Technology (HCMUT) — VNU-HCM  
**Faculty:** Computer Science and Engineering  
**Course:** Machine Learning (`CO3117`) — Class `CC02` (Group `12`)  
**Semester:** Semester I — Academic Year 2026–2027  
**Instructor:** Trương Vĩnh Lân  

---

## Group Members & Contributions

| No. | Student ID | Full Name | Email | Role in the Assignment | Contribution |
| :---: | :---: | :--- | :--- | :--- | :---: |
| 1 | `2453194` | Nguyễn Hạo Thiên | `thien.nguyen1105@hcmut.edu.vn` | Traditional sparse feature extraction (BoW, TF–IDF) | 100% |
| 2 | `2452539` | Nguyễn Anh Khoa | `khoa.nguyentcl03@hcmut.edu.vn` | End-to-end Deep Learning pipeline, classification and evaluation | 100% |
| 3 | `2453246` | Phạm Minh Tiến | `tien.phampmt826@hcmut.edu.vn` | EDA and preprocessing | 100% |
| 4 | `2452241` | Hoàng Tiến Đạt | `dat.hoangtechnova@hcmut.edu.vn` | Modern dense embeddings feature extraction | 100% |

---

## Assignment Objectives & Project Overview

The objective of this assignment is to design, implement, evaluate, and compare complete, reproducible machine learning pipelines for **fine-grained multi-label emotion classification** on the **`google-research-datasets/go_emotions`** (`simplified`) dataset (54,263 English Reddit comments annotated across 28 labels: 27 emotions + `neutral`, split into `43,410` train / `5,426` validation / `5,427` test). Specifically, the project aims to:
- Audit split integrity and perform thorough Exploratory Data Analysis (EDA) on length distributions, severe class imbalance, label co-occurrence, and lexical cues.
- Build a configurable, leakage-free text preprocessing and dual-paradigm feature extraction framework comparing **traditional sparse features** (BoW, TF–IDF, character n-grams) with **modern dense embeddings** (Word2Vec, GloVe, frozen BERT/DistilBERT) serialized in `.npy`/`.h5` formats.
- Benchmark multi-label classifiers (Logistic Regression, Linear SVM, Multinomial Naive Bayes, Decision Tree, Random Forest, KNN, MLP) across native multi-output, One-vs-Rest (`ovr`), and Classifier Chain (`chain`) strategies with hyperparameter tuning.
- Implement and compare an **end-to-end Transformer fine-tuning pipeline** (`distilbert-base-uncased` under standard and class-weighted `BCEWithLogitsLoss`) alongside validation-only per-class threshold calibration to handle imbalanced multi-label predictions.

### Pipeline Tracks
1. **Configurable Preprocessing (`modules/preprocessing.py`, `modules/data_preparation.py`):**  
   Default `emotion_preserving` pipeline applies Unicode NFC normalization, HTML unescaping, `URLTOKEN` / `USERTOKEN` masking, and lowercasing while preserving punctuation, emojis, and negations (`no`, `not`, `never`, etc.). Supports ablation toggles for stopword removal, punctuation removal, stemming, and WordNet lemmatization.
2. **Track A — Traditional Sparse Features (`modules/traditional_pipeline.py`):**  
   Bag-of-Words (`(1, 1)`, max `8,000`), TF–IDF (`(1, 1)` and `(1, 2)`, max `10,000`), and word-boundary character n-grams (`char_wb` `(3, 5)`, max `10,000`), fitted strictly on the training split to prevent data leakage.
3. **Track B — Modern Dense Embeddings (`modules/modern_features.py`):**  
   In-domain Word2Vec, pretrained `glove-wiki-gigaword-100` (100-d), and frozen `distilbert-base-uncased` / `bert-base-uncased` (`[CLS]` and attention-masked mean pooling, 768-d), standardized and saved in `.npy` / `.h5` formats via `modules/feature_io.py`.
4. **Shared Multi-Label Classifiers (`modules/classifier.py`):**  
   Unified benchmark over 7 estimators (Logistic Regression, Linear SVM, Multinomial Naive Bayes, Decision Tree, Random Forest, KNN, MLP) comparing native multi-output, One-vs-Rest (`ovr`), and Classifier Chains (`chain`), plus 3-fold `GridSearchCV` hyperparameter tuning.
5. **Track C — End-to-End Deep Learning (`modules/dl_pipeline.py`):**  
   Fine-tuning pretrained Transformers (`distilbert-base-uncased` for 10 epochs, `max_length=128`, `batch_size=16`, `AdamW` with `lr=3e-5`) comparing standard `BCEWithLogitsLoss` against class-weighted BCE (`bce_weighted`).
6. **Validation-Only Threshold Calibration (`modules/evaluation.py`):**  
   Per-class threshold optimization over 17 candidate values $\tau_c \in [0.10, 0.90]$ on the validation split to counter severe class imbalance (`neutral`: 14,219 vs. `grief`: 77 in train) without leaking held-out test data.

---

## Key Results Summary

All models were selected and threshold-calibrated on the validation split (`5,426` comments) and evaluated once on the official held-out test split (`5,427` comments) on Google Colab (NVIDIA T4 16 GB GPU).

### Validation & Held-Out Test Comparison

| Pipeline | Split | Micro-F1 | Macro-F1 | Weighted-F1 | Subset Acc. | Hamming Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Best Modern Feature (`bert_cls` + Logistic Regression) | Validation | 0.4512 | 0.2612 | — | — | — |
| Champion Traditional (`char_wb_35` + Logistic Regression) | Validation | 0.5501 | 0.4553 | 0.5513 | 0.3397 | 0.0432 |
| **Champion Traditional (`char_wb_35` + Logistic Regression)** | **Test** | **0.5329** | **0.4221** | **0.5350** | **0.3221** | **0.0449** |
| Champion End-to-End DL (`distilbert-base-uncased`, Standard BCE) | Validation | 0.5735 | 0.5051 | 0.5709 | 0.4062 | 0.0382 |
| **Champion End-to-End DL (`distilbert-base-uncased`, Standard BCE)** | **Test** | **0.5646** | **0.4815** | **0.5644** | **0.3997** | **0.0390** |

### Main Takeaways
- **Preprocessing:** Preserving punctuation and negation (`emotion_preserving`) outperformed aggressive cleaning (`cleaned_lemmatized`) across Logistic Regression, Linear SVM, and Multinomial Naive Bayes.
- **Sparse vs. Dense Features:** Character n-grams (`char_wb_35` + Logistic Regression) beat static Word2Vec (`0.3577`), GloVe-100d (`0.3980`), and frozen DistilBERT `[CLS]` (`0.4512`) on validation Micro-F1 while fitting in ~10.5s.
- **Multi-Label Strategies:** Before threshold tuning, Classifier Chains outperformed One-vs-Rest on `tfidf_word_12` + Logistic Regression (`0.4660` vs. `0.4114` Micro-F1; `0.4309` vs. `0.2831` Subset Accuracy) by leveraging emotion co-occurrence.
- **Threshold Calibration:** Per-class threshold tuning substantially boosted Macro-F1 across all families (e.g., `+0.1686` on `char_wb_35` + Logistic Regression, up to `+0.3270` on `bow_unigram` + Random Forest, and `+0.0260` / `+0.0547` on DistilBERT).
- **Loss Functions (Track C):** Standard BCE outperformed class-weighted BCE on calibrated validation scores (`0.5735` vs. `0.5563` Micro-F1; `0.5051` vs. `0.4965` Macro-F1).

---

## Project Structure

```text
goemotions-ml-assignment/
├── data/
│   ├── raw/                        # Hugging Face dataset cache & manifest.json
│   └── processed/                  # Row-aligned train/validation/test .jsonl splits
├── features/                       # Extracted .npy feature matrices, label arrays & metadata
├── modules/                        # Installable Python package
│   ├── config.py                   # Label constants & dataclass configs
│   ├── data_loader.py              # Pinned GoEmotions download & schema validation
│   ├── eda.py                      # Split audits, length/imbalance/lexical analysis
│   ├── preprocessing.py            # Configurable text cleaning pipeline
│   ├── data_preparation.py         # Split export & preprocessing profile comparison
│   ├── feature_io.py               # Shared .npy / .h5 / .npz save & load utilities
│   ├── traditional_pipeline.py     # BoW, TF-IDF, and char_wb n-gram extractors
│   ├── modern_features.py          # Word2Vec, GloVe, and frozen BERT/DistilBERT extractors
│   ├── classifier.py               # 7 estimators, OvR/Chain/Native, GridSearchCV, calibration
│   ├── dl_pipeline.py              # End-to-end Transformer fine-tuning (BCE / weighted BCE)
│   └── evaluation.py               # Multi-label metrics, threshold search & plotting
├── notebooks/
│   ├── eda_preprocessing.ipynb             # Standalone EDA & preprocessing comparison
│   ├── traditional_modern_pipeline.ipynb   # Tracks A & B benchmark notebook
│   ├── transformer_pipeline.ipynb          # Track C end-to-end Transformer notebook
│   └── main_pipeline.ipynb                 # Unified end-to-end demo notebook
├── scripts/
│   └── generate_features.py        # CLI to generate .npy feature & label matrices
├── examples/
│   └── demo_level1_extraction.py   # Minimal extraction & serialization demo
├── tests/                          # Unit tests (classifier, evaluation, modern features)
├── reports/
│   ├── Group_12_Report.pdf         # Final assignment report
│   ├── figures/ & tables/          # Generated EDA figures & CSV tables
│   ├── eda_statistics.json         # Summary EDA metrics
│   └── content_summary.json        # Vocabulary & drift summary
└── report_images/                  # Benchmark plots included in the final report
```

---

## Notebook Execution Guidelines (How to Run)

### Library Requirements
Requires **Python >= 3.8**. All core dependencies are declared in [`pyproject.toml`](pyproject.toml) and installed automatically via `pip install -e .`:
- **Data & NLP:** `datasets`, `transformers`, `torch`, `gensim`, `nltk`
- **Classical ML & Numerics:** `scikit-learn`, `numpy`, `pandas`, `scipy`, `h5py`
- **Visualization & Utilities:** `matplotlib`, `seaborn`, `tqdm`

### Data Downloading Instructions
No manual download or Google Drive mount is required. Executing `load_goemotions_data()` (called automatically inside every notebook and in `scripts/generate_features.py`) downloads the public **`google-research-datasets/go_emotions`** (`simplified` config) directly from Hugging Face at pinned revision `add492243ff905527e67aeb8b80c082af02207c3`, verifies split sizes (`43,410` / `5,426` / `5,427`) and label ordering, caches the files under `data/raw/`, and exports row-aligned preprocessed `.jsonl` splits to `data/processed/`.

### Option 1: Google Colab (Recommended)

The benchmark notebooks are self-contained: when executed in Google Colab, they automatically clone this repository, install it with `pip install -e .`, and download the GoEmotions dataset directly from Hugging Face (no Google Drive mounting required).

1. Open either Colab notebook link from the [Links](#links) section below (or upload the desired notebook from `notebooks/`).
2. Select a GPU runtime: **`Runtime -> Change runtime type -> T4 GPU`** (required for frozen DistilBERT extraction and Track C fine-tuning).
3. Run **`Runtime -> Run all`** (or run cells sequentially):
   - **`notebooks/traditional_modern_pipeline.ipynb`**: Runs EDA, preprocessing comparison, Tracks A & B feature extraction, the multi-model benchmark, multi-label strategy & `GridSearchCV` comparison, threshold calibration, and held-out test evaluation.
   - **`notebooks/transformer_pipeline.ipynb`**: Runs EDA with subword token-length analysis, end-to-end Transformer fine-tuning (Standard BCE vs. Class-Weighted BCE), threshold calibration, and held-out test evaluation.
   - **`notebooks/eda_preprocessing.ipynb`**: Runs only the EDA and preprocessing audits/exports.

> **Runtime Note:** On an NVIDIA T4 GPU, the full Track A & B benchmark takes ~35 minutes (dominated by dense tree ensembles), while a 10-epoch DistilBERT fine-tuning run takes ~85 minutes (~5,090s).

### Option 2: Local Execution

#### 1. Setup Environment
Requires **Python >= 3.8**.

```bash
git clone https://github.com/TCL03-HCMUT/ML-Assignment.git
cd ML-Assignment

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -e .
```

#### 2. Generate Preprocessed Splits & Feature Matrices (`.npy`)
Run the feature generation script (see [Generating `.npy` Feature Matrices](#generating-npy-feature-matrices) below for full options, outputs, and disk requirements):
```bash
python scripts/generate_features.py
```

#### 3. Run Unit Tests
```bash
pytest tests/
```

#### 4. Run Notebooks Locally
Launch Jupyter Lab / Notebook from the repository root and execute any notebook in `notebooks/`:
```bash
jupyter notebook notebooks/
```

---

## Generating `.npy` Feature Matrices

Use [`scripts/generate_features.py`](scripts/generate_features.py) to generate all preprocessed splits, multi-hot label arrays, and `.npy` feature matrices in `features/` identically to the benchmark notebooks—or download the precomputed `.npy` feature files directly from [Google Drive](https://drive.google.com/drive/folders/1oZmDBfF-ZpY43qYepMf5uDE9pwRSK5L2) and place them in `features/`.

### 1. Run Full Extraction
From the repository root (with your virtual environment activated):
```bash
python scripts/generate_features.py
```
The script automatically:
1. Downloads `google-research-datasets/go_emotions` (`simplified` config) from Hugging Face and caches it under `data/raw/`.
2. Runs the default `emotion_preserving` preprocessing pipeline, saving `data/processed/{train,validation,test}.jsonl`, `features/{train,validation,test}_labels.npy`, and `features/preprocessing_metadata.json`.
3. Fits traditional vectorizers on the **training split only** (`is_train=True`) and transforms validation/test (`is_train=False`), saving dense `.npy` matrices.
4. Extracts $L_2$-normalized modern dense embeddings (Word2Vec, `glove-wiki-gigaword-100`, and frozen `distilbert-base-uncased` `[CLS]`, using CUDA automatically if a GPU is available) and saves them as `.npy` files.
5. Prints a summary inventory of all generated `.npy` files (shape, dtype, and size in MB).

> **Disk Space & Hardware Notes:**
> - Traditional feature matrices are saved as **dense** `.npy` arrays for uniform downstream loading. On the full dataset (`43,410` train / `5,426` val / `5,427` test), the traditional `.npy` files require **~15.5 GB** of free disk space (`~3.3 GB` per `10,000`-dim training matrix).
> - GloVe (`glove-wiki-gigaword-100`, ~128 MB) and `distilbert-base-uncased` (~268 MB) are downloaded on first run.
> - Extracting `bert_cls` on CPU is slow; run on a GPU or pass `--skip-bert` on CPU-only machines.

### 2. Selective & Fast Subset Runs
Use CLI flags to generate only specific feature groups or test on a smaller subset:

```bash
# Quick smoke test on 2,000 training rows (500 val / 500 test), skipping DistilBERT
python scripts/generate_features.py --subset 2000 --skip-bert

# Generate ONLY traditional sparse-turned-dense .npy features
python scripts/generate_features.py --skip-word2vec --skip-glove --skip-bert

# Generate ONLY modern embeddings (Word2Vec + GloVe + DistilBERT [CLS])
python scripts/generate_features.py --skip-traditional

# Generate ONLY frozen DistilBERT [CLS] embeddings (e.g., on a GPU machine)
python scripts/generate_features.py --skip-traditional --skip-word2vec --skip-glove

# Save into custom output directories
python scripts/generate_features.py --data-dir data/custom --features-dir features_custom
```

| Flag | Description |
| :--- | :--- |
| `--subset N` | Sample `N` training rows and `N // 4` validation/test rows (`random_state=42`). |
| `--data-dir PATH` | Output directory for processed `.jsonl` splits (default: `data/processed`). |
| `--features-dir PATH` | Output directory for `.npy` files and metadata (default: `features`). |
| `--skip-traditional` | Skip BoW, TF–IDF `(1,1)`, TF–IDF `(1,2)`, and `char_wb` `(3,5)` extraction. |
| `--skip-word2vec` | Skip corpus-trained Word2Vec extraction. |
| `--skip-glove` | Skip pretrained `glove-wiki-gigaword-100` extraction. |
| `--skip-bert` | Skip frozen `distilbert-base-uncased` `[CLS]` extraction. |

### 3. Generated `.npy` Files & Shapes

| File Pattern (`features/`) | Representation | Train Shape | Val / Test Shape |
| :--- | :--- | :---: | :---: |
| `{train,validation,test}_labels.npy` | Multi-hot labels (`uint8`) | `(43410, 28)` | `(5426, 28)` / `(5427, 28)` |
| `bow_unigram_{train,val,test}.npy` | Bag-of-Words `(1, 1)` | `(43410, 8000)` | `(5426, 8000)` / `(5427, 8000)` |
| `tfidf_word_11_{train,val,test}.npy` | Word TF–IDF `(1, 1)` | `(43410, 10000)` | `(5426, 10000)` / `(5427, 10000)` |
| `tfidf_word_12_{train,val,test}.npy` | Word TF–IDF `(1, 2)` | `(43410, 10000)` | `(5426, 10000)` / `(5427, 10000)` |
| `char_wb_35_{train,val,test}.npy` | Character n-grams `(3, 5)` | `(43410, 10000)` | `(5426, 10000)` / `(5427, 10000)` |
| `word2vec_{train,val,test}.npy` | Corpus Word2Vec (mean pool, $L_2$-norm) | `(43410, 100)` | `(5426, 100)` / `(5427, 100)` |
| `glove_{train,val,test}.npy` | GloVe-100d (mean pool, $L_2$-norm) | `(43410, 100)` | `(5426, 100)` / `(5427, 100)` |
| `bert_cls_{train,val,test}.npy` | Frozen DistilBERT `[CLS]` ($L_2$-norm) | `(43410, 768)` | `(5426, 768)` / `(5427, 768)` |

### 4. Loading Generated Features in Python
You can load any saved `.npy` array directly with `numpy` or via `modules.feature_io.load_features`:
```python
import numpy as np
from modules.feature_io import load_features

X_train = load_features("tfidf_word_12_train", features_dir="features", save_format="npy")
y_train = np.load("features/train_labels.npy", allow_pickle=False)
```
*(If you prefer smaller disk footprints in custom scripts, `TraditionalFeatureConfig` supports `save_format="npz"` for sparse CSR matrices, and both extractors support `save_format="h5"` for HDF5.)*

---

## Links

- **Final PDF Report:** [`reports/Group_12_Report.pdf`](reports/Group_12_Report.pdf)
- **GitHub Repository:** [https://github.com/TCL03-HCMUT/ML-Assignment](https://github.com/TCL03-HCMUT/ML-Assignment)
- **Precomputed `.npy` Features (Google Drive):** [Download Precomputed Features](https://drive.google.com/drive/folders/1oZmDBfF-ZpY43qYepMf5uDE9pwRSK5L2)
- **Colab Notebook — Traditional & Modern Feature Pipelines (Tracks A & B):** [Open in Google Colab](https://colab.research.google.com/drive/1UIuPIfJq2q2F6gfrCZIn853xQUgyKZ1p?usp=sharing)
- **Colab Notebook — Transformer Pipeline (Track C):** [Open in Google Colab](https://colab.research.google.com/drive/1dus3XY5DFnLgC4omqsFs6AK2ilVUBPPZ?hl=vi)
