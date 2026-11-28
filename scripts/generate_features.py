"""Generate all .npy feature arrays and label matrices identically to the notebooks."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gensim
import numpy as np

from modules.config import (
    FEATURES_DIR,
    ModernFeatureConfig,
    PreprocessingConfig,
    TraditionalFeatureConfig,
)
from modules.data_loader import load_goemotions_data
from modules.data_preparation import prepare_splits
from modules.modern_features import ModernFeatureExtractor
from modules.traditional_pipeline import TraditionalFeatureExtractor

RANDOM_STATE = 42


def parse_args():
    parser = argparse.ArgumentParser(description="Generate .npy feature matrices matching traditional_modern_pipeline.ipynb.")
    parser.add_argument("--subset", type=int, default=None, help="Optional max training rows (val/test scaled to 1/4).")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Output directory for processed .jsonl splits.")
    parser.add_argument("--features-dir", type=str, default=FEATURES_DIR, help="Output directory for .npy files.")
    parser.add_argument("--skip-traditional", action="store_true", help="Skip BoW / TF-IDF / char n-gram extraction.")
    parser.add_argument("--skip-word2vec", action="store_true", help="Skip Word2Vec extraction.")
    parser.add_argument("--skip-glove", action="store_true", help="Skip GloVe extraction.")
    parser.add_argument("--skip-bert", action="store_true", help="Skip frozen DistilBERT [CLS] extraction.")
    return parser.parse_args()


def load_and_prepare(subset: int | None, data_dir: str, features_dir: str):
    df_train, df_val, df_test = load_goemotions_data()
    if subset is not None:
        df_train = df_train.sample(min(subset, len(df_train)), random_state=RANDOM_STATE).reset_index(drop=True)
        df_val = df_val.sample(min(max(subset // 4, 1), len(df_val)), random_state=RANDOM_STATE).reset_index(drop=True)
        df_test = df_test.sample(min(max(subset // 4, 1), len(df_test)), random_state=RANDOM_STATE).reset_index(drop=True)

    splits = {"train": df_train, "validation": df_val, "test": df_test}
    processed, impact, _ = prepare_splits(splits, PreprocessingConfig(), data_dir=data_dir, features_dir=features_dir)
    print("\nPrepared preprocessed splits & label .npy matrices:")
    print(impact.to_string(index=False))
    return processed


def generate_traditional(train_texts, val_texts, test_texts, features_dir: str):
    configs = {
        "tfidf_word_12": TraditionalFeatureConfig(feature_type="tfidf", ngram_range=(1, 2), max_features=10000, features_dir=features_dir),
        "tfidf_word_11": TraditionalFeatureConfig(feature_type="tfidf", ngram_range=(1, 1), max_features=10000, features_dir=features_dir),
        "bow_unigram": TraditionalFeatureConfig(feature_type="bow", ngram_range=(1, 1), max_features=8000, features_dir=features_dir),
        "char_wb_35": TraditionalFeatureConfig(feature_type="ngram", ngram_range=(3, 5), max_features=10000, features_dir=features_dir),
    }

    print("\n── Traditional Feature Extraction ──")
    for name, cfg in configs.items():
        extractor = TraditionalFeatureExtractor(cfg)
        X_tr = extractor.extract_and_save(train_texts, f"{name}_train", is_train=True)
        extractor.extract_and_save(val_texts, f"{name}_val", is_train=False)
        extractor.extract_and_save(test_texts, f"{name}_test", is_train=False)
        sparsity = 100.0 * (1.0 - X_tr.nnz / (X_tr.shape[0] * X_tr.shape[1]))
        print(f"[{name:14s}] train shape={X_tr.shape} | sparsity={sparsity:.1f}%")


def generate_modern(train_texts, val_texts, test_texts, args):
    print("\n── Modern Feature Extraction ──")

    if not args.skip_word2vec:
        tokenized_train = [t.split() for t in train_texts]
        w2v_model = gensim.models.Word2Vec(
            tokenized_train, vector_size=100, window=5, min_count=2, workers=4, seed=RANDOM_STATE
        )
        w2v_cfg = ModernFeatureConfig(
            embedding_type="word2vec", normalize_embeddings=True, features_dir=args.features_dir
        )
        w2v_ext = ModernFeatureExtractor(w2v_cfg, model=w2v_model.wv)
        X_tr = w2v_ext.extract_and_save(train_texts.tolist(), "word2vec_train")
        w2v_ext.extract_and_save(val_texts.tolist(), "word2vec_val")
        w2v_ext.extract_and_save(test_texts.tolist(), "word2vec_test")
        print(f"[word2vec      ] train shape={X_tr.shape}")

    if not args.skip_glove:
        glove_cfg = ModernFeatureConfig(
            embedding_type="glove",
            model_name="glove-wiki-gigaword-100",
            normalize_embeddings=True,
            features_dir=args.features_dir,
        )
        glove_ext = ModernFeatureExtractor(glove_cfg)
        X_tr = glove_ext.extract_and_save(train_texts.tolist(), "glove_train")
        glove_ext.extract_and_save(val_texts.tolist(), "glove_val")
        glove_ext.extract_and_save(test_texts.tolist(), "glove_test")
        print(f"[glove_100d    ] train shape={X_tr.shape}")

    if not args.skip_bert:
        bert_cfg = ModernFeatureConfig(
            embedding_type="bert",
            model_name="distilbert-base-uncased",
            pooling_strategy="cls",
            normalize_embeddings=True,
            features_dir=args.features_dir,
        )
        bert_ext = ModernFeatureExtractor(bert_cfg)
        X_tr = bert_ext.extract_and_save(train_texts.tolist(), "bert_cls_train")
        bert_ext.extract_and_save(val_texts.tolist(), "bert_cls_val")
        bert_ext.extract_and_save(test_texts.tolist(), "bert_cls_test")
        print(f"[bert_cls      ] train shape={X_tr.shape}")


def print_inventory(features_dir: str):
    print("\n── Generated .npy Inventory ──")
    print(f"{'Filename':32s} {'Shape':18s} {'Dtype':10s} {'Size (MB)':>10s}")
    print("-" * 74)
    for path in sorted(Path(features_dir).glob("*.npy")):
        arr = np.load(path, mmap_mode="r")
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"{path.name:32s} {str(arr.shape):18s} {str(arr.dtype):10s} {size_mb:10.2f}")


def main():
    args = parse_args()
    processed = load_and_prepare(args.subset, args.data_dir, args.features_dir)

    train_texts = processed["train"]["processed_text"]
    val_texts = processed["validation"]["processed_text"]
    test_texts = processed["test"]["processed_text"]

    if not args.skip_traditional:
        generate_traditional(train_texts, val_texts, test_texts, args.features_dir)

    generate_modern(train_texts, val_texts, test_texts, args)
    print_inventory(args.features_dir)


if __name__ == "__main__":
    main()
