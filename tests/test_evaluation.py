"""Unit tests for Evaluation module."""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.config import EvaluationConfig
from modules.evaluation import (
    compute_metrics,
    compute_per_class_f1,
    find_best_thresholds,
    apply_thresholds,
    compare_pipelines,
    plot_per_class_f1,
    plot_confusion_matrix,
    plot_results_heatmap,
    plot_top_configurations,
)


def test_evaluation_metrics():
    np.random.seed(42)
    y_true = (np.random.rand(50, 5) > 0.7).astype(int)
    y_pred = (np.random.rand(50, 5) > 0.7).astype(int)

    m = compute_metrics(y_true, y_pred, EvaluationConfig(show_classification_report=False))
    assert "subset_accuracy" in m
    assert "f1_micro" in m
    assert "f1_macro" in m
    assert "hamming_loss" in m
    assert 0.0 <= m["f1_micro"] <= 1.0


def test_per_class_f1():
    np.random.seed(42)
    y_true = (np.random.rand(40, 3) > 0.7).astype(int)
    y_pred = (np.random.rand(40, 3) > 0.7).astype(int)

    scores = compute_per_class_f1(y_true, y_pred, class_names=["a", "b", "c"])
    assert list(scores.keys()) == ["a", "b", "c"]


def test_threshold_tuning():
    np.random.seed(42)
    y_true = (np.random.rand(50, 3) > 0.7).astype(int)
    y_probs = np.random.rand(50, 3)

    th = find_best_thresholds(y_true, y_probs)
    assert len(th) == 3
    preds = apply_thresholds(y_probs, th)
    assert preds.shape == (50, 3)


def test_plots_generate_figures():
    np.random.seed(42)
    y_true = (np.random.rand(30, 4) > 0.7).astype(int)
    y_pred = (np.random.rand(30, 4) > 0.7).astype(int)

    fig1 = plot_per_class_f1(y_true, y_pred, class_names=["c1", "c2", "c3", "c4"])
    assert fig1 is not None

    fig2 = plot_confusion_matrix(y_true, y_pred, class_names=["c1", "c2", "c3", "c4"], top_n=3)
    assert fig2 is not None

    res = {
        "m1": {"f1_micro": 0.5, "f1_macro": 0.4},
        "m2": {"f1_micro": 0.6, "f1_macro": 0.45},
    }
    fig3 = compare_pipelines(res)
    assert fig3 is not None

    df = pd.DataFrame([
        {"model": "A", "features": "F1", "f1_micro": 0.5},
        {"model": "B", "features": "F1", "f1_micro": 0.6},
    ])
    fig4 = plot_results_heatmap(df)
    assert fig4 is not None

    fig5 = plot_top_configurations(df, top_n=2)
    assert fig5 is not None


if __name__ == "__main__":
    test_evaluation_metrics()
    test_per_class_f1()
    test_threshold_tuning()
    test_plots_generate_figures()
    print("All evaluation tests passed successfully!")

