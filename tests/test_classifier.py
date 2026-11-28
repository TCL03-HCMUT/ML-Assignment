"""Unit tests for Classifier module."""

import os
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.config import ClassifierConfig
from modules.classifier import (
    Classifier,
    list_classifiers,
    check_compatibility,
    CLASSIFIER_REGISTRY,
)


def test_list_classifiers():
    df = list_classifiers()
    assert len(df) == 7
    expected = {"logistic_regression", "svm", "decision_tree", "random_forest", "naive_bayes", "knn", "mlp"}
    assert set(df["classifier"]) == expected
    assert "family" in df.columns
    assert "speed" in df.columns


def test_check_compatibility():
    X_sp_pos = sparse.csr_matrix([[1, 2], [3, 4]])
    X_dn_neg = np.array([[-1.0, 2.0], [3.0, -4.0]])

    ok_sp, _ = check_compatibility("logistic_regression", X_sp_pos)
    assert ok_sp

    ok_nb, _ = check_compatibility("naive_bayes", X_dn_neg)
    assert not ok_nb


def test_classifier_train_predict_tune():
    np.random.seed(42)
    X = np.random.randn(60, 10)
    y = (np.random.rand(60, 4) > 0.7).astype(int)

    for ctype in ["logistic_regression", "svm", "decision_tree", "random_forest", "knn", "mlp"]:
        cfg = ClassifierConfig(classifier_type=ctype, random_state=42)
        clf = Classifier(cfg)
        clf.train(X, y)

        preds = clf.predict(X)
        assert preds.shape == (60, 4)

        probs = clf.predict_proba(X)
        assert probs.shape == (60, 4)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)

        th = clf.tune_thresholds(X, y)
        assert len(th) == 4
        tuned_preds = clf.predict(X)
        assert tuned_preds.shape == (60, 4)


def test_classifier_sparse_input():
    X_sp = sparse.csr_matrix(np.random.rand(40, 15))
    y = (np.random.rand(40, 3) > 0.6).astype(int)

    clf = Classifier(ClassifierConfig(classifier_type="naive_bayes"))
    clf.train(X_sp, y)
    preds = clf.predict(X_sp)
    assert preds.shape == (40, 3)


if __name__ == "__main__":
    test_list_classifiers()
    test_check_compatibility()
    test_classifier_train_predict_tune()
    test_classifier_sparse_input()
    print("All classifier tests passed successfully!")
