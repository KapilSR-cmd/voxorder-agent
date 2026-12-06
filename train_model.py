import os
import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def build_feature_extractor():
    """Combines word n-grams and character subword n-grams for typo & syntax resilience."""
    return FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            lowercase=True
        ))
    ])

def main():
    dataset_path = os.path.join(BASE_DIR, "intent_dataset.csv")
    df = pd.read_csv(dataset_path).dropna()

    X = df["text"].astype(str)
    y = df["intent"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.25),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=2.5, random_state=42),
        "Calibrated Linear SVM": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=42), cv=3
        )
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    benchmark_results = []
    best_model = None
    best_name = ""
    best_f1 = -1.0

    print("=" * 68)
    print("VoxOrder AI — Intent Classifier Training & 5-Fold CV Benchmark")
    print("=" * 68)

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("features", build_feature_extractor()),
            ("clf", clf)
        ])

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_macro")
        pipe.fit(X_train, y_train)

        # Measure single-query average inference latency
        t0 = time.perf_counter()
        preds = pipe.predict(X_test)
        elapsed_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0

        test_acc = accuracy_score(y_test, preds)
        test_f1 = f1_score(y_test, preds, average="macro")

        print(f"\nModel: {name}")
        print(f"  5-Fold CV Macro-F1 : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"  Holdout Accuracy   : {test_acc:.4f}")
        print(f"  Holdout Macro-F1   : {test_f1:.4f}")
        print(f"  Avg Inference Time : {elapsed_ms:.3f} ms / query")

        benchmark_results.append({
            "model": name,
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "test_accuracy": round(float(test_acc), 4),
            "test_f1": round(float(test_f1), 4),
            "latency_ms": round(float(elapsed_ms), 3)
        })

        if test_f1 >= best_f1:
            best_f1 = test_f1
            best_name = name
            best_model = pipe

    print("\n" + "=" * 68)
    print(f"Selected Production Model: {best_name} (Macro-F1: {best_f1:.4f})")
    print("=" * 68)
    final_preds = best_model.predict(X_test)
    print("\nDetailed Classification Report:\n")
    print(classification_report(y_test, final_preds))

    # Save trained pipeline & metrics summary
    model_out = os.path.join(BASE_DIR, "intent_model.joblib")
    metrics_out = os.path.join(BASE_DIR, "model_metrics.json")

    joblib.dump(best_model, model_out)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump({
            "selected_model": best_name,
            "dataset_size": int(len(df)),
            "num_intents": int(y.nunique()),
            "benchmarks": benchmark_results
        }, f, indent=2)

    print(f"Saved model   -> {model_out}")
    print(f"Saved metrics -> {metrics_out}")

if __name__ == "__main__":
    main()