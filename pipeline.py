# pipeline.py
import json
import joblib
import numpy as np
from datetime import datetime

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

SEED = 42  # fixed seed → reproducible runs

def build_pipeline():
    """Chain preprocessor + model into one sklearn Pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=SEED, max_iter=200))
    ])

def load_and_split():
    """Load Iris and split into train / val / test."""
    iris = load_iris()
    X, y = iris.data, iris.target

    # First split: 80% train+val, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    # Second split: 75% train, 25% val (of the 80%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp
    )

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test

def evaluate(pipeline, X, y, split_name):
    """Evaluate and return metrics dict."""
    preds = pipeline.predict(X)
    acc = accuracy_score(y, preds)
    report = classification_report(y, preds, output_dict=True)
    print(f"\n[{split_name}] Accuracy: {acc:.4f}")
    print(classification_report(y, preds))
    return {"split": split_name, "accuracy": acc, "report": report}

def run():
    print("=" * 50)
    print("  Task 8 — End-to-End ML Pipeline")
    print("=" * 50)

    # 1. Load & split
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

    # 2. Build pipeline
    pipe = build_pipeline()

    # 3. Train (fit only on train data)
    pipe.fit(X_train, y_train)
    print("\n✅ Model trained.")

    # 4. Evaluate on val + test (unseen data)
    val_metrics  = evaluate(pipe, X_val,  y_val,  "Validation")
    test_metrics = evaluate(pipe, X_test, y_test, "Test")

    # 5. Save model artifact
    joblib.dump(pipe, "artifacts/model_pipeline.pkl")
    print("\n✅ Model saved → artifacts/model_pipeline.pkl")

    # 6. Save metrics artifact
    metrics = {
        "run_timestamp": datetime.now().isoformat(),
        "seed": SEED,
        "validation": val_metrics,
        "test": test_metrics
    }
    with open("artifacts/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("✅ Metrics saved → artifacts/metrics.json")

    # 7. Append to experiment log
    log_entry = {
        "timestamp": metrics["run_timestamp"],
        "val_accuracy": val_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"]
    }
    with open("logs/experiment_log.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    print("✅ Logged → logs/experiment_log.jsonl")

    print("\n🎉 Pipeline complete!")

if __name__ == "__main__":
    run()