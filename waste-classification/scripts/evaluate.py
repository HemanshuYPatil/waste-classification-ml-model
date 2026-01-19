import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.append(ROOT_DIR)

from src.data import make_dataset
from src.utils import load_config, parse_config


def main(config_path: str, model_path: str) -> None:
    cfg = parse_config(load_config(config_path))
    label_to_index = {name: idx for idx, name in enumerate(cfg.labels.final_classes)}

    test_path = os.path.join(cfg.paths.splits_dir, "test.csv")
    if not os.path.exists(test_path):
        raise FileNotFoundError("Test split not found. Run preprocess or training first.")

    test_df = pd.read_csv(test_path)
    test_ds = make_dataset(
        test_df,
        label_to_index,
        cfg.training.image_size,
        cfg.training.batch_size,
        shuffle=False,
        augment=False,
        augmentation_cfg=cfg.augmentation,
        cache=False,
    )

    model = tf.keras.models.load_model(model_path)
    probs = model.predict(test_ds, verbose=0)
    preds = np.argmax(probs, axis=1)
    y_true = test_df["label"].map(label_to_index).values

    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, average="weighted", zero_division=0)
    rec = recall_score(y_true, preds, average="weighted", zero_division=0)

    cm = confusion_matrix(y_true, preds)
    report = classification_report(y_true, preds, target_names=cfg.labels.final_classes, output_dict=True, zero_division=0)

    os.makedirs(cfg.paths.reports_dir, exist_ok=True)
    with open(os.path.join(cfg.paths.reports_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "classification_report": report,
            },
            f,
            indent=2,
        )

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cfg.labels.final_classes, yticklabels=cfg.labels.final_classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.paths.reports_dir, "confusion_matrix.png"))
    plt.close()

    confidences = np.max(probs, axis=1)
    plt.figure(figsize=(8, 4))
    plt.hist(confidences, bins=20, color="#2c7fb8")
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.paths.reports_dir, "confidence_hist.png"))
    plt.close()

    print("Evaluation complete. Reports saved to", cfg.paths.reports_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default="models/best_model.keras")
    args = parser.parse_args()
    main(args.config, args.model)
