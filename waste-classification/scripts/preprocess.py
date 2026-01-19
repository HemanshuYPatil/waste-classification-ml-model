import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.append(ROOT_DIR)

from src.data import build_dataframe, split_dataframe
from src.utils import load_config, parse_config, ensure_dirs, set_seeds


def main(config_path: str) -> None:
    cfg = parse_config(load_config(config_path))
    set_seeds(cfg.project["seed"])

    ensure_dirs(cfg.paths.splits_dir, cfg.paths.reports_dir)

    df = build_dataframe(cfg.paths.dataset_root, cfg.labels)
    train_df, val_df, test_df = split_dataframe(
        df,
        cfg.training.train_split,
        cfg.training.val_split,
        cfg.training.test_split,
        cfg.project["seed"],
    )

    train_path = os.path.join(cfg.paths.splits_dir, "train.csv")
    val_path = os.path.join(cfg.paths.splits_dir, "val.csv")
    test_path = os.path.join(cfg.paths.splits_dir, "test.csv")
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    label_counts = df["label"].value_counts().to_dict()
    report = {
        "total_images": len(df),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "label_counts": label_counts,
        "mapping": cfg.labels.mapping,
        "final_classes": cfg.labels.final_classes,
    }
    with open(os.path.join(cfg.paths.reports_dir, "dataset_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved splits to", cfg.paths.splits_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
