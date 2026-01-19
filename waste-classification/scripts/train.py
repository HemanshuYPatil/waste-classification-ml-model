import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.append(ROOT_DIR)

from src.data import build_dataframe, split_dataframe, make_dataset
from src.model import build_efficientnet, compile_model
from src.utils import load_config, parse_config, ensure_dirs, set_seeds


def _load_or_create_splits(cfg):
    train_path = os.path.join(cfg.paths.splits_dir, "train.csv")
    val_path = os.path.join(cfg.paths.splits_dir, "val.csv")
    test_path = os.path.join(cfg.paths.splits_dir, "test.csv")

    if os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path):
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
    else:
        df = build_dataframe(cfg.paths.dataset_root, cfg.labels)
        train_df, val_df, test_df = split_dataframe(
            df,
            cfg.training.train_split,
            cfg.training.val_split,
            cfg.training.test_split,
            cfg.project["seed"],
        )
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
    return train_df, val_df, test_df


def _freeze_for_finetune(base_model, freeze_until_layer: int) -> None:
    base_model.trainable = True
    layers = base_model.layers
    if freeze_until_layer == 0:
        return
    if freeze_until_layer < 0:
        for layer in layers[:freeze_until_layer]:
            layer.trainable = False
    else:
        for layer in layers[:freeze_until_layer]:
            layer.trainable = False


def main(config_path: str) -> None:
    cfg = parse_config(load_config(config_path))
    set_seeds(cfg.project["seed"])

    ensure_dirs(cfg.paths.outputs_dir, cfg.paths.models_dir, cfg.paths.artifacts_dir, cfg.paths.logs_dir, cfg.paths.splits_dir)

    if cfg.training.use_mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    train_df, val_df, _ = _load_or_create_splits(cfg)
    label_to_index = cfg.labels.to_index()

    train_ds = make_dataset(
        train_df,
        label_to_index,
        cfg.training.image_size,
        cfg.training.batch_size,
        shuffle=True,
        augment=True,
        augmentation_cfg=cfg.augmentation,
        cache=cfg.training.cache_dataset,
    )
    val_ds = make_dataset(
        val_df,
        label_to_index,
        cfg.training.image_size,
        cfg.training.batch_size,
        shuffle=False,
        augment=False,
        augmentation_cfg=cfg.augmentation,
        cache=cfg.training.cache_dataset,
    )

    model, base_model = build_efficientnet(len(label_to_index), cfg.training.image_size)

    base_model.trainable = False
    compile_model(model, cfg.training.base_lr)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(cfg.paths.models_dir, "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(cfg.paths.logs_dir, "training_log.csv")),
    ]

    class_weight = None
    if cfg.training.class_balance:
        y_train = train_df["label"].map(label_to_index).values
        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(len(label_to_index)),
            y=y_train,
        )
        class_weight = {i: w for i, w in enumerate(weights)}

    history_frozen = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.training.epochs_frozen,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    _freeze_for_finetune(base_model, cfg.training.freeze_until_layer)
    compile_model(model, cfg.training.finetune_lr)

    history_finetune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.training.epochs_finetune,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    model.save(os.path.join(cfg.paths.models_dir, "final_model.keras"))

    with open(os.path.join(cfg.paths.artifacts_dir, "label_to_index.json"), "w", encoding="utf-8") as f:
        json.dump(label_to_index, f, indent=2)

    history = {
        "frozen": history_frozen.history,
        "finetune": history_finetune.history,
    }
    with open(os.path.join(cfg.paths.logs_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("Training complete. Saved models to", cfg.paths.models_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
