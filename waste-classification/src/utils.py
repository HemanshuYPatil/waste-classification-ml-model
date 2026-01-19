import os
import random
from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


@dataclass
class LabelMapping:
    final_classes: list
    mapping: Dict[str, str]

    def to_index(self) -> Dict[str, int]:
        return {name: idx for idx, name in enumerate(self.final_classes)}


@dataclass
class PathsConfig:
    dataset_root: str
    outputs_dir: str
    models_dir: str
    artifacts_dir: str
    splits_dir: str
    logs_dir: str
    reports_dir: str


@dataclass
class TrainingConfig:
    image_size: int
    batch_size: int
    epochs_frozen: int
    epochs_finetune: int
    base_lr: float
    finetune_lr: float
    confidence_threshold: float
    train_split: float
    val_split: float
    test_split: float
    class_balance: bool
    freeze_until_layer: int
    cache_dataset: bool
    use_mixed_precision: bool


@dataclass
class AugmentationConfig:
    random_flip: bool
    random_rotation: float
    random_zoom: float
    random_contrast: float
    random_brightness: float


@dataclass
class RuntimeConfig:
    num_workers: int


@dataclass
class ProjectConfig:
    project: Dict[str, Any]
    paths: PathsConfig
    training: TrainingConfig
    augmentation: AugmentationConfig
    labels: LabelMapping
    runtime: RuntimeConfig


def parse_config(cfg: Dict[str, Any]) -> ProjectConfig:
    return ProjectConfig(
        project=cfg["project"],
        paths=PathsConfig(**cfg["paths"]),
        training=TrainingConfig(**cfg["training"]),
        augmentation=AugmentationConfig(**cfg["augmentation"]),
        labels=LabelMapping(**cfg["labels"]),
        runtime=RuntimeConfig(**cfg["runtime"]),
    )
