import os
from typing import Dict, Tuple

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import efficientnet

from .utils import LabelMapping


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _list_images(root: str) -> list:
    items = []
    for class_name in os.listdir(root):
        class_dir = os.path.join(root, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                items.append((class_name, os.path.join(class_dir, fname)))
    return items


def build_dataframe(dataset_root: str, mapping: LabelMapping) -> pd.DataFrame:
    rows = []
    for class_name, path in _list_images(dataset_root):
        if class_name not in mapping.mapping:
            continue
        final_label = mapping.mapping[class_name]
        rows.append({"filepath": path, "source_label": class_name, "label": final_label})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No images found with the provided mapping.")
    return df


def split_dataframe(
    df: pd.DataFrame,
    train_split: float,
    val_split: float,
    test_split: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs(train_split + val_split + test_split - 1.0) > 1e-6:
        raise ValueError("Train/val/test splits must sum to 1.0")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_split),
        stratify=df["label"],
        random_state=seed,
    )
    val_ratio = val_split / (val_split + test_split)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_ratio),
        stratify=temp_df["label"],
        random_state=seed,
    )
    return train_df, val_df, test_df


def _decode_image(path: tf.Tensor, image_size: int) -> tf.Tensor:
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, [image_size, image_size])
    return tf.cast(img, tf.float32)


def build_augmentation_layer(cfg) -> tf.keras.Sequential:
    layers = []
    if cfg.random_flip:
        layers.append(tf.keras.layers.RandomFlip("horizontal"))
    if cfg.random_rotation and cfg.random_rotation > 0:
        layers.append(tf.keras.layers.RandomRotation(cfg.random_rotation))
    if cfg.random_zoom and cfg.random_zoom > 0:
        layers.append(tf.keras.layers.RandomZoom(cfg.random_zoom))
    if cfg.random_contrast and cfg.random_contrast > 0:
        layers.append(tf.keras.layers.RandomContrast(cfg.random_contrast))
    return tf.keras.Sequential(layers, name="augmentation")


def _apply_brightness(image: tf.Tensor, delta: float) -> tf.Tensor:
    if delta and delta > 0:
        image = tf.image.random_brightness(image, max_delta=delta * 255.0)
        image = tf.clip_by_value(image, 0.0, 255.0)
    return image


def make_dataset(
    df: pd.DataFrame,
    label_to_index: Dict[str, int],
    image_size: int,
    batch_size: int,
    shuffle: bool,
    augment: bool,
    augmentation_cfg,
    cache: bool,
) -> tf.data.Dataset:
    paths = df["filepath"].values
    labels = df["label"].map(label_to_index).values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), reshuffle_each_iteration=True)

    aug = build_augmentation_layer(augmentation_cfg) if augment else None

    def _process(path, label):
        image = _decode_image(path, image_size)
        if augment:
            image = aug(image, training=True)
            image = _apply_brightness(image, augmentation_cfg.random_brightness)
        image = efficientnet.preprocess_input(image)
        return image, tf.one_hot(label, depth=len(label_to_index))

    ds = ds.map(_process, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
