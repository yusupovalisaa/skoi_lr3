import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / "data" / "test"
CLASSES = range(10)


def read_mnist(path):
    rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.uint8)
    pixels = rows[:, 1:].reshape(-1, 28, 28)
    return pixels, rows[:, 0]


def training_split(path, rng):
    pixels, labels = read_mnist(path)
    train_ids, val_ids = [], []
    for digit in CLASSES:
        candidates = rng.permutation(np.flatnonzero(labels == digit))
        train_ids.extend(candidates[:1200])
        val_ids.extend(candidates[1200:1500])
    train_ids = np.array(train_ids)
    val_ids = np.array(val_ids)
    return (
        pixels[train_ids].astype("float32") / 255,
        labels[train_ids].astype("int64"),
        pixels[val_ids].astype("float32") / 255,
        labels[val_ids].astype("int64"),
    )


def load_test(test_dir=TEST_DIR):
    with (test_dir / "labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError("Файл разметки не содержит изображений.")
    images = []
    for item in records:
        if int(item["label"]) not in CLASSES:
            raise ValueError(f"Неверная метка для {item['file']}: {item['label']}")
        with Image.open(test_dir / item["file"]) as image:
            if image.size != (28, 28):
                raise ValueError(f"Ожидалось изображение 28 × 28: {item['file']}")
            images.append(np.asarray(image.convert("L"), dtype="float32") / 255)
    labels = np.array([int(item["label"]) for item in records], dtype="int64")
    return np.stack(images), labels, records
