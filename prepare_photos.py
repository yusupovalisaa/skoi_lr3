"""Подготовка собственных фотографий."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from data import ROOT

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def prepare_image(source, threshold=None):
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("L")
    # Ограничиваем рабочий размер, сохраняя пропорции исходной фотографии.
    image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    if np.ptp(np.asarray(image)) < 10:
        raise ValueError(f"Слишком низкий контраст: {source}")
    ink = np.asarray(ImageOps.invert(ImageOps.autocontrast(image, cutoff=1)))

    # Порог Оцу отделяет тёмные штрихи от светлого фона.
    histogram = np.bincount(ink.ravel(), minlength=256).astype(float)
    counts = np.cumsum(histogram)
    moments = np.cumsum(histogram * np.arange(256))
    denominator = counts * (ink.size - counts)
    variance = np.divide(
        (moments[-1] * counts - moments * ink.size) ** 2,
        denominator, out=np.zeros(256), where=denominator > 0,
    )
    selected_threshold = int(variance.argmax()) if threshold is None else threshold
    foreground = ink > selected_threshold
    if not foreground.any():
        raise ValueError(f"Не удалось выделить цифру: {source}")
    ys, xs = np.nonzero(foreground)
    pixels = np.where(foreground, ink, 0).astype("uint8")
    digit = Image.fromarray(pixels).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    values = np.asarray(canvas, dtype=float)
    yy, xx = np.indices(values.shape)
    center_x = (xx * values).sum() / values.sum()
    center_y = (yy * values).sum() / values.sum()
    shift_x = round(13.5 - center_x)
    shift_y = round(13.5 - center_y)
    # Ограничиваем перенос, чтобы сохранить все штрихи внутри кадра.
    visible_y, visible_x = np.nonzero(values)
    shift_x = int(np.clip(shift_x, -visible_x.min(), 27 - visible_x.max()))
    shift_y = int(np.clip(shift_y, -visible_y.min(), 27 - visible_y.max()))
    return canvas.transform(
        (28, 28), Image.Transform.AFFINE, (1, 0, -shift_x, 0, 1, -shift_y), fillcolor=0,
    )


def prepare_dataset(source, output, labels=None, threshold=None):
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Выберите пустую папку для результата: {output}")
    if labels is None:
        candidates = [(path, path.parent.name) for path in sorted(source.rglob("*"))
                      if path.is_file()]
    else:
        with labels.open(encoding="utf-8-sig", newline="") as stream:
            candidates = [(source / row["file"], row["label"])
                          for row in csv.DictReader(stream)]
    if not candidates:
        raise ValueError(f"Положите фотографии в папки {source}/0 … {source}/9.")
    records = []
    prepared = []
    for path, label in candidates:
        path = path.resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"Фотография должна находиться внутри {source}: {path}")
        if path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Нужен формат JPG, PNG, BMP, TIFF или WEBP: {path}")
        if labels is None and path.parent.parent != source:
            raise ValueError(f"Поместите {path.name} в подпапку 0 … 9 по правильной цифре.")
        if label not in set("0123456789"):
            raise ValueError(f"Метка должна быть цифрой от 0 до 9: {path}")
        label = int(label)
        filename = f"photo_{len(records) + 1:03d}.png"
        prepared.append(prepare_image(path, threshold))
        records.append({"file": filename, "label": label,
                        "source_file": path.relative_to(source).as_posix()})

    output.mkdir(parents=True, exist_ok=True)
    for image, record in zip(prepared, records):
        image.save(output / record["file"])
    with (output / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Подготовлено {len(records)} изображений 28 × 28. Папка: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "photos_raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "photos_28")
    parser.add_argument("--labels", type=Path,
                        help="CSV со столбцами file,label для фотографий в одной папке")
    parser.add_argument("--threshold", type=int, choices=range(256), metavar="0..255",
                        help="Порог яркости штрихов после инверсии, по умолчанию порог Оцу")
    args = parser.parse_args()
    try:
        prepare_dataset(args.source.resolve(), args.output.resolve(), args.labels, args.threshold)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
