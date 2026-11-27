import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from data import TEST_DIR
from lab import OUTPUT

BG = "#f1f5f9"
INK = "#17243a"
MUTED = "#475569"
BLUE = "#17549b"
ORANGE = "#bd4a16"


def font(size):
    for name in ("C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise OSError("Установите шрифт Segoe UI, DejaVu Sans или Arial для русских подписей.")


def text(draw, xy, value, size=17, color=INK, anchor="lt"):
    draw.text(xy, str(value), font=font(size), fill=color, anchor=anchor)


def learning_curves(history, output=OUTPUT):
    img = Image.new("RGB", (1100, 466), BG)
    draw = ImageDraw.Draw(img)
    text(draw, (33, 22), "MNIST — Динамика обучения", 28)
    for x, title, key, low, high, ticks, scale in [
        (30, "Кросс-энтропия", "loss", 0, 0.4, [0, 0.1, 0.2, 0.3, 0.4], 1),
        (570, "Точность (%)", "accuracy", 85, 100, [85, 90, 95, 100], 100),
    ]:
        draw.rounded_rectangle((x, 73, x + 500, 386), radius=12, fill="white")
        text(draw, (x + 20, 93), title, 21)
        left, top, right, bottom = x + 60, 139, x + 468, 338

        def position(epoch, value):
            return (
                left + (epoch - 1) * (right - left) / (len(history) - 1),
                bottom - (value - low) * (bottom - top) / (high - low),
            )

        for tick in ticks:
            _, y = position(1, tick)
            draw.line((left, y, right, y), fill="#e1e7ef")
            text(draw, (left - 9, y), f"{tick:g}".replace(".", ","), 15, MUTED, "rm")
        for epoch in (1, 4, 8, 12, 16):
            px, _ = position(epoch, low)
            text(draw, (px, bottom + 12), epoch, 14, MUTED, "mt")
        text(draw, ((left + right) / 2, bottom + 33), "Эпоха", 14, MUTED, "mt")
        for series, color in (("train", BLUE), ("val", ORANGE)):
            points = [position(int(row["epoch"]), float(row[f"{series}_{key}"]) * scale)
                      for row in history]
            draw.line(points, fill=color, width=3, joint="curve")
            for px, py in points:
                draw.ellipse((px - 2.5, py - 2.5, px + 2.5, py + 2.5), fill=color)

    for px, label, color in ((330, "Обучение", BLUE), (557, "Валидация", ORANGE)):
        draw.line((px, 420, px + 29, 420), fill=color, width=3)
        text(draw, (px + 38, 420), label, 17, INK, "lm")
    img.save(output / "learning_curves.png")


def test_montage(predictions, test_dir=TEST_DIR, output=OUTPUT, *,
                 title="Тестовые изображения", filename="test_montage.png"):
    rows = (len(predictions) + 9) // 10
    img = Image.new("RGB", (980, 105 + rows * 97), BG)
    draw = ImageDraw.Draw(img)
    text(draw, (22, 19), f"{title} — {len(predictions)} шт.", 28)
    for index, row in enumerate(predictions):
        x, y = 22 + index % 10 * 95, 82 + index // 10 * 97
        with Image.open(test_dir / row["file"]) as sample:
            img.paste(sample.convert("RGB").resize((65, 65), Image.Resampling.NEAREST), (x, y))
        correct = row["correct"] == "1"
        text(draw, (x + 32, y + 72), f"{row['label']} -> {row['prediction']}",
             15, BLUE if correct else ORANGE, "mt")
    img.save(output / filename)


def confusion_plot(matrix, output=OUTPUT):
    img = Image.new("RGB", (578, 591), BG)
    draw = ImageDraw.Draw(img)
    text(draw, (26, 20), "Матрица ошибок на тесте", 28)
    text(draw, (26, 53), "В ячейках указано количество изображений", 16, MUTED)
    left, top, size = 94, 103, 42
    for digit in range(10):
        text(draw, (left + digit * size + size / 2, top - 15), digit, 16, MUTED, "mm")
        text(draw, (left - 18, top + digit * size + size / 2), digit, 16, MUTED, "mm")
    text(draw, (left + 5 * size, top + 10 * size + 14), "Предсказанная цифра", 17, INK, "mt")
    axis = Image.new("RGBA", (210, 27))
    text(ImageDraw.Draw(axis), (105, 1), "Правильная цифра", 17, INK, "mt")
    axis = axis.rotate(90, expand=True)
    img.paste(axis, (29, top + 5 * size - axis.height // 2), axis)
    largest = max(map(max, matrix))
    for label, counts in enumerate(matrix):
        for predicted, count in enumerate(counts):
            x, y = left + predicted * size, top + label * size
            level = count / largest if largest else 0
            fill = tuple(round(255 + (target - 255) * level) for target in (23, 84, 155))
            draw.rectangle((x, y, x + size - 1, y + size - 1), fill=fill, outline="#dfe7f0")
            text(draw, (x + size / 2, y + size / 2), count, 16,
                 "white" if level > 0.6 else MUTED, "mm")
    img.save(output / "test_confusion.png")


def read_rows(file, output=OUTPUT):
    with (output / file).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Графики и результаты с русскими подписями")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    args = parser.parse_args()
    if (args.output / "history.csv").exists():
        learning_curves(read_rows("history.csv", args.output), args.output)
    predictions = read_rows("test_predictions.csv", args.output)
    if predictions and all(row.get("source") in ("kaggle", "my_pictures")
                           for row in predictions):
        for source, title, filename in (
            ("kaggle", "Цифры с Kaggle", "test_montage_kaggle.png"),
            ("my_pictures", "Собственные фотографии", "test_montage_photos.png"),
        ):
            selected = [row for row in predictions if row["source"] == source]
            if selected:
                test_montage(selected, args.test_dir, args.output, title=title, filename=filename)
        (args.output / "test_montage.png").unlink(missing_ok=True)
    else:
        test_montage(predictions, args.test_dir, args.output)
    metrics = json.loads((args.output / "test_metrics.json").read_text(encoding="utf-8"))
    confusion_plot(metrics["confusion"], args.output)
