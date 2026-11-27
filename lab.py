import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cnn import Adam, DigitCNN, cross_entropy
from data import ROOT, TEST_DIR, load_test, training_split

BATCH_SIZE = 128
EPOCHS = 16
SEED = 42
OUTPUT = ROOT / "results"


def batches(size):
    for start in range(0, size, BATCH_SIZE):
        yield slice(start, start + BATCH_SIZE)


def evaluate(model, images, labels):
    predictions = []
    loss = 0.0
    for batch in batches(len(labels)):
        logits, _ = model.forward(images[batch])
        batch_labels = labels[batch]
        batch_loss, _ = cross_entropy(logits, batch_labels)
        loss += batch_loss * len(batch_labels)
        predictions.extend(logits.argmax(axis=1))
    predicted = np.array(predictions)
    return {
        "loss": loss / len(labels),
        "accuracy": float(np.mean(predicted == labels)),
    }, predicted


def confusion(labels, predictions):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def macro_f1(matrix):
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    return float(np.mean(np.divide(
        2 * np.diag(matrix), denominator,
        out=np.zeros(10), where=denominator != 0,
    )))


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_model(weights):
    model = DigitCNN(np.random.default_rng(SEED))
    with np.load(weights, allow_pickle=False) as arrays:
        for key in model.params:
            model.params[key][:] = arrays[key]
    return model


def test_model(model, output, test_dir=TEST_DIR):
    images, labels, records = load_test(test_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics, predictions = evaluate(model, images, labels)
    matrix = confusion(labels, predictions)
    metrics.update(
        size=len(labels),
        correct=int(np.trace(matrix)),
        macro_f1=macro_f1(matrix),
        confusion=matrix.tolist(),
    )
    save_rows(output / "test_predictions.csv", [
        {**record, "prediction": int(predicted), "correct": int(predicted == label)}
        for record, label, predicted in zip(records, labels, predictions)
    ])
    (output / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Тест: {metrics['correct']}/{metrics['size']}, точность={metrics['accuracy']:.2%}, "
          f"macro F1={metrics['macro_f1']:.4f}", flush=True)


def train(path, output):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    train_x, train_y, val_x, val_y = training_split(path, rng)
    model = DigitCNN(rng)
    optimizer = Adam(model.params)
    history = []
    best_loss = float("inf")
    best_epoch = 0
    weights = output / "model.npz"

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(train_y))
        for batch in batches(len(order)):
            sample = order[batch]
            logits, cache = model.forward(train_x[sample])
            _, gradient = cross_entropy(logits, train_y[sample])
            optimizer.update(model.gradients(cache, gradient))

        train_scores, _ = evaluate(model, train_x, train_y)
        val_scores, val_predictions = evaluate(model, val_x, val_y)
        val_f1 = macro_f1(confusion(val_y, val_predictions))
        history.append({
            "epoch": epoch, "train_loss": train_scores["loss"],
            "val_loss": val_scores["loss"], "train_accuracy": train_scores["accuracy"],
            "val_accuracy": val_scores["accuracy"], "val_macro_f1": val_f1,
        })
        if val_scores["loss"] < best_loss:
            best_loss = val_scores["loss"]
            best_epoch = epoch
            np.savez_compressed(weights, **model.params)
        print(f"{epoch:2}/{EPOCHS}  train {train_scores['accuracy']:.2%}  "
              f"val {val_scores['accuracy']:.2%}  val loss {val_scores['loss']:.4f}", flush=True)

    save_rows(output / "history.csv", history)
    summary = {"train_size": len(train_y), "val_size": len(val_y),
               "best_epoch": best_epoch, "best_scores": history[best_epoch - 1],
               "numpy": np.__version__, "seed": SEED}
    (output / "train_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--train-csv", type=Path, required=True)
    fit.add_argument("--output", type=Path, default=OUTPUT)
    check = commands.add_parser("test")
    check.add_argument("--output", type=Path, default=OUTPUT)
    check.add_argument("--test-dir", type=Path, default=TEST_DIR)
    check.add_argument("--weights", type=Path,
                       help="По умолчанию model.npz из папки --output")
    predict = commands.add_parser("predict")
    predict.add_argument("image", type=Path)
    predict.add_argument("--weights", type=Path, default=OUTPUT / "model.npz")
    args = parser.parse_args()

    if args.command == "train":
        train(args.train_csv, args.output)
    elif args.command == "test":
        weights = args.weights or args.output / "model.npz"
        test_model(load_model(weights), args.output, args.test_dir)
    else:
        with Image.open(args.image) as source:
            image = source.convert("L")
            if image.size != (28, 28):
                parser.error("Expected a 28x28 image with a light digit on a dark background.")
            pixels = np.asarray(image, dtype="float32")[None] / 255
        logits, _ = load_model(args.weights).forward(pixels)
        print(int(logits[0].argmax()))


if __name__ == "__main__":
    main()
