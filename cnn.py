import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class DigitCNN:
    def __init__(self, rng):
        filters = 16
        features = 6 * 6 * filters
        self.params = {
            "kernel": (rng.standard_normal((9, filters)) * np.sqrt(2 / 9)).astype("float32"),
            "conv_bias": np.zeros(filters, dtype="float32"),
            "weight": (rng.standard_normal((features, 10)) / np.sqrt(features)).astype("float32"),
            "bias": np.zeros(10, dtype="float32"),
        }

    def forward(self, images):
        # Average 2x2 pixel blocks: 28x28 -> 14x14.
        small = images.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
        patches = sliding_window_view(small, (3, 3), axis=(1, 2))
        patches = np.ascontiguousarray(patches.reshape(-1, 9))
        activation = patches @ self.params["kernel"] + self.params["conv_bias"]
        relu = np.maximum(activation, 0).reshape(len(images), 6, 2, 6, 2, 16)
        pooled = relu.mean(axis=(2, 4)).reshape(len(images), -1)
        logits = pooled @ self.params["weight"] + self.params["bias"]
        return logits, (patches, activation, pooled)

    def gradients(self, cache, d_logits):
        patches, activation, pooled = cache
        d_pool = (d_logits @ self.params["weight"].T).reshape(-1, 6, 6, 16)
        d_relu = d_pool.repeat(2, axis=1).repeat(2, axis=2).reshape(-1, 16) / 4
        d_conv = d_relu * (activation > 0)
        return {
            "kernel": patches.T @ d_conv,
            "conv_bias": d_conv.sum(axis=0),
            "weight": pooled.T @ d_logits,
            "bias": d_logits.sum(axis=0),
        }


def cross_entropy(logits, labels):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    denominator = exp.sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    loss = (np.log(denominator[:, 0]) - shifted[rows, labels]).mean()
    d_logits = exp / denominator
    d_logits[rows, labels] -= 1
    return float(loss), d_logits / len(labels)


class Adam:
    def __init__(self, params, learning_rate=0.003):
        self.params = params
        self.learning_rate = learning_rate
        self.first = {key: np.zeros_like(value) for key, value in params.items()}
        self.second = {key: np.zeros_like(value) for key, value in params.items()}
        self.step = 0

    def update(self, gradients):
        self.step += 1
        for key, gradient in gradients.items():
            self.first[key] *= 0.9
            self.first[key] += 0.1 * gradient
            self.second[key] *= 0.999
            self.second[key] += 0.001 * gradient**2
            mean = self.first[key] / (1 - 0.9**self.step)
            variance = self.second[key] / (1 - 0.999**self.step)
            self.params[key] -= self.learning_rate * mean / (np.sqrt(variance) + 1e-8)
