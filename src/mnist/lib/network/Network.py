import math
from itertools import pairwise

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from mnist.lib.network.select import relu, softmax


class Network:
    def __init__(self, sizes: list[int], seed: int = 0) -> None:
        rng: Generator = np.random.default_rng(seed)
        self.sizes: list[int] = sizes
        self.weights: list[npt.NDArray[np.float64]] = []
        self.biases: list[npt.NDArray[np.float64]] = []

        for n_in, n_out in pairwise(self.sizes):
            stdev: float = math.sqrt(2 / n_in)
            self.weights.append(rng.normal(0.0, stdev, size=(n_in, n_out)))
            self.biases.append(np.zeros(n_out))

    def forward(
        self, X: npt.NDArray[np.float64]
    ) -> tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]]]:
        activations: list[npt.NDArray[np.float64]] = [X]
        zs: list[npt.NDArray[np.float64]] = []
        last: int = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z: npt.NDArray[np.float64] = activations[-1] @ w + b
            zs.append(z)
            activations.append(softmax(z) if i == last else relu(z))
        return activations, zs

    def predict(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        activations, _ = self.forward(x)
        return activations[-1]

    def backward(
        self,
        activations: list[npt.NDArray[np.float64]],
        zs: list[npt.NDArray[np.float64]],
        Y: npt.NDArray[np.float64],
    ) -> tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]]]:
        grads_w: list[npt.NDArray[np.float64]] = []
        grads_b: list[npt.NDArray[np.float64]] = []

        dz: npt.NDArray[np.float64] = (activations[-1] - Y) / len(Y)
        for i in reversed(range(len(self.weights))):
            grads_w.append(activations[i].T @ dz)
            grads_b.append(dz.sum(axis=0))
            if i > 0:
                da: npt.NDArray[np.float64] = dz @ self.weights[i].T
                dz = da * (zs[i - 1] > 0)

        grads_w.reverse()
        grads_b.reverse()
        return grads_w, grads_b

    def update(
        self,
        grads_w: list[npt.NDArray[np.float64]],
        grads_b: list[npt.NDArray[np.float64]],
        learing_rate: float,
    ) -> None:
        for w, b, dw, db in zip(self.weights, self.biases, grads_w, grads_b):
            w -= learing_rate * dw
            b -= learing_rate * db
