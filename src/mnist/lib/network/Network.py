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

    def forward(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        a: npt.NDArray[np.float64] = X
        last: int = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z: npt.NDArray[np.float64] = a @ w + b
            a = softmax(z) if i == last else relu(z)
        return a
