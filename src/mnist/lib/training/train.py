import time

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from mnist.lib.network.loss import accuracy, cross_entropy
from mnist.lib.network.Network import Network


def train(
    net: Network,
    X_train: npt.NDArray[np.float64],
    Y_train: npt.NDArray[np.float64],
    X_test: npt.NDArray[np.float64],
    Y_test: npt.NDArray[np.float64],
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.1,
    seed: int = 0,
) -> None:
    rng: Generator = np.random.default_rng(seed)
    n: int = len(X_train)

    for epoch in range(1, epochs + 1):
        start_time: float = time.perf_counter()
        order: npt.NDArray[np.int64] = rng.permutation(n)

        for start in range(0, n, batch_size):
            batch: npt.NDArray[np.int64] = order[start : start + batch_size]
            Xb: npt.NDArray[np.float64] = X_train[batch]
            Yb: npt.NDArray[np.float64] = Y_train[batch]
            activations, zs = net.forward(Xb)
            grads_w, grads_b = net.backward(activations, zs, Yb)
            net.update(grads_w, grads_b, learning_rate)

        train_loss: float = cross_entropy(net.predict(X_train), Y_train)
        test_probs: npt.NDArray[np.float64] = net.predict(X_test)
        test_loss: float = cross_entropy(test_probs, Y_test)
        text_acc: float = accuracy(test_probs, Y_test)
        seconds: float = time.perf_counter() - start_time

        print(
            f"epoch {epoch:2d}  train loss {train_loss:.4f}   test loss {test_loss:.4f}   "
            + f"test accuracy {text_acc:.4f} ({seconds:.1f}s)"
        )
