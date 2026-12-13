from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from mnist.lib.load.Reader import Reader
from mnist.lib.network.Network import Network
from mnist.lib.network.loss import cross_entropy
from mnist.lib.parse.Images import Images
from mnist.lib.parse.Labels import Labels

DATA_DIR: Path = Path(__file__).parent / "local"


def show(image: npt.NDArray[np.uint8]) -> None:
    chars: str = ".:-=+*#%@"
    for row in cast(list[list[int]], image.tolist()):
        print("".join(chars[int(pixel) * len(chars) // 256] for pixel in row))


def main() -> None:

    images: npt.NDArray[np.uint8] = Reader(
        str(DATA_DIR / "train-images-idx3-ubyte.gz")
    ).result()
    labels: npt.NDArray[np.uint8] = Reader(
        str(DATA_DIR / "train-labels-idx1-ubyte.gz")
    ).result()

    net: Network = Network([784, 128, 64, 10])
    for i, (w, b) in enumerate(zip(net.weights, net.biases)):
        print(f"layer {i}: W {w.shape}, b {b.shape}, W std {w.std():.4f}")

    total = sum(w.size + b.size for w, b in zip(net.weights, net.biases))
    print("total parameters:", total)

    X = Images(images).prepare()  # however you've named it

    probs = net.forward(X[:5])

    predictions = net.predict(X).argmax(axis=1)
    print("accuracy:", (predictions == labels.data).mean())

    # 1. A tiny case you can work out by hand
    p = np.array([[0.7, 0.2, 0.1]])
    t = np.array([[1.0, 0.0, 0.0]])
    print(cross_entropy(p, t))  # -log(0.7) ≈ 0.3567

    # 2. The untrained network on the full training set
    Y = Labels(labels).prepare()
    print(cross_entropy(net.predict(X), Y))  # around 2.3

    Xb, Yb = X[:100], Y[:100]  # a small batch is plenty for checking

    activations, zs = net.forward(Xb)
    dz = (activations[-1] - Yb) / len(Yb)
    dW = activations[-2].T @ dz
    db = dz.sum(axis=0)
    print(dW.shape, db.shape)  # (64, 10) (10,)

    # Numerical check on one weight: nudge it both ways and measure the loss directly
    h = 1e-5
    w = net.weights[-1]
    original = float(w[0, 0])

    w[0, 0] = original + h
    loss_plus = cross_entropy(net.predict(Xb), Yb)
    w[0, 0] = original - h
    loss_minus = cross_entropy(net.predict(Xb), Yb)
    w[0, 0] = original  # put it back

    numeric = (loss_plus - loss_minus) / (2 * h)
    print("numeric:", numeric)
    print("backprop:", dW[0, 0])
