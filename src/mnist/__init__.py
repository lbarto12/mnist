from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from mnist.lib.load.Reader import Reader
from mnist.lib.network.Network import Network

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
