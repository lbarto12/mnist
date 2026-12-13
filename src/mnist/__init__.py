from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from mnist.lib.load.Reader import Reader
from mnist.lib.network.check import check_gradients
from mnist.lib.network.Network import Network
from mnist.lib.parse.Images import Images
from mnist.lib.parse.Labels import Labels

DATA_DIR: Path = Path(__file__).parent / "local"


def show(image: npt.NDArray[np.uint8]) -> None:
    chars: str = ".:-=+*#%@"
    for row in cast(list[list[int]], image.tolist()):
        print("".join(chars[int(pixel) * len(chars) // 256] for pixel in row))


def main() -> None:

    images = Reader(str(DATA_DIR / "train-images-idx3-ubyte.gz")).result()
    labels = Reader(str(DATA_DIR / "train-labels-idx1-ubyte.gz")).result()

    X = Images(images).prepare()  # (60000, 784) floats, or however you've named it
    Y = Labels(labels).prepare()  # (60000, 10)

    net = Network([784, 128, 64, 10])
    check_gradients(net, X[:100], Y[:100])
