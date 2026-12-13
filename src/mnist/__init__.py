from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from mnist.lib.canvas.Canvas import Canvas
from mnist.lib.load.Reader import Reader
from mnist.lib.network.loss import accuracy
from mnist.lib.network.Network import Network
from mnist.lib.parse.Images import Images
from mnist.lib.parse.Labels import Labels
from mnist.lib.training.train import train
from mnist.lib.visualizer.constants import PANEL_WIDTH
from mnist.lib.visualizer.Visualizer import Visualizer

DATA_DIR: Path = Path(__file__).parent / "local"
WEIGHTS_PATH: Path = Path(__file__).parent / "local" / "weights.npz"


def show(image: npt.NDArray[np.uint8]) -> None:
    chars: str = ".:-=+*#%@"
    for row in cast(list[list[int]], image.tolist()):
        print("".join(chars[int(pixel) * len(chars) // 256] for pixel in row))


def main() -> None:
    # 1. Load the raw files
    train_images = Images(Reader(str(DATA_DIR / "train-images-idx3-ubyte.gz")).result())
    train_labels = Labels(Reader(str(DATA_DIR / "train-labels-idx1-ubyte.gz")).result())
    test_images = Images(Reader(str(DATA_DIR / "t10k-images-idx3-ubyte.gz")).result())
    test_labels = Labels(Reader(str(DATA_DIR / "t10k-labels-idx1-ubyte.gz")).result())

    # 2. Convert to network-ready arrays
    X_train = train_images.prepare()  # (60000, 784), floats 0–1
    Y_train = train_labels.prepare()  # (60000, 10)
    X_test = test_images.prepare()  # (10000, 784)
    Y_test = test_labels.prepare()  # (10000, 10)

    # 3. Build a fresh network and train it, or load existing
    net: Network
    if WEIGHTS_PATH.exists():
        net = Network.load(str(WEIGHTS_PATH))
        print("loaded saved weights")
    else:
        net = Network([784, 128, 64, 10])
        train(
            net,
            X_train,
            Y_train,
            X_test,
            Y_test,
            epochs=30,
            batch_size=64,
            learning_rate=0.1,
        )
        net.save(str(WEIGHTS_PATH))
        print("saved weights")

    print("test accuracy:", accuracy(net.predict(X_test), Y_test))

    # 4. Draw digits and classify them live
    with Canvas(side_width=PANEL_WIDTH) as canvas:
        visualizer = Visualizer(canvas.side_surface(), net.sizes)
        while canvas.update():
            activations, _ = net.forward(canvas.pixels())
            canvas.show_prediction(activations[-1])
            visualizer.draw(activations)
            canvas.present()
