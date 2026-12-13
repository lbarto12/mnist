import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from mnist.lib.network.loss import cross_entropy
from mnist.lib.network.Network import Network


def check_gradients(
    net: Network,
    Xb: npt.NDArray[np.float64],
    Yb: npt.NDArray[np.float64],
    checks_per_layer: int = 3,
    h: float = 1e-5,
) -> None:
    activations, zs = net.forward(Xb)
    grads_w, grads_b = net.backward(activations, zs, Yb)
    rng: Generator = np.random.default_rng(1)

    for layer in range(len(net.weights)):
        pairs: tuple[
            tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], str],
            tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], str],
        ] = (
            (net.weights[layer], grads_w[layer], "W"),
            (net.biases[layer], grads_b[layer], "b"),
        )
        for params, grads, name in pairs:
            shape: tuple[int, ...] = params.shape
            for _ in range(checks_per_layer):
                idx: tuple[int, ...] = tuple(int(rng.integers(size)) for size in shape)
                original: float = params.item(idx)

                params[idx] = original + h
                loss_plus: float = cross_entropy(net.predict(Xb), Yb)
                params[idx] = original - h
                loss_minus: float = cross_entropy(net.predict(Xb), Yb)
                params[idx] = original

                numeric: float = (loss_plus - loss_minus) / (2 * h)
                analytic: float = grads.item(idx)
                rel: float = abs(numeric - analytic) / max(
                    abs(numeric), abs(analytic), 1e-12
                )
                print(
                    f"layer {layer} {name}{idx}: numeric {numeric:+.6e}  backprop {analytic:+.6e}  rel err {rel:.1e}"
                )
