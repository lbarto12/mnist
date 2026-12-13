import numpy as np
import numpy.typing as npt


def relu(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.maximum(z, 0)


def softmax(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted: npt.NDArray[np.float64] = z - z.max(axis=1, keepdims=True)
    exp: npt.NDArray[np.float64] = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
