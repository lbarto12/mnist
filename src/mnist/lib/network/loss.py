import numpy as np
import numpy.typing as npt


def cross_entropy(
    probs: npt.NDArray[np.float64], targets: npt.NDArray[np.float64]
) -> float:
    eps: float = 1e-12
    per_image: npt.NDArray[np.float64] = -np.sum(targets * np.log(probs + eps), axis=1)
    return float(np.mean(per_image))


def accuracy(probs: npt.NDArray[np.float64], targets: npt.NDArray[np.float64]) -> float:
    predicted: npt.NDArray[np.intp] = probs.argmax(axis=1)
    actual: npt.NDArray[np.intp] = targets.argmax(axis=1)
    correct: np.intp = np.count_nonzero(np.equal(predicted, actual))
    return int(correct) / len(probs)
