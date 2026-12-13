import numpy as np
import numpy.typing as npt


class Labels:
    def __init__(self, labels: npt.NDArray[np.uint8]) -> None:
        self.labels: npt.NDArray[np.uint8] = labels

    def prepare(self, num_classes: int = 10) -> npt.NDArray[np.float64]:
        n: int = len(self.labels)
        out: npt.NDArray[np.float64] = np.zeros((n, num_classes))
        out[np.arange(n), self.labels] = 1.0
        return out
