import numpy as np
import numpy.typing as npt


class Images:
    def __init__(self, images: npt.NDArray[np.uint8]) -> None:
        self.images: npt.NDArray[np.uint8] = images

    def prepare(self) -> npt.NDArray[np.float64]:
        flat: npt.NDArray[np.uint8] = self.images.reshape(len(self.images), -1)
        return flat.astype(np.float64) / 255.0
