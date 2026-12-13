import numpy as np
import numpy.typing as npt

from mnist.lib.canvas.utils import resize

DIGIT_BOX: int = 20


def to_mnist(image: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    rows: npt.NDArray[np.intp] = np.flatnonzero(image.any(axis=1))
    cols: npt.NDArray[np.intp] = np.flatnonzero(image.any(axis=0))
    if rows.size == 0:
        return image.copy()

    crop: npt.NDArray[np.float64] = image[
        rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1
    ]
    crop_shape: tuple[int, ...] = crop.shape
    crop_h: int = crop_shape[0]
    crop_w: int = crop_shape[1]
    scale: float = DIGIT_BOX / max(crop_h, crop_w)
    height: int = max(1, round(crop_h * scale))
    width: int = max(1, round(crop_w * scale))
    digit: npt.NDArray[np.float64] = resize(crop, height, width)

    grid_shape: tuple[int, ...] = image.shape
    grid_h: int = grid_shape[0]
    grid_w: int = grid_shape[1]
    total: float = float(digit.sum())
    centre_row: float = float((digit.sum(axis=1) * np.arange(height)).sum()) / total
    centre_col: float = float((digit.sum(axis=0) * np.arange(width)).sum()) / total
    top: int = int(np.clip(round(grid_h / 2 - centre_row), 0, grid_h - height))
    left: int = int(np.clip(round(grid_w / 2 - centre_col), 0, grid_w - width))

    out: npt.NDArray[np.float64] = np.zeros_like(image)
    out[top : top + height, left : left + width] = digit
    return out
