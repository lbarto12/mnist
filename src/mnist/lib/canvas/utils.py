import numpy as np
import numpy.typing as npt


def resize(
    image: npt.NDArray[np.float64], height: int, width: int
) -> npt.NDArray[np.float64]:
    shape: tuple[int, ...] = image.shape
    src_h: int = shape[0]
    src_w: int = shape[1]
    ys: npt.NDArray[np.float64] = np.clip(
        (np.arange(height) + 0.5) * src_h / height - 0.5, 0, src_h - 1
    )
    xs: npt.NDArray[np.float64] = np.clip(
        (np.arange(width) + 0.5) * src_w / width - 0.5, 0, src_w - 1
    )
    y0: npt.NDArray[np.intp] = np.floor(ys).astype(np.intp)
    x0: npt.NDArray[np.intp] = np.floor(xs).astype(np.intp)
    y1: npt.NDArray[np.intp] = np.minimum(y0 + 1, src_h - 1)
    x1: npt.NDArray[np.intp] = np.minimum(x0 + 1, src_w - 1)
    wy: npt.NDArray[np.float64] = (ys - y0)[:, None]
    wx: npt.NDArray[np.float64] = (xs - x0)[None, :]

    top: npt.NDArray[np.float64] = (
        image[np.ix_(y0, x0)] * (1 - wx) + image[np.ix_(y0, x1)] * wx
    )
    bottom: npt.NDArray[np.float64] = (
        image[np.ix_(y1, x0)] * (1 - wx) + image[np.ix_(y1, x1)] * wx
    )
    return top * (1 - wy) + bottom * wy
