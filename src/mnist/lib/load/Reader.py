import gzip
import struct

import numpy as np
import numpy.typing as npt


class Reader:
    def __init__(self, path: str) -> None:
        with gzip.open(path, "rb") as file:
            _, _, dtype, ndim = file.read(4)
            dims: tuple[int, ...] = struct.unpack(">" + "I" * ndim, file.read(4 * ndim))
            raw: bytes = file.read()

        if dtype != 8:
            raise ValueError(f"expected unsigned bytes (code 8), but got {dtype}")

        self.dtype: int = dtype
        self.dims: tuple[int, ...] = dims
        self.data: npt.NDArray[np.uint8] = np.frombuffer(raw, dtype=np.uint8).reshape(
            self.dims
        )

    def result(self) -> npt.NDArray[np.uint8]:
        return self.data
