import math

from mnist.lib.visualizer.constants import (
    CELL_OFF,
    CELL_ON,
    LABEL_HEIGHT,
    MAX_CELL,
    PADDING,
)
from mnist.lib.visualizer.models import LayerLayout


def layer_title(index: int, count: int, size: int) -> str:
    if index == 0:
        return f"input ({size})"
    if index == count - 1:
        return f"output ({size})"
    return f"hidden {index} ({size})"


def layout_layers(sizes: list[int], width: int, height: int) -> list[LayerLayout]:
    block_height: int = (height - PADDING) // len(sizes)
    usable_width: int = width - 2 * PADDING
    layouts: list[LayerLayout] = []

    for index, size in enumerate(sizes):
        is_output: bool = index == len(sizes) - 1
        cols: int = size if is_output else math.ceil(math.sqrt(size))
        rows: int = math.ceil(size / cols)
        grid_height: int = block_height - LABEL_HEIGHT - PADDING
        cell: int = max(2, min(MAX_CELL, usable_width // cols, grid_height // rows))
        layouts.append(
            LayerLayout(
                title=layer_title(index, len(sizes), size),
                size=size,
                cols=cols,
                cell=cell,
                left=(width - cols * cell) // 2,
                top=PADDING + index * block_height,
            )
        )
    return layouts


def shade(level: float) -> tuple[int, int, int]:
    t: float = min(1.0, max(0.0, level))
    return (
        round(CELL_OFF[0] + (CELL_ON[0] - CELL_OFF[0]) * t),
        round(CELL_OFF[1] + (CELL_ON[1] - CELL_OFF[1]) * t),
        round(CELL_OFF[2] + (CELL_ON[2] - CELL_OFF[2]) * t),
    )
