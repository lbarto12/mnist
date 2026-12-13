import numpy as np
import numpy.typing as npt
import pygame

from mnist.lib.visualizer.constants import BACKGROUND, CELL_GAP, LABEL_HEIGHT, TEXT
from mnist.lib.visualizer.models import LayerLayout
from mnist.lib.visualizer.utils import layout_layers, shade


class Visualizer:
    def __init__(self, surface: pygame.Surface, sizes: list[int]) -> None:
        self._surface: pygame.Surface = surface
        self._layouts: list[LayerLayout] = layout_layers(
            sizes, surface.get_width(), surface.get_height()
        )
        self._font: pygame.font.Font = pygame.font.Font(None, 22)

    def draw(self, activations: list[npt.NDArray[np.float64]]) -> None:
        _ = self._surface.fill(BACKGROUND)
        last: int = len(self._layouts) - 1
        for index, (layout, values) in enumerate(zip(self._layouts, activations)):
            self._draw_layer(layout, values.reshape(-1), label_cells=index == last)

    def _draw_layer(
        self,
        layout: LayerLayout,
        values: npt.NDArray[np.float64],
        label_cells: bool,
    ) -> None:
        title = self._font.render(layout.title, True, TEXT)
        _ = self._surface.blit(title, (layout.left, layout.top))

        peak: float = float(values.max()) if values.size else 0.0
        scale: float = 1.0 / peak if peak > 0 else 0.0
        grid_top: int = layout.top + LABEL_HEIGHT
        size: int = layout.cell - CELL_GAP

        for i in range(layout.size):
            row, col = divmod(i, layout.cols)
            rect = pygame.Rect(
                layout.left + col * layout.cell,
                grid_top + row * layout.cell,
                size,
                size,
            )
            _ = pygame.draw.rect(self._surface, shade(values.item(i) * scale), rect)
            if label_cells:
                digit = self._font.render(str(i), True, TEXT)
                _ = self._surface.blit(digit, digit.get_rect(center=rect.center))
