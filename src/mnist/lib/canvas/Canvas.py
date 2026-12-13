import math
from types import TracebackType
from typing import Self

import numpy as np
import numpy.typing as npt
import pygame


class Canvas:
    def __init__(self, grid: int = 28, scale: int = 20, fps: int = 60) -> None:
        self.grid: int = grid
        self.scale: int = scale
        self.fps: int = fps
        self._pixels: npt.NDArray[np.float64] = np.zeros((grid, grid))
        self._last: tuple[float, float] | None = None
        self._probs: list[float] = [0.0] * 10

        _ = pygame.init()
        self._size: int = grid * scale
        self._panel: int = 90
        self._screen: pygame.Surface = pygame.display.set_mode(
            (self._size, self._size + self._panel)
        )
        pygame.display.set_caption("draw a digit   C = clear")
        self._font: pygame.font.Font = pygame.font.Font(None, 24)
        self._clock: pygame.time.Clock = pygame.time.Clock()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        pygame.quit()

    def update(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        if pygame.key.get_pressed()[pygame.K_c]:
            self._pixels[:] = 0.0

        if pygame.mouse.get_pressed()[0]:
            mx, my = pygame.mouse.get_pos()
            current = (my / self.scale, mx / self.scale)
            self._stroke(self._last if self._last is not None else current, current)
            self._last = current
        else:
            self._last = None

        self._draw()
        _ = self._clock.tick(self.fps)
        return True

    def pixels(self) -> npt.NDArray[np.float64]:
        return self._pixels.reshape(1, self.grid * self.grid).copy()

    def show_prediction(self, probs: npt.NDArray[np.float64]) -> None:
        self._probs = [probs.item(i) for i in range(10)]

    def _stroke(self, start: tuple[float, float], end: tuple[float, float]) -> None:
        steps = max(1, int(math.dist(start, end) * 3))
        for s in range(steps + 1):
            t = s / steps
            self._stamp(
                start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t
            )

    def _stamp(self, row: float, col: float) -> None:
        for r in range(int(row) - 1, int(row) + 2):
            for c in range(int(col) - 1, int(col) + 2):
                if 0 <= r < self.grid and 0 <= c < self.grid:
                    distance = math.hypot(r + 0.5 - row, c + 0.5 - col)
                    amount = max(0.0, 1.0 - distance / 1.5)
                    self._pixels[r, c] = min(1.0, self._pixels.item(r, c) + amount)

    def _draw(self) -> None:
        for r in range(self.grid):
            for c in range(self.grid):
                shade = int(255 * (1.0 - self._pixels.item(r, c)))
                rect = (c * self.scale, r * self.scale, self.scale, self.scale)
                _ = pygame.draw.rect(self._screen, (shade, shade, shade), rect)
        self._draw_panel()
        pygame.display.flip()

    def _draw_panel(self) -> None:
        top = self._size
        _ = self._screen.fill((30, 30, 30), (0, top, self._size, self._panel))
        guess = max(range(10), key=lambda d: self._probs[d])
        slot = self._size // 10
        bar_max = self._panel - 30

        for digit, p in enumerate(self._probs):
            x = digit * slot
            height = int(p * bar_max)
            colour = (80, 200, 120) if digit == guess else (110, 110, 110)
            bar = (x + 8, top + 5 + bar_max - height, slot - 16, height)
            _ = pygame.draw.rect(self._screen, colour, bar)
            label = self._font.render(str(digit), True, (230, 230, 230))
            _ = self._screen.blit(
                label, (x + slot // 2 - label.get_width() // 2, top + self._panel - 22)
            )
