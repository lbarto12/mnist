from dataclasses import dataclass


@dataclass(frozen=True)
class LayerLayout:
    title: str
    size: int
    cols: int
    cell: int
    left: int
    top: int
