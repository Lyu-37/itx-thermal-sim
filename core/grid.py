"""
2D uniform grid for the ITX thermal simulation.

The grid represents a side-view cross-section of the case:
  x-axis: front-to-back (length direction)
  y-axis: bottom-to-top (height direction)
  depth:  case width (into the screen), used for 3D volume calculations

Cell indexing: T[j, i] where j is the y-index (row) and i is the x-index (column).
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class Grid2D:
    nx: int      # number of cells in x (length) direction
    ny: int      # number of cells in y (height) direction
    lx: float    # domain length in x [m]
    ly: float    # domain length in y [m]

    def __post_init__(self):
        self.dx = self.lx / self.nx
        self.dy = self.ly / self.ny
        # Cell-center coordinates
        self.x = np.linspace(self.dx / 2, self.lx - self.dx / 2, self.nx)
        self.y = np.linspace(self.dy / 2, self.ly - self.dy / 2, self.ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    def rect_to_indices(self, x_start: float, y_start: float,
                        x_size: float, y_size: float):
        """Convert a physical rectangle [x_start, x_start+x_size] x [y_start, y_start+y_size]
        to grid index ranges (i_start, i_end, j_start, j_end).

        Returns half-open ranges suitable for array slicing: arr[j_start:j_end, i_start:i_end].
        """
        i_start = max(0, int(round(x_start / self.dx)))
        i_end   = min(self.nx, int(round((x_start + x_size) / self.dx)))
        j_start = max(0, int(round(y_start / self.dy)))
        j_end   = min(self.ny, int(round((y_start + y_size) / self.dy)))
        # Ensure at least one cell
        if i_end <= i_start:
            i_end = min(self.nx, i_start + 1)
        if j_end <= j_start:
            j_end = min(self.ny, j_start + 1)
        return i_start, i_end, j_start, j_end

    def linear_index(self, j: int, i: int) -> int:
        """Convert 2D index (j, i) to a flat linear index."""
        return j * self.nx + i
