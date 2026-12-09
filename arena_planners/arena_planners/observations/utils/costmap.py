"""Costmap grid wrapper for clearance queries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# nav2 publishes its costmap as an OccupancyGrid rescaled to 0-100, where the
# inscribed (253) and lethal (254) costs land on 99 and 100. A robot centre at or
# above the inscribed cost is in collision by definition, which makes 99 the
# threshold regardless of the robot's footprint.
_BLOCKED = 99


@dataclass(frozen=True)
class CostmapGrid:
    """Occupancy costmap with world->cell lookup. Not wire-serialisable by design."""

    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float

    def is_clear(self, x: float, y: float) -> bool:
        """True if a robot centre at (x, y) is outside the inscribed region; unknown is unobserved, not blocked."""
        if self.resolution <= 0.0 or self.data.size == 0:
            return True
        col = int((x - self.origin_x) / self.resolution)
        row = int((y - self.origin_y) / self.resolution)
        if not (0 <= row < self.data.shape[0] and 0 <= col < self.data.shape[1]):
            return True
        return int(self.data[row, col]) < _BLOCKED

    def segment_is_clear(self, x0: float, y0: float, x1: float, y1: float, samples: int) -> bool:
        """Vectorized clearance check along a straight chord sampled with `np.linspace(0.0, 1.0, samples)`."""
        if self.resolution <= 0.0 or self.data.size == 0:
            return True
        t = np.linspace(0.0, 1.0, samples)
        xs = x0 + (x1 - x0) * t
        ys = y0 + (y1 - y0) * t
        cols = ((xs - self.origin_x) / self.resolution).astype(np.intp)
        rows = ((ys - self.origin_y) / self.resolution).astype(np.intp)
        h, w = self.data.shape
        in_bounds = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        if not np.any(in_bounds):
            return True
        return bool(np.all(self.data[rows[in_bounds], cols[in_bounds]] < _BLOCKED))
