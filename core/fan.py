"""
Fan definitions for the ITX thermal simulation.

Each fan is a rectangular region that drives airflow.
  - Intake fans bring ambient-temperature air into the case.
  - Exhaust fans pull internal air out of the case.

The fan's effect on the velocity field is modeled as a source (intake)
or sink (exhaust) term in the velocity-potential Poisson equation.
"""

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class Fan:
    name: str
    position: List[float]       # [x, y] bottom-left corner [m]
    size: List[float]           # [width_x, height_y] [m]
    direction: List[float]      # [dx, dy] airflow direction vector (will be normalized)
    mode: str                   # "intake" or "exhaust"
    speed_m_per_s: float        # characteristic air speed through the fan [m/s]
    enabled: bool = True
    max_cfm: float = 0.0       # free-air max CFM rating (0 = use speed_m_per_s)
    max_static_pressure_pa: float = 150.0  # max static pressure [Pa] for PQ curve

    @property
    def direction_normalized(self) -> np.ndarray:
        d = np.array(self.direction, dtype=float)
        mag = np.linalg.norm(d)
        return d / mag if mag > 0 else d

    @property
    def sign(self) -> float:
        """Positive for intake (source), negative for exhaust (sink)."""
        return 1.0 if self.mode == "intake" else -1.0
