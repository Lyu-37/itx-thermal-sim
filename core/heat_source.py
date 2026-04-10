"""
Heat source definitions.

Each heat source occupies a rectangular region and generates a specified
thermal power [W]. The power is converted to a volumetric heat generation
rate [W/m^3] based on the source volume (area in 2D * case depth).

V4: Added cooler_thermal_resistance for die-to-air thermal resistance.
    T_die = T_air_local + power * cooler_thermal_resistance
"""

from dataclasses import dataclass
from typing import List


@dataclass
class HeatSource:
    name: str
    position: List[float]     # [x, y] bottom-left corner [m]
    size: List[float]         # [width_x, height_y] [m]
    power_watts: float        # total thermal power [W]
    cooler_thermal_resistance: float = 0.0   # die-to-air R_th [K/W]
    # 0 = bare (report air temp directly)
    # Typical values:
    #   CPU tower cooler:  0.10 - 0.25 K/W
    #   GPU cooler:        0.05 - 0.12 K/W
    #   VRM small heatsink: 0.3 - 0.8 K/W
    #   SSD (no cooler):   1.0 - 5.0 K/W
