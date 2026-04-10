"""
Case geometry: dimensions, obstacles with resistance, cooler zones,
mesh panels, and multi-chamber support (partitions with configurable openings).

V5 — realistic restrictions:
  - MeshPanel: explicit intake/exhaust mesh boundary modeling with pressure loss
  - CoolerZone: airflow-dependent effectiveness and thermal saturation
  - LocalBlockage: geometric penalties for tight clearances
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Obstacle:
    name: str
    position: List[float]   # [x, y] bottom-left corner [m]
    size: List[float]        # [width_x, height_y] [m]
    material_type: str = "solid"
    resistance: float = 1.0  # 0.0 = fully open, 1.0 = fully solid, 0.3 = mesh/perforated
    porosity: Optional[float] = None  # if set, resistance = 1.0 - porosity


@dataclass
class MeshPanel:
    """Mesh / vent boundary panel with realistic airflow restriction.

    Models perforated metal, mesh filters, or ventilation grilles at case
    boundaries.  Pressure loss is computed as:

        ΔP = 0.5 * ρ * K * v² / porosity²

    where K = loss_coefficient (accounts for mesh geometry, thickness, etc.).
    This pressure loss feeds back into the fan P-Q model to reduce delivered
    airflow realistically.
    """
    name: str
    position: List[float]         # [x, y] bottom-left corner [m]
    size: List[float]             # [width_x, height_y] [m]
    panel_type: str = "mesh"      # "mesh", "perforated", "dust_filter", "grille"
    porosity: float = 0.5         # open area fraction (0-1)
    thickness: float = 0.001      # panel thickness [m]
    loss_coefficient: float = 4.0 # K factor for pressure loss
    effective_open_area: Optional[float] = None  # [m²] override, else computed from porosity * face area

    @property
    def resistance(self) -> float:
        """Map to Darcy resistance field value [0, 1]."""
        # porosity 1.0 → resistance ~0.05 (almost open)
        # porosity 0.3 → resistance ~0.65 (heavily restricted)
        base = 1.0 - self.porosity
        # Add extra penalty for thick panels and high-K meshes
        thickness_penalty = min(self.thickness / 0.003, 1.0) * 0.1
        k_penalty = min(self.loss_coefficient / 10.0, 1.0) * 0.15
        return min(base + thickness_penalty + k_penalty, 0.95)

    def pressure_drop_pa(self, velocity_m_s: float,
                         rho: float = 1.184) -> float:
        """Estimate static pressure drop across this panel [Pa]."""
        v_through = velocity_m_s / max(self.porosity, 0.05)
        return 0.5 * rho * self.loss_coefficient * v_through ** 2

    def get_effective_open_area(self, case_width: float) -> float:
        """Effective open area [m²] for airflow."""
        if self.effective_open_area is not None:
            return self.effective_open_area
        # Face area depends on panel orientation (use larger dimension)
        face = max(self.size[0], self.size[1]) * case_width
        return face * self.porosity


@dataclass
class CoolerZone:
    """Region with enhanced heat transfer (CPU heatsink, GPU cooler, etc.).

    V5 upgrades:
      - cooler_flow_resistance: Darcy resistance of fin array (0-1)
      - cooler_thermal_resistance_base: base R_th at reference airflow [K/W]
      - cooler_max_heat_rejection_w: max heat the cooler can reject [W]
        (beyond this, effective R_th increases — thermal saturation)
    """
    name: str
    position: List[float]
    size: List[float]
    fin_conductivity_multiplier: float = 15.0
    velocity_htc_coefficient: float = 25.0
    flow_resistance: float = 0.0  # airflow drag from fin array (0-1)
    # V5 cooler realism
    cooler_thermal_resistance_base: float = 0.0   # [K/W] base R_th at ~2 m/s airflow
    cooler_max_heat_rejection_w: float = 0.0       # [W] 0 = unlimited (legacy)
    cooler_reference_velocity: float = 2.0         # [m/s] reference airspeed for base R_th


@dataclass
class LocalBlockage:
    """Geometric penalty for tight clearances and local obstructions.

    Models regions where physical constraints (gaps, cables, shrouds)
    create additional flow restriction beyond what obstacles provide.
    """
    name: str
    position: List[float]      # [x, y]
    size: List[float]           # [width, height]
    blockage_type: str = "gap"  # "gap", "cable", "shroud", "edge"
    resistance_boost: float = 0.2  # additional resistance in [0, 1]


@dataclass
class PartitionOpening:
    """An opening (vent/slot) in a partition wall."""
    name: str
    offset: float       # distance along the partition from its start [m]
    length: float        # size of the opening [m]
    resistance: float = 0.0   # 0 = fully open, 0-1 = mesh/perforated


@dataclass
class Partition:
    """A wall separating two chambers, with optional openings."""
    name: str
    axis: str              # "x" (vertical wall at x=position) or "y" (horizontal wall at y=position)
    position: float        # coordinate along the axis [m]
    thickness: float = 0.003  # wall thickness [m]
    resistance: float = 1.0   # base wall resistance (1.0 = solid)
    openings: List[PartitionOpening] = field(default_factory=list)


@dataclass
class Chamber:
    """A named region of the case (e.g. CPU chamber, GPU chamber)."""
    name: str
    x_range: List[float]   # [x_min, x_max] [m]
    y_range: List[float]   # [y_min, y_max] [m]

    def cell_mask(self, grid) -> np.ndarray:
        """Boolean mask for cells inside this chamber."""
        i0, i1, j0, j1 = grid.rect_to_indices(
            self.x_range[0], self.y_range[0],
            self.x_range[1] - self.x_range[0],
            self.y_range[1] - self.y_range[0])
        mask = np.zeros((grid.ny, grid.nx), dtype=bool)
        mask[j0:j1, i0:i1] = True
        return mask


@dataclass
class CaseGeometry:
    length: float   # x-dimension [m]
    width: float    # depth into screen [m]
    height: float   # y-dimension [m]
    obstacles: List[Obstacle] = field(default_factory=list)
    partitions: List[Partition] = field(default_factory=list)
    chambers: List[Chamber] = field(default_factory=list)
    mesh_panels: List[MeshPanel] = field(default_factory=list)
    local_blockages: List[LocalBlockage] = field(default_factory=list)

    def build_solid_mask(self, grid) -> np.ndarray:
        """Boolean mask: True where fully solid (resistance >= 1.0)."""
        mask = np.zeros((grid.ny, grid.nx), dtype=bool)
        for obs in self.obstacles:
            if obs.resistance >= 1.0:
                i0, i1, j0, j1 = grid.rect_to_indices(*obs.position, *obs.size)
                mask[j0:j1, i0:i1] = True
        # Partitions as solid walls (openings carved out after)
        for part in self.partitions:
            self._apply_partition(grid, mask, part, solid_only=True)
        return mask

    def build_resistance_field(self, grid) -> np.ndarray:
        """Continuous resistance field [0, 1] for Darcy penalization."""
        R = np.zeros((grid.ny, grid.nx))
        for obs in self.obstacles:
            i0, i1, j0, j1 = grid.rect_to_indices(*obs.position, *obs.size)
            R[j0:j1, i0:i1] = np.maximum(R[j0:j1, i0:i1], obs.resistance)
        for part in self.partitions:
            self._apply_partition_resistance(grid, R, part)
        # Mesh panels add realistic restriction
        for mp in self.mesh_panels:
            i0, i1, j0, j1 = grid.rect_to_indices(*mp.position, *mp.size)
            R[j0:j1, i0:i1] = np.maximum(R[j0:j1, i0:i1], mp.resistance)
        # Local blockages add extra restriction in tight regions
        for lb in self.local_blockages:
            i0, i1, j0, j1 = grid.rect_to_indices(*lb.position, *lb.size)
            R[j0:j1, i0:i1] = np.minimum(
                R[j0:j1, i0:i1] + lb.resistance_boost, 0.95)
        return R

    def _apply_partition(self, grid, mask, part: Partition, solid_only=False):
        """Mark partition cells as solid, then carve openings."""
        if part.axis == "y":
            # Horizontal wall at y = part.position
            j0 = max(0, int(round((part.position - part.thickness / 2) / grid.dy)))
            j1 = min(grid.ny, int(round((part.position + part.thickness / 2) / grid.dy)) + 1)
            if j1 <= j0:
                j1 = j0 + 1
            if part.resistance >= 1.0 or solid_only:
                mask[j0:j1, :] = (part.resistance >= 1.0)
            # Carve openings
            for op in part.openings:
                oi0 = max(0, int(round(op.offset / grid.dx)))
                oi1 = min(grid.nx, int(round((op.offset + op.length) / grid.dx)))
                mask[j0:j1, oi0:oi1] = False
        else:  # axis == "x"
            i0 = max(0, int(round((part.position - part.thickness / 2) / grid.dx)))
            i1 = min(grid.nx, int(round((part.position + part.thickness / 2) / grid.dx)) + 1)
            if i1 <= i0:
                i1 = i0 + 1
            if part.resistance >= 1.0 or solid_only:
                mask[:, i0:i1] = (part.resistance >= 1.0)
            for op in part.openings:
                oj0 = max(0, int(round(op.offset / grid.dy)))
                oj1 = min(grid.ny, int(round((op.offset + op.length) / grid.dy)))
                mask[oj0:oj1, i0:i1] = False

    def _apply_partition_resistance(self, grid, R, part: Partition):
        """Set resistance for partition cells, with openings at reduced resistance."""
        if part.axis == "y":
            j0 = max(0, int(round((part.position - part.thickness / 2) / grid.dy)))
            j1 = min(grid.ny, int(round((part.position + part.thickness / 2) / grid.dy)) + 1)
            if j1 <= j0:
                j1 = j0 + 1
            R[j0:j1, :] = np.maximum(R[j0:j1, :], part.resistance)
            for op in part.openings:
                oi0 = max(0, int(round(op.offset / grid.dx)))
                oi1 = min(grid.nx, int(round((op.offset + op.length) / grid.dx)))
                R[j0:j1, oi0:oi1] = np.minimum(R[j0:j1, oi0:oi1], op.resistance)
        else:
            i0 = max(0, int(round((part.position - part.thickness / 2) / grid.dx)))
            i1 = min(grid.nx, int(round((part.position + part.thickness / 2) / grid.dx)) + 1)
            if i1 <= i0:
                i1 = i0 + 1
            R[:, i0:i1] = np.maximum(R[:, i0:i1], part.resistance)
            for op in part.openings:
                oj0 = max(0, int(round(op.offset / grid.dy)))
                oj1 = min(grid.ny, int(round((op.offset + op.length) / grid.dy)))
                R[oj0:oj1, i0:i1] = np.minimum(R[oj0:oj1, i0:i1], op.resistance)
