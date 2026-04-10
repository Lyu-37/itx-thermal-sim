"""
Simulation orchestrator — steady-state and transient solvers.

V5 — realistic air-cooled SFF model with:
  - Mesh panel pressure loss
  - Fan P-Q derating
  - Cooler thermal saturation
  - Local blockage penalties
  - Benchmark calibration framework
  - Extended diagnostics
"""

import json
import time
import numpy as np
from scipy.sparse.linalg import splu

from .grid import Grid2D
from .geometry import (CaseGeometry, Obstacle, CoolerZone, Partition,
                       PartitionOpening, Chamber, MeshPanel, LocalBlockage)
from .fan import Fan
from .heat_source import HeatSource
from .physics import (build_resistance_field, build_velocity_field,
                      build_conductivity_field, build_temperature_system,
                      solve_temperature, apply_cooler_zone_resistance,
                      compute_cooler_diagnostics,
                      apply_cooler_saturation_to_sources,
                      compute_mesh_panel_diagnostics,
                      identify_hotspot_region)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_from_config(cfg: dict):
    """Construct simulation objects from a config dict.

    Returns (grid, geometry, fans, heat_sources, cooler_zones, env)
    """
    case = cfg["case"]
    gcfg = cfg["grid"]
    grid = Grid2D(nx=gcfg["nx"], ny=gcfg["ny"],
                  lx=case["length"], ly=case["height"])

    obstacles = []
    for o in cfg.get("obstacles", []):
        porosity = o.get("porosity", None)
        resistance = o.get("resistance", 1.0)
        if porosity is not None:
            resistance = 1.0 - porosity
        obstacles.append(Obstacle(
            name=o["name"], position=o["position"], size=o["size"],
            material_type=o.get("material_type", "solid"),
            resistance=resistance, porosity=porosity,
        ))
    partitions = []
    for p in cfg.get("partitions", []):
        openings = []
        for op in p.get("openings", []):
            openings.append(PartitionOpening(
                name=op.get("name", "opening"),
                offset=op["offset"], length=op["length"],
                resistance=op.get("resistance", 0.0)))
        partitions.append(Partition(
            name=p["name"], axis=p["axis"], position=p["position"],
            thickness=p.get("thickness", 0.003),
            resistance=p.get("resistance", 1.0),
            openings=openings))

    chambers = []
    for ch in cfg.get("chambers", []):
        chambers.append(Chamber(
            name=ch["name"], x_range=ch["x_range"], y_range=ch["y_range"]))

    fans = [Fan(name=f["name"], position=f["position"], size=f["size"],
                direction=f["direction"], mode=f["mode"],
                speed_m_per_s=f["speed_m_per_s"],
                enabled=f.get("enabled", True),
                max_cfm=f.get("max_cfm", 0.0),
                max_static_pressure_pa=f.get("max_static_pressure_pa", 150.0))
            for f in cfg.get("fans", [])]

    heat_sources = [HeatSource(name=h["name"], position=h["position"],
                               size=h["size"], power_watts=h["power_watts"],
                               cooler_thermal_resistance=h.get("cooler_thermal_resistance", 0.0))
                    for h in cfg.get("heat_sources", [])]

    cooler_zones = [CoolerZone(
        name=c["name"], position=c["position"], size=c["size"],
        fin_conductivity_multiplier=c.get("fin_conductivity_multiplier", 15.0),
        velocity_htc_coefficient=c.get("velocity_htc_coefficient", 25.0),
        flow_resistance=c.get("flow_resistance", 0.0),
        cooler_thermal_resistance_base=c.get("cooler_thermal_resistance_base", 0.0),
        cooler_max_heat_rejection_w=c.get("cooler_max_heat_rejection_w", 0.0),
        cooler_reference_velocity=c.get("cooler_reference_velocity", 2.0),
    ) for c in cfg.get("cooler_zones", [])]

    # Mesh panels (V5)
    mesh_panels = []
    for mp in cfg.get("mesh_panels", []):
        mesh_panels.append(MeshPanel(
            name=mp["name"], position=mp["position"], size=mp["size"],
            panel_type=mp.get("panel_type", "mesh"),
            porosity=mp.get("porosity", 0.5),
            thickness=mp.get("thickness", 0.001),
            loss_coefficient=mp.get("loss_coefficient", 4.0),
            effective_open_area=mp.get("effective_open_area", None),
        ))

    # Local blockages (V5)
    local_blockages = []
    for lb in cfg.get("local_blockages", []):
        local_blockages.append(LocalBlockage(
            name=lb["name"], position=lb["position"], size=lb["size"],
            blockage_type=lb.get("blockage_type", "gap"),
            resistance_boost=lb.get("resistance_boost", 0.2),
        ))

    geometry = CaseGeometry(length=case["length"], width=case["width"],
                            height=case["height"], obstacles=obstacles,
                            partitions=partitions, chambers=chambers,
                            mesh_panels=mesh_panels,
                            local_blockages=local_blockages)

    env = cfg.get("environment", {
        "ambient_temperature": 25.0, "air_density": 1.184,
        "air_specific_heat": 1005.0, "air_thermal_conductivity": 0.026,
        "effective_diffusivity_multiplier": 8.0,
    })

    return grid, geometry, fans, heat_sources, cooler_zones, env


# ---------------------------------------------------------------------------
#  Steady-state solver
# ---------------------------------------------------------------------------

def run_simulation(cfg: dict, quiet: bool = False) -> dict:
    """Run a steady-state thermal simulation (V5)."""
    grid, geometry, fans, heat_sources, cooler_zones, env = build_from_config(cfg)
    solid_mask = geometry.build_solid_mask(grid)
    resistance = geometry.build_resistance_field(grid)
    apply_cooler_zone_resistance(grid, resistance, cooler_zones)

    t0 = time.time()
    if not quiet:
        print(f"  Grid: {grid.nx} x {grid.ny} = {grid.n_cells} cells")
        active_fans = [f for f in fans if f.enabled]
        n_mesh = len(geometry.mesh_panels)
        n_block = len(geometry.local_blockages)
        print(f"  Active fans: {len(active_fans)}, Heat sources: {len(heat_sources)}")
        if n_mesh > 0:
            print(f"  Mesh panels: {n_mesh}")
        if n_block > 0:
            print(f"  Local blockages: {n_block}")

    # Velocity (with P-Q derating through mesh panels)
    if not quiet:
        print("  [1/3] Building velocity field (P-Q model) ...")
    u, v, pq_diag = build_velocity_field(
        grid, solid_mask, fans, resistance,
        case_width=geometry.width, mesh_panels=geometry.mesh_panels)
    speed = np.sqrt(u**2 + v**2)

    # Conductivity
    k_eff = build_conductivity_field(grid, env, cooler_zones, speed)

    # Temperature
    if not quiet:
        print("  [2/3] Solving temperature field ...")
    A, b, _, _ = build_temperature_system(
        grid, solid_mask, fans, heat_sources,
        u, v, env, geometry.width, k_eff)
    T = solve_temperature(A, b, grid.ny, grid.nx)

    # Cooler diagnostics and thermal saturation (V5)
    if not quiet:
        print("  [3/3] Computing cooler diagnostics ...")
    cooler_diag = compute_cooler_diagnostics(
        grid, cooler_zones, heat_sources, speed, T, env)
    original_Rth = apply_cooler_saturation_to_sources(
        heat_sources, cooler_zones, cooler_diag, grid)

    # Mesh panel diagnostics
    mesh_diag = compute_mesh_panel_diagnostics(
        grid, geometry.mesh_panels, u, v, env)

    # Hotspot region labeling
    hx, hy, hotspot_label = identify_hotspot_region(
        grid, T, solid_mask, heat_sources, cooler_zones,
        geometry.obstacles)

    elapsed = time.time() - t0
    if not quiet:
        print(f"  Done in {elapsed:.2f} s")

    calibration = cfg.get("calibration", None)
    benchmark = cfg.get("benchmark", None)

    return dict(grid=grid, geometry=geometry, fans=fans,
                heat_sources=heat_sources, cooler_zones=cooler_zones,
                env=env, solid_mask=solid_mask, u=u, v=v, T=T,
                k_eff=k_eff, elapsed_s=elapsed,
                calibration=calibration, benchmark=benchmark,
                pq_diagnostics=pq_diag,
                cooler_diagnostics=cooler_diag,
                mesh_diagnostics=mesh_diag,
                hotspot_label=hotspot_label,
                original_Rth=original_Rth)


# ---------------------------------------------------------------------------
#  Transient solver
# ---------------------------------------------------------------------------

def run_transient(cfg: dict, quiet: bool = False) -> dict:
    """Run a transient simulation from ambient to (near) steady-state (V5).

    Returns the same dict as run_simulation plus:
        frames : list of (time, T_2d_copy) tuples
        history: dict of lists — time, T_max, per-source temps
    """
    grid, geometry, fans, heat_sources, cooler_zones, env = build_from_config(cfg)
    solid_mask = geometry.build_solid_mask(grid)
    resistance = geometry.build_resistance_field(grid)
    apply_cooler_zone_resistance(grid, resistance, cooler_zones)

    trans = cfg.get("transient", {})
    total_time = trans.get("total_time", 60.0)
    dt         = trans.get("dt", 0.5)
    save_every = trans.get("save_every_n_steps", 4)

    n_steps = int(np.ceil(total_time / dt))
    T_amb = env["ambient_temperature"]

    t0 = time.time()
    if not quiet:
        print(f"  Grid: {grid.nx}x{grid.ny}, dt={dt} s, {n_steps} steps, "
              f"total {total_time} s")

    # Velocity (constant in time, with P-Q model)
    if not quiet:
        print("  [1/3] Building velocity field (P-Q model) ...")
    u, v, pq_diag = build_velocity_field(
        grid, solid_mask, fans, resistance,
        case_width=geometry.width, mesh_panels=geometry.mesh_panels)
    speed = np.sqrt(u**2 + v**2)

    # Conductivity
    k_eff = build_conductivity_field(grid, env, cooler_zones, speed)

    # Build matrix (constant — only RHS changes per step via T_old)
    if not quiet:
        print("  [2/3] Factorising matrix ...")
    T = np.full((grid.ny, grid.nx), T_amb)

    A, _, active, rho_cp_dt = build_temperature_system(
        grid, solid_mask, fans, heat_sources,
        u, v, env, geometry.width, k_eff,
        dt=dt, T_old=T)

    # Pre-compute constant part of RHS (heat sources + boundary T_amb)
    # b = b_const + rho_cp_dt * T_old  for active cells
    _, b_const, _, _ = build_temperature_system(
        grid, solid_mask, fans, heat_sources,
        u, v, env, geometry.width, k_eff,
        dt=dt, T_old=np.full_like(T, 0.0))  # zero T_old -> b_const only has Q + BCs

    lu = splu(A.tocsc())

    # Prepare history storage
    frames = [(0.0, T.copy())]
    history = {"time": [0.0], "T_max": [T_amb]}
    for hs in heat_sources:
        history[hs.name] = [T_amb]

    # Time-stepping
    if not quiet:
        print(f"  [3/3] Time-stepping ({n_steps} steps) ...")
    for step in range(1, n_steps + 1):
        t_now = step * dt

        # Update RHS
        b = b_const.copy()
        b[active] += rho_cp_dt * T.ravel()[active]

        T_flat = lu.solve(b)
        T = T_flat.reshape((grid.ny, grid.nx))

        # Record history
        if step % save_every == 0 or step == n_steps:
            frames.append((t_now, T.copy()))
            history["time"].append(t_now)
            history["T_max"].append(float(np.max(T[~solid_mask])))
            for hs in heat_sources:
                i0, i1, j0, j1 = grid.rect_to_indices(*hs.position, *hs.size)
                region = T[j0:j1, i0:i1]
                history[hs.name].append(float(np.mean(region)) if region.size else T_amb)

    elapsed = time.time() - t0
    if not quiet:
        print(f"  Done in {elapsed:.2f} s  ({n_steps} steps)")

    # V5 post-transient diagnostics (on final T field)
    cooler_diag = compute_cooler_diagnostics(
        grid, cooler_zones, heat_sources, speed, T, env)
    original_Rth = apply_cooler_saturation_to_sources(
        heat_sources, cooler_zones, cooler_diag, grid)
    mesh_diag = compute_mesh_panel_diagnostics(
        grid, geometry.mesh_panels, u, v, env)
    hx, hy, hotspot_label = identify_hotspot_region(
        grid, T, solid_mask, heat_sources, cooler_zones,
        geometry.obstacles)

    return dict(grid=grid, geometry=geometry, fans=fans,
                heat_sources=heat_sources, cooler_zones=cooler_zones,
                env=env, solid_mask=solid_mask, u=u, v=v, T=T,
                k_eff=k_eff, elapsed_s=elapsed,
                frames=frames, history=history,
                calibration=cfg.get("calibration", None),
                benchmark=cfg.get("benchmark", None),
                pq_diagnostics=pq_diag,
                cooler_diagnostics=cooler_diag,
                mesh_diagnostics=mesh_diag,
                hotspot_label=hotspot_label,
                original_Rth=original_Rth)
