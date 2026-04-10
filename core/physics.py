"""
Core physics — velocity and temperature field construction.

V5 — realistic air-cooled SFF model:
  - Energy-conservative convection-diffusion
  - Proper boundary conditions (Robin walls, zero-gradient exhaust)
  - Sealed-case mass balance with exhaust-limited throughput
  - Jet blending with speed-gated weights
  - Energy balance diagnostics
  - Peclet number diagnostics
  - Mesh panel pressure loss → fan P-Q derating
  - Fan P-Q curve: delivered flow = f(downstream pressure)
  - Cooler airflow-dependent effectiveness + thermal saturation
  - Local blockage geometric penalties

Velocity field (two-stage):
  Stage 1: Darcy-penalized potential flow  ∇²φ - β·φ = S
  Stage 2: Directional fan jets blended with potential flow

Temperature field:
  Steady-state or implicit-Euler transient convection-diffusion.
  Upwind convection, central diffusion, spatially varying k_eff.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .grid import Grid2D

_BETA_MAX = 1.0e4   # Darcy penalty for solid cells


# ---------------------------------------------------------------------------
#  Resistance field
# ---------------------------------------------------------------------------

def build_resistance_field(grid, obstacles):
    R = np.zeros((grid.ny, grid.nx))
    for obs in obstacles:
        i0, i1, j0, j1 = grid.rect_to_indices(*obs.position, *obs.size)
        R[j0:j1, i0:i1] = np.maximum(R[j0:j1, i0:i1], obs.resistance)
    return R


def apply_cooler_zone_resistance(grid, R, cooler_zones):
    """Apply flow resistance from cooler fin arrays to the resistance field."""
    for cz in cooler_zones:
        if cz.flow_resistance > 0:
            i0, i1, j0, j1 = grid.rect_to_indices(*cz.position, *cz.size)
            R[j0:j1, i0:i1] = np.maximum(R[j0:j1, i0:i1], cz.flow_resistance)


# ---------------------------------------------------------------------------
#  Fan jet model (vectorised)
# ---------------------------------------------------------------------------

def _fan_jet_field(grid, fan, effective_speed=None):
    """Directional jet: exponential axial decay + Gaussian lateral profile."""
    if not fan.enabled:
        z = np.zeros((grid.ny, grid.nx))
        return z, z.copy()
    spd = effective_speed if effective_speed is not None else fan.speed_m_per_s

    d = fan.direction_normalized
    cx = fan.position[0] + fan.size[0] / 2
    cy = fan.position[1] + fan.size[1] / 2

    perp_size = abs(d[1]) * fan.size[0] + abs(d[0]) * fan.size[1]
    perp_size = max(perp_size, grid.dx)
    decay_length = 3.5 * perp_size
    spread_tan = 0.36

    dx_p = grid.X - cx
    dy_p = grid.Y - cy
    along = dx_p * d[0] + dy_p * d[1]
    perp = np.abs(dx_p * (-d[1]) + dy_p * d[0])

    half_w = perp_size / 2 + np.maximum(along, 0) * spread_tan
    axial = np.exp(-np.maximum(along, 0) / decay_length)
    lateral = np.exp(-0.5 * (perp / np.maximum(half_w * 0.5, 1e-8))**2)
    mask = along > -perp_size * 0.5

    v_mag = spd * axial * lateral * np.where(mask, 1.0, 0.0)
    return v_mag * d[0], v_mag * d[1]


# ---------------------------------------------------------------------------
#  Velocity field
# ---------------------------------------------------------------------------

def _estimate_system_pressure_drop(grid, fan, resistance, mesh_panels,
                                    free_speed, case_width, rho=1.184):
    """Estimate total downstream static pressure drop [Pa] for a fan.

    Combines:
      1. Resistance-field based obstruction pressure (Darcy-like)
      2. Mesh panel pressure drops along the airflow path
    """
    d = fan.direction_normalized
    perp_width = abs(d[1]) * fan.size[0] + abs(d[0]) * fan.size[1]
    i0, i1, j0, j1 = grid.rect_to_indices(*fan.position, *fan.size)
    sample_depth = max(int(4.0 * perp_width / grid.dx), 4)

    # Sample downstream resistance
    if abs(d[0]) > abs(d[1]):  # horizontal fan
        if d[0] > 0:
            si = min(i1, grid.nx)
            ei = min(si + sample_depth, grid.nx)
        else:
            ei = max(i0, 0)
            si = max(ei - sample_depth, 0)
        region = resistance[j0:j1, si:ei]
    else:  # vertical fan
        if d[1] > 0:
            sj = min(j1, grid.ny)
            ej = min(sj + sample_depth, grid.ny)
        else:
            ej = max(j0, 0)
            sj = max(ej - sample_depth, 0)
        region = resistance[sj:ej, i0:i1]

    avg_R = float(np.mean(region)) if region.size > 0 else 0.0

    # Obstruction pressure: model as ΔP = 0.5 * ρ * K_obs * v²
    # K_obs scales with resistance — denser regions have higher K
    K_obs = avg_R * 8.0  # empirical: R=0.5 → K≈4, R=1.0 → K≈8
    dp_obstruction = 0.5 * rho * K_obs * free_speed ** 2

    # Mesh panel pressure drops
    dp_mesh = 0.0
    for mp in mesh_panels:
        # Check if mesh panel is in the downstream path of this fan
        mi0, mi1, mj0, mj1 = grid.rect_to_indices(*mp.position, *mp.size)
        # Simple overlap check: is the mesh between the fan and far wall?
        overlap = False
        if abs(d[0]) > abs(d[1]):
            # Horizontal fan — check if mesh overlaps in y and is downstream in x
            y_overlap = not (mj1 <= j0 or mj0 >= j1)
            if d[0] > 0:
                overlap = y_overlap and mi0 >= i0
            else:
                overlap = y_overlap and mi1 <= i1
        else:
            x_overlap = not (mi1 <= i0 or mi0 >= i1)
            if d[1] > 0:
                overlap = x_overlap and mj0 >= j0
            else:
                overlap = x_overlap and mj1 <= j1
        if overlap:
            dp_mesh += mp.pressure_drop_pa(free_speed, rho)

    # Also check if fan itself is behind a mesh panel (intake through mesh)
    fan_cx = fan.position[0] + fan.size[0] / 2
    fan_cy = fan.position[1] + fan.size[1] / 2
    for mp in mesh_panels:
        mx0, my0 = mp.position
        mx1, my1 = mx0 + mp.size[0], my0 + mp.size[1]
        # If fan overlaps with mesh panel, it's pulling through the mesh
        if (mx0 <= fan_cx <= mx1 and my0 <= fan_cy <= my1):
            dp_mesh += mp.pressure_drop_pa(free_speed, rho) * 0.5

    return dp_obstruction + dp_mesh, avg_R, dp_mesh


def _compute_effective_speeds(grid, fans, resistance, case_width,
                              mesh_panels=None):
    """Compute effective fan speeds using simplified P-Q curve model.

    For each fan with max_static_pressure_pa and max_cfm:
      - Estimate total system pressure drop at free-flow speed
      - Operating point on linear P-Q curve:
        Q_delivered = Q_max * (1 - ΔP / P_max)
      - High resistance → high ΔP → strongly reduced flow

    Falls back to legacy resistance-based derating if P-Q data is absent.
    """
    if mesh_panels is None:
        mesh_panels = []

    speeds = {}
    pq_diagnostics = {}  # per-fan diagnostics for reporting

    for fan in fans:
        if not fan.enabled:
            speeds[fan.name] = 0.0
            pq_diagnostics[fan.name] = {
                "free_speed": 0.0, "delivered_speed": 0.0,
                "dp_total_pa": 0.0, "dp_mesh_pa": 0.0,
                "pq_ratio": 0.0, "method": "disabled"
            }
            continue

        d = fan.direction_normalized
        perp_width = abs(d[1]) * fan.size[0] + abs(d[0]) * fan.size[1]

        # Free-air speed
        if fan.max_cfm > 0 and case_width > 0:
            Q_free = fan.max_cfm / 2118.88  # m³/s
            free_speed = Q_free / max(perp_width * case_width, 1e-8)
        else:
            free_speed = fan.speed_m_per_s

        # P-Q curve model
        has_pq = fan.max_cfm > 0 and fan.max_static_pressure_pa > 0
        dp_total, avg_R, dp_mesh = _estimate_system_pressure_drop(
            grid, fan, resistance, mesh_panels, free_speed, case_width)

        if has_pq:
            # Linear P-Q: Q = Q_max * max(0, 1 - ΔP/P_max)
            p_max = fan.max_static_pressure_pa
            pq_ratio = max(0.0, 1.0 - dp_total / p_max)
            # Don't let it drop below 15% of free flow (fan still spins)
            pq_ratio = max(pq_ratio, 0.15)
            effective_speed = free_speed * pq_ratio
            method = "pq_curve"
        else:
            # Legacy: simple resistance derating
            derating = max(0.25, 1.0 - avg_R * 0.75)
            effective_speed = free_speed * derating
            pq_ratio = derating
            method = "resistance_derating"

        # Conservative bias: reduce by additional 5% for real-world losses
        effective_speed *= 0.95

        speeds[fan.name] = effective_speed
        pq_diagnostics[fan.name] = {
            "free_speed": free_speed,
            "delivered_speed": effective_speed,
            "dp_total_pa": dp_total,
            "dp_mesh_pa": dp_mesh,
            "dp_obstruction_pa": dp_total - dp_mesh,
            "pq_ratio": pq_ratio,
            "avg_downstream_R": avg_R,
            "method": method,
        }

    return speeds, pq_diagnostics


def build_velocity_field(grid, solid_mask, fans, resistance, case_width=0.17,
                         mesh_panels=None):
    nx, ny = grid.nx, grid.ny
    dx, dy = grid.dx, grid.dy
    N = nx * ny
    fluid = ~solid_mask
    n_fluid = np.count_nonzero(fluid)

    active_fans = [f for f in fans if f.enabled]
    if not active_fans:
        return np.zeros((ny, nx)), np.zeros((ny, nx)), {}

    # Compute effective speeds (P-Q curve + mesh panel pressure)
    eff_speeds, pq_diagnostics = _compute_effective_speeds(
        grid, active_fans, resistance, case_width,
        mesh_panels=mesh_panels or [])

    # ---- Fan source terms (separate intake/exhaust) ----
    source_intake = np.zeros((ny, nx))
    source_exhaust = np.zeros((ny, nx))
    exhaust_mask_vel = np.zeros((ny, nx), dtype=bool)
    for fan in active_fans:
        i0, i1, j0, j1 = grid.rect_to_indices(*fan.position, *fan.size)
        d = fan.direction_normalized
        thickness = max(abs(d[0]) * (i1 - i0) * dx,
                        abs(d[1]) * (j1 - j0) * dy, dx)
        spd = eff_speeds[fan.name]
        s = fan.sign * spd / thickness
        if fan.mode == "intake":
            source_intake[j0:j1, i0:i1] += s
        else:
            source_exhaust[j0:j1, i0:i1] += s
            exhaust_mask_vel[j0:j1, i0:i1] = True
    source_intake[solid_mask] = 0.0
    source_exhaust[solid_mask] = 0.0

    # Sealed-case source balancing
    total_in = np.sum(source_intake[fluid]) * dx * dy
    total_ex = np.sum(source_exhaust[fluid]) * dx * dy

    if abs(total_ex) > 1e-12:
        scale_ex = -total_in / total_ex
        source_exhaust[exhaust_mask_vel] *= scale_ex
        source = source_intake + source_exhaust
    else:
        source = source_intake.copy()
        total = np.sum(source[fluid]) * dx * dy
        wall = np.zeros((ny, nx), dtype=bool)
        wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
        wall_fluid = wall & fluid
        n_wall = np.count_nonzero(wall_fluid)
        if n_wall > 0 and abs(total) > 1e-12:
            source[wall_fluid] -= total / (n_wall * dx * dy)

    # ---- Penalised Poisson: ∇²φ - β·φ = S ----
    rows_l, cols_l, vals_l = [], [], []
    rhs = np.zeros(N)

    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            beta = resistance[j, i] * _BETA_MAX
            center = -beta

            if i > 0 and not solid_mask[j, i - 1]:
                c = 1.0 / dx**2
                rows_l.append(idx); cols_l.append(idx - 1); vals_l.append(c)
                center -= c
            if i < nx - 1 and not solid_mask[j, i + 1]:
                c = 1.0 / dx**2
                rows_l.append(idx); cols_l.append(idx + 1); vals_l.append(c)
                center -= c
            if j > 0 and not solid_mask[j - 1, i]:
                c = 1.0 / dy**2
                rows_l.append(idx); cols_l.append((j - 1) * nx + i); vals_l.append(c)
                center -= c
            if j < ny - 1 and not solid_mask[j + 1, i]:
                c = 1.0 / dy**2
                rows_l.append(idx); cols_l.append((j + 1) * nx + i); vals_l.append(c)
                center -= c

            rows_l.append(idx); cols_l.append(idx); vals_l.append(center)
            rhs[idx] = source[j, i]

    A = sparse.csr_matrix((vals_l, (rows_l, cols_l)), shape=(N, N))

    for jj in range(ny):
        for ii in range(nx):
            if not solid_mask[jj, ii]:
                pin = jj * nx + ii
                A = A.tolil(); A[pin, :] = 0; A[pin, pin] = 1.0; rhs[pin] = 0.0
                A = A.tocsr()
                break
        else:
            continue
        break

    phi = spsolve(A, rhs).reshape((ny, nx))

    # Velocity from gradient
    u_pot = np.zeros((ny, nx))
    v_pot = np.zeros((ny, nx))
    u_pot[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2 * dx)
    u_pot[:, 0]    = (phi[:, 1]  - phi[:, 0]) / dx
    u_pot[:, -1]   = (phi[:, -1] - phi[:, -2]) / dx
    v_pot[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2 * dy)
    v_pot[0, :]    = (phi[1, :]  - phi[0, :]) / dy
    v_pot[-1, :]   = (phi[-1, :] - phi[-2, :]) / dy

    # Flow-rate normalisation with exhaust-limited throughput
    total_intake = 0.0
    total_exhaust_cap = 0.0
    for f in active_fans:
        d = f.direction_normalized
        fan_width = abs(d[1]) * f.size[0] + abs(d[0]) * f.size[1]
        spd = eff_speeds[f.name]
        if f.mode == "intake":
            total_intake += spd * fan_width
        elif f.mode == "exhaust":
            total_exhaust_cap += spd * fan_width
    total_intake = max(total_intake, 0.01)

    wall_leak_frac = 0.15
    effective_exhaust = total_exhaust_cap + total_intake * wall_leak_frac
    throughput = min(total_intake, effective_exhaust)

    case_cross = min(grid.lx, grid.ly)
    target_mean = throughput / case_cross

    speed_pot = np.sqrt(u_pot**2 + v_pot**2)
    mean_speed = np.mean(speed_pot[fluid]) if n_fluid > 0 else 1.0
    scale = target_mean / max(mean_speed, 1e-8)
    scale = np.clip(scale, 0.05, 20.0)
    u_pot *= scale
    v_pot *= scale

    # Additive jet blending with speed-gated weights
    u_jet_sum = np.zeros((ny, nx))
    v_jet_sum = np.zeros((ny, nx))
    w_sum = np.zeros((ny, nx))

    for fan in active_fans:
        spd = eff_speeds[fan.name]
        uj, vj = _fan_jet_field(grid, fan, effective_speed=spd)
        cx = fan.position[0] + fan.size[0] / 2
        cy = fan.position[1] + fan.size[1] / 2
        perp = abs(fan.direction_normalized[1]) * fan.size[0] \
             + abs(fan.direction_normalized[0]) * fan.size[1]
        blend_len = 3.0 * max(perp, grid.dx)
        dist = np.sqrt((grid.X - cx)**2 + (grid.Y - cy)**2)
        jet_speed = np.sqrt(uj**2 + vj**2)
        jet_frac = np.clip(jet_speed / max(spd, 1e-8), 0, 1)
        w = np.exp(-dist / blend_len) * jet_frac

        u_jet_sum += w * uj
        v_jet_sum += w * vj
        w_sum += w

    alpha = np.clip(w_sum, 0, 1)
    safe_w = np.maximum(w_sum, 1e-8)
    u_jet_avg = u_jet_sum / safe_w
    v_jet_avg = v_jet_sum / safe_w

    u_final = alpha * u_jet_avg + (1 - alpha) * u_pot
    v_final = alpha * v_jet_avg + (1 - alpha) * v_pot

    # Override exact fan-cell velocity (using effective speed)
    for fan in active_fans:
        i0, i1, j0, j1 = grid.rect_to_indices(*fan.position, *fan.size)
        d = fan.direction_normalized
        spd = eff_speeds[fan.name]
        u_final[j0:j1, i0:i1] = d[0] * spd
        v_final[j0:j1, i0:i1] = d[1] * spd

    # Resistance attenuation
    atten = 1.0 - resistance
    u_final *= atten
    v_final *= atten
    u_final[solid_mask] = 0.0
    v_final[solid_mask] = 0.0

    # Cap extreme velocities — use effective (derated) speeds, not nameplate
    v_max_eff = max(eff_speeds.values()) if eff_speeds else 2.0
    v_cap = 3.5 * v_max_eff
    speed = np.sqrt(u_final**2 + v_final**2)
    over = speed > v_cap
    if np.any(over):
        u_final[over] *= v_cap / speed[over]
        v_final[over] *= v_cap / speed[over]

    # Enforce no-penetration at non-fan boundary walls (sealed case)
    fan_boundary = np.zeros((ny, nx), dtype=bool)
    for fan in active_fans:
        fi0, fi1, fj0, fj1 = grid.rect_to_indices(*fan.position, *fan.size)
        fan_boundary[fj0:fj1, fi0:fi1] = True
    u_final[~fan_boundary[:, 0],   0]    = 0.0   # left wall
    u_final[~fan_boundary[:, -1], -1]    = 0.0   # right wall
    v_final[0,  ~fan_boundary[0, :]]     = 0.0   # bottom wall
    v_final[-1, ~fan_boundary[-1, :]]    = 0.0   # top wall

    return u_final, v_final, pq_diagnostics


# ---------------------------------------------------------------------------
#  Effective thermal conductivity
# ---------------------------------------------------------------------------

def build_conductivity_field(grid, env, cooler_zones, speed):
    """Build spatially-varying effective thermal conductivity.

    Base: k_air * turbulence_multiplier (sub-grid turbulent diffusion).
    Cooler zones: moderate enhancement for heatsink fin mixing.
    """
    k_mol = env["air_thermal_conductivity"]       # 0.026 W/(m·K)
    turb = env.get("effective_diffusivity_multiplier", 5.0)
    k_base = k_mol * turb
    k_eff = np.full((grid.ny, grid.nx), k_base)
    for cz in cooler_zones:
        i0, i1, j0, j1 = grid.rect_to_indices(*cz.position, *cz.size)
        local_speed = speed[j0:j1, i0:i1]
        # Enhancement represents the heatsink fin's ability to spread heat
        # and increase local air-side heat transfer.
        # Physical range: 5–80× for fin arrays with forced convection.
        enhancement = cz.fin_conductivity_multiplier * (
            1.0 + cz.velocity_htc_coefficient * np.sqrt(
                np.maximum(local_speed, 0)))
        enhancement = np.minimum(enhancement, 25.0)   # cap to prevent runaway
        k_eff[j0:j1, i0:i1] = k_base * enhancement
    return k_eff


# ---------------------------------------------------------------------------
#  Cooler effectiveness and thermal saturation (V5)
# ---------------------------------------------------------------------------

def compute_cooler_diagnostics(grid, cooler_zones, heat_sources, speed, T,
                               env):
    """Compute per-cooler diagnostics: local airflow, utilization, saturation.

    For each cooler zone, computes:
      - local_airspeed: mean airspeed through the cooler fin array [m/s]
      - effectiveness: airflow-dependent heat transfer effectiveness (0-1)
      - adjusted_Rth: effective thermal resistance accounting for airflow and saturation
      - utilization_ratio: actual_power / max_heat_rejection
      - saturated: whether cooler is near/beyond its rejection limit
    """
    T_amb = env["ambient_temperature"]
    diagnostics = {}

    for cz in cooler_zones:
        i0, i1, j0, j1 = grid.rect_to_indices(*cz.position, *cz.size)
        local_speed = speed[j0:j1, i0:i1]
        mean_speed = float(np.mean(local_speed)) if local_speed.size else 0.0

        # Airflow-dependent effectiveness
        # At reference velocity → effectiveness = 1.0
        # Below reference → effectiveness drops (poor convection)
        # Above reference → slight improvement (diminishing returns)
        v_ref = max(cz.cooler_reference_velocity, 0.5)
        if mean_speed > 0.01:
            # sqrt relationship: doubling speed gives ~41% improvement
            eff_raw = np.sqrt(mean_speed / v_ref)
            effectiveness = min(eff_raw, 1.3)  # cap at 130% of rated
        else:
            effectiveness = 0.15  # near-stagnant: natural convection only

        # Find associated heat source (by position overlap)
        associated_power = 0.0
        for hs in heat_sources:
            hsi0, hsi1, hsj0, hsj1 = grid.rect_to_indices(*hs.position, *hs.size)
            # Check overlap
            if hsi0 < i1 and hsi1 > i0 and hsj0 < j1 and hsj1 > j0:
                associated_power += hs.power_watts

        # Base R_th adjusted for airflow
        base_Rth = cz.cooler_thermal_resistance_base
        if base_Rth > 0 and effectiveness > 0:
            adjusted_Rth = base_Rth / effectiveness
        else:
            adjusted_Rth = base_Rth

        # Thermal saturation check
        max_rejection = cz.cooler_max_heat_rejection_w
        utilization = 0.0
        saturated = False
        if max_rejection > 0 and associated_power > 0:
            utilization = associated_power / max_rejection
            if utilization > 0.85:
                # Beyond 85% capacity, R_th degrades progressively
                # At 100% capacity: R_th increases by ~30%
                # At 120% capacity: R_th increases by ~80% (overloaded)
                overload_factor = 1.0 + 0.6 * max(0, utilization - 0.85) ** 0.8 * 8.0
                adjusted_Rth *= overload_factor
                saturated = utilization > 0.95

        # Local air temperature in cooler region
        local_T = T[j0:j1, i0:i1] if T is not None else None
        mean_local_T = float(np.mean(local_T)) if local_T is not None and local_T.size else T_amb

        diagnostics[cz.name] = {
            "local_airspeed_m_s": mean_speed,
            "effectiveness": effectiveness,
            "base_Rth_KW": base_Rth,
            "adjusted_Rth_KW": adjusted_Rth,
            "associated_power_W": associated_power,
            "max_rejection_W": max_rejection,
            "utilization_ratio": utilization,
            "saturated": saturated,
            "near_limit": utilization > 0.85,
            "mean_local_air_T": mean_local_T,
        }

    return diagnostics


def apply_cooler_saturation_to_sources(heat_sources, cooler_zones,
                                        cooler_diag, grid):
    """Adjust heat source cooler_thermal_resistance based on cooler diagnostics.

    When a cooler is overloaded or has poor airflow, its effective R_th
    increases, causing higher die temperatures.  This modifies the
    heat_source objects in-place for the analysis phase.

    Returns a dict of original R_th values so they can be restored if needed.
    """
    originals = {}
    for hs in heat_sources:
        originals[hs.name] = hs.cooler_thermal_resistance

        # Find matching cooler zone
        hsi0, hsi1, hsj0, hsj1 = grid.rect_to_indices(*hs.position, *hs.size)
        for cz in cooler_zones:
            ci0, ci1, cj0, cj1 = grid.rect_to_indices(*cz.position, *cz.size)
            # Overlap check
            if ci0 < hsi1 and ci1 > hsi0 and cj0 < hsj1 and cj1 > hsj0:
                diag = cooler_diag.get(cz.name, {})
                adj_Rth = diag.get("adjusted_Rth_KW", 0.0)
                if adj_Rth > 0:
                    # Use the larger of configured R_th and airflow-adjusted R_th
                    hs.cooler_thermal_resistance = max(
                        hs.cooler_thermal_resistance, adj_Rth)
                break  # first matching cooler wins

    return originals


# ---------------------------------------------------------------------------
#  Temperature equation
# ---------------------------------------------------------------------------

def build_temperature_system(grid, solid_mask, fans, heat_sources,
                             u, v, env, case_width, k_eff_field,
                             dt=None, T_old=None):
    nx, ny = grid.nx, grid.ny
    dx, dy = grid.dx, grid.dy
    N = nx * ny

    T_amb = env["ambient_temperature"]
    rho = env["air_density"]
    cp = env["air_specific_heat"]
    h_wall = env.get("case_wall_htc", 12.0)
    transient = dt is not None and dt > 0
    rho_cp_dt = rho * cp / dt if transient else 0.0

    # Volumetric heat source [W/m³]
    Q = np.zeros((ny, nx))
    for hs in heat_sources:
        i0, i1, j0, j1 = grid.rect_to_indices(*hs.position, *hs.size)
        n_cells = max(1, (i1 - i0) * (j1 - j0))
        volume = n_cells * dx * dy * case_width
        Q[j0:j1, i0:i1] += hs.power_watts / volume

    # Intake fan mask (Dirichlet T = T_amb)
    intake_mask = np.zeros((ny, nx), dtype=bool)
    for fan in fans:
        if fan.enabled and fan.mode == "intake":
            i0, i1, j0, j1 = grid.rect_to_indices(*fan.position, *fan.size)
            intake_mask[j0:j1, i0:i1] = True

    # Exhaust fan mask (zero-gradient outflow BC)
    exhaust_mask = np.zeros((ny, nx), dtype=bool)
    for fan in fans:
        if fan.enabled and fan.mode == "exhaust":
            i0, i1, j0, j1 = grid.rect_to_indices(*fan.position, *fan.size)
            exhaust_mask[j0:j1, i0:i1] = True

    T_old_flat = T_old.ravel() if T_old is not None else np.full(N, T_amb)

    rows_l, cols_l, vals_l = [], [], []
    rhs = np.zeros(N)
    active = np.zeros(N, dtype=bool)

    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            is_bnd = (i == 0 or i == nx - 1 or j == 0 or j == ny - 1)

            # --- Exhaust cells on boundary: zero-gradient outflow ---
            if is_bnd and exhaust_mask[j, i]:
                rows_l.append(idx); cols_l.append(idx); vals_l.append(1.0)
                if i == 0:
                    rows_l.append(idx); cols_l.append(idx + 1); vals_l.append(-1.0)
                elif i == nx - 1:
                    rows_l.append(idx); cols_l.append(idx - 1); vals_l.append(-1.0)
                elif j == 0:
                    rows_l.append(idx); cols_l.append(idx + nx); vals_l.append(-1.0)
                elif j == ny - 1:
                    rows_l.append(idx); cols_l.append(idx - nx); vals_l.append(-1.0)
                rhs[idx] = 0.0
                continue

            # --- Solid cells: Dirichlet T = T_amb ---
            if solid_mask[j, i]:
                rows_l.append(idx); cols_l.append(idx); vals_l.append(1.0)
                rhs[idx] = T_amb
                continue

            # --- Intake fan cells: Dirichlet T = T_amb (fresh air) ---
            if intake_mask[j, i]:
                rows_l.append(idx); cols_l.append(idx); vals_l.append(1.0)
                rhs[idx] = T_amb
                continue

            # --- Non-fan boundary: Robin convective BC ---
            if is_bnd:
                k_local = k_eff_field[j, i]
                ds = dx if (i == 0 or i == nx - 1) else dy
                bi = h_wall * ds / max(k_local, 1e-12)
                rows_l.append(idx); cols_l.append(idx); vals_l.append(1.0 + bi)
                if i == 0:
                    rows_l.append(idx); cols_l.append(idx + 1); vals_l.append(-1.0)
                elif i == nx - 1:
                    rows_l.append(idx); cols_l.append(idx - 1); vals_l.append(-1.0)
                elif j == 0:
                    rows_l.append(idx); cols_l.append(idx + nx); vals_l.append(-1.0)
                elif j == ny - 1:
                    rows_l.append(idx); cols_l.append(idx - nx); vals_l.append(-1.0)
                rhs[idx] = bi * T_amb
                continue

            # --- Interior fluid cell: convection-diffusion ---
            active[idx] = True
            k = k_eff_field[j, i]
            ui, vi = u[j, i], v[j, i]

            diff_x = k / dx**2
            diff_y = k / dy**2
            conv_xp = rho * cp * max(ui, 0) / dx
            conv_xn = rho * cp * max(-ui, 0) / dx
            conv_yp = rho * cp * max(vi, 0) / dy
            conv_yn = rho * cp * max(-vi, 0) / dy

            a_w = diff_x + conv_xp
            a_e = diff_x + conv_xn
            a_s = diff_y + conv_yp
            a_n = diff_y + conv_yn
            center = a_w + a_e + a_s + a_n
            if transient:
                center += rho_cp_dt

            rows_l.append(idx); cols_l.append(idx - 1);          vals_l.append(-a_w)
            rows_l.append(idx); cols_l.append(idx + 1);          vals_l.append(-a_e)
            rows_l.append(idx); cols_l.append((j - 1) * nx + i); vals_l.append(-a_s)
            rows_l.append(idx); cols_l.append((j + 1) * nx + i); vals_l.append(-a_n)
            rows_l.append(idx); cols_l.append(idx);               vals_l.append(center)

            rhs[idx] = Q[j, i]
            if transient:
                rhs[idx] += rho_cp_dt * T_old_flat[idx]

    A = sparse.csr_matrix((vals_l, (rows_l, cols_l)), shape=(N, N))
    return A, rhs, active, rho_cp_dt


def solve_temperature(A, b, ny, nx):
    return spsolve(A, b).reshape((ny, nx))


# ---------------------------------------------------------------------------
#  Diagnostics
# ---------------------------------------------------------------------------

def compute_energy_balance(grid, T, u, v, solid_mask, fans, heat_sources,
                           env, case_width, k_eff_field):
    """Compute energy balance using physical boundary fluxes.

    Heat removal paths (all in Watts, 3D):
    - Q_exhaust:   convective enthalpy at exhaust fan boundaries
    - Q_wall_conv: convective leakage through non-fan boundary cells
                   (velocity field not confined — no-slip not enforced)
    - Q_wall_htc:  Robin h*(T-T_amb) at case walls
    - Q_solid:     diffusion from fluid into solid obstacles (T_amb sinks)

    The sum of all paths should equal Q_in within a few percent.
    """
    nx, ny = grid.nx, grid.ny
    dx, dy = grid.dx, grid.dy
    T_amb = env["ambient_temperature"]
    rho = env["air_density"]
    cp = env["air_specific_heat"]
    h_wall = env.get("case_wall_htc", 12.0)
    W = case_width
    k = k_eff_field if k_eff_field is not None else np.full((ny, nx), 0.078)

    Q_in = sum(hs.power_watts for hs in heat_sources)

    # ------ classify boundary cells (same priority as solver) ------
    exhaust_mask = np.zeros((ny, nx), dtype=bool)
    intake_mask = np.zeros((ny, nx), dtype=bool)
    for fan in fans:
        if not fan.enabled:
            continue
        i0, i1, j0, j1 = grid.rect_to_indices(*fan.position, *fan.size)
        if fan.mode == "exhaust":
            exhaust_mask[j0:j1, i0:i1] = True
        else:
            intake_mask[j0:j1, i0:i1] = True

    bnd = np.zeros((ny, nx), dtype=bool)
    bnd[0, :] = bnd[-1, :] = bnd[:, 0] = bnd[:, -1] = True

    # Outward normal velocity at boundary cells
    v_out = np.zeros((ny, nx))
    v_out[:, 0]    = -u[:, 0]      # left  → outward = -x
    v_out[:, -1]   =  u[:, -1]     # right → outward = +x
    v_out[0, :]    = -v[0, :]      # bottom → outward = -y
    v_out[-1, :]   =  v[-1, :]     # top → outward = +y

    # Face area at boundary
    ds = np.zeros((ny, nx))
    ds[:, 0] = dy;  ds[:, -1] = dy
    ds[0, :] = dx;  ds[-1, :]  = dx
    # corners: pick one (already set, doesn't matter much)

    dT = T - T_amb

    # ---- 1. Exhaust fan convection (signed: inflow at exhaust is negative) ----
    exh_bnd = bnd & exhaust_mask & ~solid_mask
    Q_exhaust = float(np.sum(
        rho * cp * v_out * dT * ds * W * exh_bnd))

    # ---- 2. Wall convective leakage (signed: inflow carries T_amb) ----
    robin_mask = bnd & ~exhaust_mask & ~intake_mask & ~solid_mask
    Q_wall_conv = float(np.sum(
        rho * cp * v_out * dT * ds * W * robin_mask))

    # ---- 3. Wall Robin h*(T-T_amb) ----
    Q_wall_htc = float(np.sum(
        h_wall * dT * ds * W * robin_mask))

    # ---- 3b. Intake convective outflux (rarely nonzero) ----
    int_bnd = bnd & intake_mask & ~solid_mask
    Q_intake_conv = float(np.sum(
        rho * cp * np.maximum(v_out, 0) * dT * ds * W * int_bnd))

    # ---- 4. Solid absorption: diffusive flux from fluid → solid ----
    Q_solid = 0.0
    # South face of solid cells: fluid neighbor below (j-1)
    s = solid_mask[1:, :] & ~solid_mask[:-1, :] & ~intake_mask[:-1, :]
    Q_solid += float(np.sum(k[:-1, :] * (T[:-1, :] - T_amb) / dy * dx * W * s))
    # North face of solid cells: fluid neighbor above (j+1)
    s = solid_mask[:-1, :] & ~solid_mask[1:, :] & ~intake_mask[1:, :]
    Q_solid += float(np.sum(k[1:, :] * (T[1:, :] - T_amb) / dy * dx * W * s))
    # West face of solid cells: fluid neighbor left (i-1)
    s = solid_mask[:, 1:] & ~solid_mask[:, :-1] & ~intake_mask[:, :-1]
    Q_solid += float(np.sum(k[:, :-1] * (T[:, :-1] - T_amb) / dx * dy * W * s))
    # East face of solid cells: fluid neighbor right (i+1)
    s = solid_mask[:, :-1] & ~solid_mask[:, 1:] & ~intake_mask[:, 1:]
    Q_solid += float(np.sum(k[:, 1:] * (T[:, 1:] - T_amb) / dx * dy * W * s))

    Q_total_out = Q_exhaust + Q_wall_conv + Q_wall_htc + Q_solid + Q_intake_conv
    imbalance = (Q_in - Q_total_out) / max(Q_in, 1e-12) * 100.0

    return dict(
        Q_in_W=Q_in,
        Q_exhaust_W=Q_exhaust,
        Q_wall_conv_W=Q_wall_conv,
        Q_wall_htc_W=Q_wall_htc,
        Q_walls_W=Q_wall_conv + Q_wall_htc,   # combined for backward compat
        Q_solid_W=Q_solid,
        Q_intake_conv_W=Q_intake_conv,
        Q_total_out_W=Q_total_out,
        imbalance_pct=imbalance,
    )


def compute_peclet_field(grid, u, v, k_eff_field, env):
    """Compute local Peclet number: Pe = ρ·cp·|v|·Δx / k_eff."""
    rho = env["air_density"]
    cp = env["air_specific_heat"]
    speed = np.sqrt(u**2 + v**2)
    dx_char = min(grid.dx, grid.dy)
    Pe = rho * cp * speed * dx_char / np.maximum(k_eff_field, 1e-12)
    return Pe


def compute_fan_flow_rates(grid, fans, u, v, case_width):
    """Compute volumetric flow rate through each fan [m³/s and CFM]."""
    dx, dy = grid.dx, grid.dy
    rates = {}
    for fan in fans:
        if not fan.enabled:
            rates[fan.name] = dict(m3_s=0.0, cfm=0.0)
            continue
        i0, i1, j0, j1 = grid.rect_to_indices(*fan.position, *fan.size)
        d = fan.direction_normalized
        # Sum velocity component along fan direction * cell face area
        q = 0.0
        for j in range(j0, j1):
            for i in range(i0, i1):
                v_through = u[j, i] * d[0] + v[j, i] * d[1]
                if abs(d[0]) > abs(d[1]):
                    face = dy * case_width
                else:
                    face = dx * case_width
                q += abs(v_through) * face
        rates[fan.name] = dict(m3_s=q, cfm=q * 2118.88)
    return rates


def compute_mesh_panel_diagnostics(grid, mesh_panels, u, v, env):
    """Compute pressure drop and flow diagnostics for each mesh panel."""
    rho = env["air_density"]
    diagnostics = {}
    for mp in mesh_panels:
        i0, i1, j0, j1 = grid.rect_to_indices(*mp.position, *mp.size)
        local_speed = np.sqrt(u[j0:j1, i0:i1]**2 + v[j0:j1, i0:i1]**2)
        mean_speed = float(np.mean(local_speed)) if local_speed.size else 0.0
        dp = mp.pressure_drop_pa(mean_speed, rho)
        diagnostics[mp.name] = {
            "mean_velocity_m_s": mean_speed,
            "pressure_drop_pa": dp,
            "porosity": mp.porosity,
            "loss_coefficient": mp.loss_coefficient,
            "resistance": mp.resistance,
        }
    return diagnostics


# ---------------------------------------------------------------------------
#  Hotspot region labeling
# ---------------------------------------------------------------------------

def identify_hotspot_region(grid, T, solid_mask, heat_sources, cooler_zones,
                            obstacles):
    """Identify the region label for the hotspot location."""
    fluid_T = T.copy()
    fluid_T[solid_mask] = -999
    idx_max = np.unravel_index(np.argmax(fluid_T), T.shape)
    hj, hi = idx_max
    hx = float(grid.x[hi])
    hy = float(grid.y[hj])

    # Check against known regions
    for hs in heat_sources:
        x0, y0 = hs.position
        x1, y1 = x0 + hs.size[0], y0 + hs.size[1]
        if x0 <= hx <= x1 and y0 <= hy <= y1:
            return hx, hy, f"{hs.name} (heat source)"

    for cz in cooler_zones:
        x0, y0 = cz.position
        x1, y1 = x0 + cz.size[0], y0 + cz.size[1]
        if x0 <= hx <= x1 and y0 <= hy <= y1:
            return hx, hy, f"{cz.name} (cooler zone)"

    for obs in obstacles:
        x0, y0 = obs.position
        x1, y1 = x0 + obs.size[0], y0 + obs.size[1]
        if x0 <= hx <= x1 and y0 <= hy <= y1:
            return hx, hy, f"{obs.name} (obstacle)"

    # Generic location description
    case_lx = grid.lx
    case_ly = grid.ly
    x_label = "front" if hx < case_lx * 0.33 else ("center" if hx < case_lx * 0.66 else "rear")
    y_label = "bottom" if hy < case_ly * 0.33 else ("middle" if hy < case_ly * 0.66 else "top")
    return hx, hy, f"{y_label}-{x_label} (open air)"
