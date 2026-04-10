"""
Result analysis: statistics, energy balance, diagnostics, sanity checks.

V5 — realistic air-cooled SFF diagnostics:
  - Component die temperature = T_air + P * R_th (with saturation adjustment)
  - Energy balance (Q_in vs Q_out)
  - Peclet number diagnostics
  - Fan flow rates (CFM) + P-Q curve diagnostics
  - Mesh panel pressure loss estimates
  - Cooler utilization and saturation diagnostics
  - Hotspot region labeling
  - Benchmark calibration framework with expected ranges
  - Conservative sanity checks
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .physics import compute_energy_balance, compute_peclet_field, compute_fan_flow_rates


# ---------------------------------------------------------------------------
#  Steady-state analysis
# ---------------------------------------------------------------------------

def analyze_results(result: dict) -> dict:
    grid = result["grid"]
    T = result["T"]
    solid = result["solid_mask"]
    heat_sources = result["heat_sources"]
    env = result["env"]
    T_amb = env["ambient_temperature"]

    fluid_T = T[~solid]
    T_max = float(np.max(fluid_T))
    T_min = float(np.min(fluid_T))
    T_avg = float(np.mean(fluid_T))

    idx_max = np.unravel_index(np.argmax(T), T.shape)
    hotspot = (float(grid.x[idx_max[1]]), float(grid.y[idx_max[0]]))

    # --- Component temperatures (air + die) ---
    source_air_temps = {}
    source_die_temps = {}
    thermal_resistance = {}   # system R_th = (T_die - T_amb) / P
    for hs in heat_sources:
        i0, i1, j0, j1 = grid.rect_to_indices(*hs.position, *hs.size)
        region = T[j0:j1, i0:i1]
        t_air = float(np.mean(region)) if region.size else float("nan")
        source_air_temps[hs.name] = t_air

        r_th_interface = getattr(hs, 'cooler_thermal_resistance', 0.0)
        t_die = t_air + hs.power_watts * r_th_interface
        source_die_temps[hs.name] = t_die

        if hs.power_watts > 0:
            thermal_resistance[hs.name] = (t_die - T_amb) / hs.power_watts

    # --- Energy balance ---
    u, v = result["u"], result["v"]
    k_eff = result.get("k_eff")
    geometry = result.get("geometry")
    case_width = geometry.width if geometry else 0.17
    energy = compute_energy_balance(
        grid, T, u, v, solid, result["fans"], heat_sources,
        env, case_width, k_eff)

    # --- Peclet number ---
    if k_eff is not None:
        Pe = compute_peclet_field(grid, u, v, k_eff, env)
        Pe_fluid = Pe[~solid]
        peclet_stats = dict(
            Pe_mean=float(np.mean(Pe_fluid)),
            Pe_max=float(np.max(Pe_fluid)),
            Pe_min=float(np.min(Pe_fluid)),
            Pe_median=float(np.median(Pe_fluid)),
        )
    else:
        peclet_stats = {}

    # --- Fan flow rates ---
    fan_rates = compute_fan_flow_rates(grid, result["fans"], u, v, case_width)

    # --- Per-chamber statistics ---
    chamber_stats = {}
    if geometry and hasattr(geometry, "chambers"):
        for ch in geometry.chambers:
            ch_mask = ch.cell_mask(grid)
            ch_fluid = ch_mask & (~solid)
            if np.any(ch_fluid):
                ch_T = T[ch_fluid]
                chamber_stats[ch.name] = dict(
                    T_max=float(np.max(ch_T)),
                    T_avg=float(np.mean(ch_T)),
                    T_min=float(np.min(ch_T)))
            else:
                chamber_stats[ch.name] = dict(
                    T_max=float("nan"), T_avg=float("nan"), T_min=float("nan"))

    # --- Sanity checks ---
    warnings = _run_sanity_checks(heat_sources, T_max, T_amb, energy)

    # --- V5 extended diagnostics ---
    pq_diag = result.get("pq_diagnostics", {})
    cooler_diag = result.get("cooler_diagnostics", {})
    mesh_diag = result.get("mesh_diagnostics", {})
    hotspot_label = result.get("hotspot_label", "unknown")

    # Cooler saturation warnings
    for cz_name, cd in cooler_diag.items():
        if cd.get("saturated"):
            warnings.append(
                f"COOLER SATURATED: {cz_name} at {cd['utilization_ratio']*100:.0f}% "
                f"of max heat rejection ({cd['max_rejection_W']:.0f}W). "
                f"Effective R_th degraded to {cd['adjusted_Rth_KW']*1000:.1f} mK/W.")
        elif cd.get("near_limit"):
            warnings.append(
                f"COOLER NEAR LIMIT: {cz_name} at {cd['utilization_ratio']*100:.0f}% "
                f"capacity. Performance degrading.")
        if cd.get("local_airspeed_m_s", 0) < 0.5 and cd.get("associated_power_W", 0) > 50:
            warnings.append(
                f"LOW AIRFLOW: {cz_name} has only {cd['local_airspeed_m_s']:.2f} m/s "
                f"airflow with {cd['associated_power_W']:.0f}W heat load.")

    # Benchmark expected range checks
    benchmark = result.get("benchmark", {})
    benchmark_errors = _check_benchmark_ranges(
        source_die_temps, source_air_temps, T_max, benchmark)
    if benchmark_errors:
        for be in benchmark_errors:
            warnings.append(f"BENCHMARK: {be}")

    return dict(
        T_max=T_max, T_min=T_min, T_avg_fluid=T_avg,
        hotspot_position=hotspot,
        hotspot_label=hotspot_label,
        source_air_temperatures=source_air_temps,
        source_die_temperatures=source_die_temps,
        source_temperatures=source_die_temps,     # backward compat
        thermal_resistance=thermal_resistance,
        energy_balance=energy,
        peclet_stats=peclet_stats,
        fan_flow_rates=fan_rates,
        chamber_stats=chamber_stats,
        pq_diagnostics=pq_diag,
        cooler_diagnostics=cooler_diag,
        mesh_diagnostics=mesh_diag,
        benchmark_errors=benchmark_errors,
        warnings=warnings,
    )


def _check_benchmark_ranges(die_temps, air_temps, T_max, benchmark_cfg):
    """Check simulated temperatures against expected reasonable ranges.

    benchmark_cfg format:
    {
        "expected_ranges": {
            "CPU": {"die_min": 60, "die_max": 95, "air_min": 35, "air_max": 65},
            "GPU": {"die_min": 55, "die_max": 90}
        },
        "reference_temperatures": {
            "CPU": {"die": 82, "air": 55},
            "GPU": {"die": 78}
        }
    }
    """
    if not benchmark_cfg:
        return []
    errors = []

    # Check expected ranges
    ranges = benchmark_cfg.get("expected_ranges", {})
    for name, rng in ranges.items():
        if name in die_temps:
            t_die = die_temps[name]
            if "die_min" in rng and t_die < rng["die_min"]:
                errors.append(
                    f"{name} die {t_die:.1f}C below expected min {rng['die_min']}C")
            if "die_max" in rng and t_die > rng["die_max"]:
                errors.append(
                    f"{name} die {t_die:.1f}C above expected max {rng['die_max']}C")
        if name in air_temps:
            t_air = air_temps[name]
            if "air_min" in rng and t_air < rng["air_min"]:
                errors.append(
                    f"{name} air {t_air:.1f}C below expected min {rng['air_min']}C")
            if "air_max" in rng and t_air > rng["air_max"]:
                errors.append(
                    f"{name} air {t_air:.1f}C above expected max {rng['air_max']}C")

    # Check reference temperatures (compute error if present)
    refs = benchmark_cfg.get("reference_temperatures", {})
    for name, ref in refs.items():
        if "die" in ref and name in die_temps:
            err = die_temps[name] - ref["die"]
            if abs(err) > 10:
                errors.append(
                    f"{name} die error {err:+.1f}C vs reference {ref['die']}C")
        if "air" in ref and name in air_temps:
            err = air_temps[name] - ref["air"]
            if abs(err) > 8:
                errors.append(
                    f"{name} air error {err:+.1f}C vs reference {ref['air']}C")

    return errors


def _run_sanity_checks(heat_sources, T_max, T_amb, energy):
    """Run physics sanity checks, return list of warning strings."""
    warnings = []
    total_power = sum(hs.power_watts for hs in heat_sources)

    # Check 1: high power but low temperature
    if total_power > 500 and T_max < T_amb + 25:
        warnings.append(
            f"HIGH POWER / LOW TEMP: {total_power:.0f}W total but "
            f"T_max only {T_max:.1f}°C (+{T_max-T_amb:.1f}). "
            f"Check k_eff multiplier or cooler zone settings.")

    # Check 2: energy imbalance
    imb = abs(energy["imbalance_pct"])
    if imb > 20:
        warnings.append(
            f"ENERGY IMBALANCE: {energy['imbalance_pct']:.1f}% "
            f"(Q_in={energy['Q_in_W']:.1f}W, "
            f"Q_out={energy['Q_total_out_W']:.1f}W). "
            f"Heat is being created or destroyed numerically.")

    # Check 3: exhaust removes almost nothing
    if total_power > 10 and energy["Q_exhaust_W"] < total_power * 0.05:
        warnings.append(
            f"EXHAUST INEFFECTIVE: exhaust fans remove only "
            f"{energy['Q_exhaust_W']:.1f}W of {total_power:.0f}W input. "
            f"Most heat escapes through case walls.")

    return warnings


# ---------------------------------------------------------------------------
#  Benchmark calibration
# ---------------------------------------------------------------------------

def compute_calibration(analysis: dict, calibration_cfg: dict,
                        T_amb: float) -> dict:
    """Compare simulated temperatures against measured reference data.

    Returns dict with per-component errors and summary statistics.
    """
    if not calibration_cfg:
        return {}

    measured = calibration_cfg.get("measured_temperatures", {})
    if not measured:
        return {}

    errors = {}
    all_abs = []

    for name, ref in measured.items():
        entry = {}
        if "die" in ref and name in analysis.get("source_die_temperatures", {}):
            sim_die = analysis["source_die_temperatures"][name]
            err = sim_die - ref["die"]
            entry["die_sim"] = sim_die
            entry["die_ref"] = ref["die"]
            entry["die_error"] = err
            all_abs.append(abs(err))
        if "air" in ref and name in analysis.get("source_air_temperatures", {}):
            sim_air = analysis["source_air_temperatures"][name]
            err = sim_air - ref["air"]
            entry["air_sim"] = sim_air
            entry["air_ref"] = ref["air"]
            entry["air_error"] = err
            all_abs.append(abs(err))
        if entry:
            errors[name] = entry

    rmse = float(np.sqrt(np.mean(np.array(all_abs)**2))) if all_abs else 0.0
    max_err = float(max(all_abs)) if all_abs else 0.0

    return dict(
        reference=calibration_cfg.get("reference", ""),
        errors=errors,
        rmse=rmse,
        max_abs_error=max_err,
    )


def print_calibration_report(cal: dict):
    """Print calibration comparison table."""
    if not cal or not cal.get("errors"):
        return
    print()
    print("  " + "-" * 70)
    print(f"  CALIBRATION vs: {cal['reference']}")
    print("  " + "-" * 70)
    print(f"  {'Component':<12s}  {'Type':<5s}  {'Sim':>7s}  {'Ref':>7s}  {'Error':>7s}")
    for name, e in cal["errors"].items():
        if "die_error" in e:
            print(f"  {name:<12s}  {'die':<5s}  {e['die_sim']:>6.1f}C  "
                  f"{e['die_ref']:>6.1f}C  {e['die_error']:>+6.1f}C")
        if "air_error" in e:
            print(f"  {name:<12s}  {'air':<5s}  {e['air_sim']:>6.1f}C  "
                  f"{e['air_ref']:>6.1f}C  {e['air_error']:>+6.1f}C")
    print(f"  RMSE = {cal['rmse']:.1f} C   Max |error| = {cal['max_abs_error']:.1f} C")
    print("  " + "-" * 70)


# ---------------------------------------------------------------------------
#  Report printing
# ---------------------------------------------------------------------------

def print_report(result: dict, analysis: dict):
    env = result["env"]
    T_amb = env["ambient_temperature"]

    print("\n" + "=" * 70)
    print("  THERMAL SIMULATION REPORT")
    print("=" * 70)
    print(f"  Ambient temperature:    {T_amb:.1f} °C")
    print(f"  Max air temperature:    {analysis['T_max']:.1f} °C  "
          f"(+{analysis['T_max'] - T_amb:.1f} °C)")
    print(f"  Avg air temperature:    {analysis['T_avg_fluid']:.1f} °C")
    hx, hy = analysis["hotspot_position"]
    print(f"  Hotspot location:       x={hx*1000:.1f} mm, y={hy*1000:.1f} mm")

    # Component temperatures
    print()
    print("  Component temperatures (die / air):")
    for name in analysis["source_die_temperatures"]:
        t_die = analysis["source_die_temperatures"][name]
        t_air = analysis["source_air_temperatures"][name]
        r_th = analysis["thermal_resistance"].get(name, float("nan"))
        # Find the heat source for R_th_interface
        hs_obj = None
        for hs in result["heat_sources"]:
            if hs.name == name:
                hs_obj = hs; break
        r_th_if = getattr(hs_obj, 'cooler_thermal_resistance', 0.0) if hs_obj else 0.0
        print(f"    {name:16s}  die={t_die:.1f}°C  air={t_air:.1f}°C  "
              f"R_th_sys={r_th*1000:.1f} mK/W  "
              f"R_th_cooler={r_th_if*1000:.0f} mK/W")

    # Fan configuration + flow rates
    print()
    print("  Fan configuration:")
    fan_rates = analysis.get("fan_flow_rates", {})
    for f in result["fans"]:
        status = "ON" if f.enabled else "OFF"
        rate = fan_rates.get(f.name, {})
        cfm = rate.get("cfm", 0)
        print(f"    {f.name:20s}  {f.mode:8s}  {f.speed_m_per_s:.1f} m/s  "
              f"[{status}]  {cfm:.1f} CFM")

    # Energy balance
    eb = analysis.get("energy_balance", {})
    if eb:
        print()
        print("  Energy balance:")
        print(f"    Heat input:           {eb['Q_in_W']:>8.1f} W")
        print(f"    Exhaust convection:   {eb['Q_exhaust_W']:>8.1f} W")
        q_wc = eb.get('Q_wall_conv_W', 0)
        q_wh = eb.get('Q_wall_htc_W', 0)
        if q_wc > 0.5:
            print(f"    Wall conv. leakage:   {q_wc:>8.1f} W")
        if q_wh > 0.1:
            print(f"    Wall HTC loss:        {q_wh:>8.1f} W")
        if q_wc <= 0.5 and q_wh <= 0.1:
            print(f"    Case wall loss:       {eb['Q_walls_W']:>8.1f} W")
        q_solid = eb.get('Q_solid_W', 0)
        if abs(q_solid) > 0.1:
            print(f"    Solid absorption:     {q_solid:>8.1f} W")
        print(f"    Total output:         {eb['Q_total_out_W']:>8.1f} W")
        print(f"    Imbalance:            {eb['imbalance_pct']:>8.1f} %")

    # Peclet number
    pe = analysis.get("peclet_stats", {})
    if pe:
        print()
        print(f"  Peclet number:  mean={pe['Pe_mean']:.1f}  "
              f"median={pe['Pe_median']:.1f}  max={pe['Pe_max']:.1f}")

    # Chamber stats
    if analysis.get("chamber_stats"):
        print()
        print("  Chamber temperatures:")
        for name, cs in analysis["chamber_stats"].items():
            print(f"    {name:24s}  max={cs['T_max']:.1f}°C  "
                  f"avg={cs['T_avg']:.1f}°C  min={cs['T_min']:.1f}°C")

    # Warnings
    if analysis.get("warnings"):
        print()
        print("  [!] SANITY CHECK WARNINGS:")
        for w in analysis["warnings"]:
            print(f"    - {w}")

    print(f"\n  Solve time: {result['elapsed_s']:.2f} s")
    print("=" * 70)


def comparison_table(results_analyses, labels):
    print("\n" + "=" * 100)
    print("  FAN CONFIGURATION COMPARISON")
    print("=" * 100)
    source_names = list(results_analyses[0][1]["source_die_temperatures"].keys()) if results_analyses else []

    header = f"  {'Config':<30s} {'T_max':>7s} {'T_avg':>7s}"
    for sn in source_names:
        header += f" {sn:>10s}"
    header += "  Imbal%"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for label, (_, ana) in zip(labels, results_analyses):
        row = f"  {label:<30s} {ana['T_max']:>6.1f}C {ana['T_avg_fluid']:>6.1f}C"
        for sn in source_names:
            t = ana["source_die_temperatures"].get(sn, float("nan"))
            row += f" {t:>9.1f}C"
        imb = ana.get("energy_balance", {}).get("imbalance_pct", float("nan"))
        row += f"  {imb:>5.1f}%"
        print(row)
    print("=" * 100)

    T_maxes = [a["T_max"] for _, a in results_analyses]
    best = int(np.argmin(T_maxes))
    print(f"\n  >>> Best config (lowest T_max): {labels[best]}  "
          f"({T_maxes[best]:.1f} °C)")


# ---------------------------------------------------------------------------
#  Transient time-series export & plotting
# ---------------------------------------------------------------------------

def export_timeseries_csv(history: dict, output_path: str):
    keys = list(history.keys())
    n = len(history["time"])
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([history[k][i] for k in keys])
    print(f"  Saved: {output_path}")


def export_per_frame_csv(result: dict, output_dir: str):
    frames = result["frames"]
    grid   = result["grid"]
    u, v   = result["u"], result["v"]
    solid  = result["solid_mask"]
    heat_sources = result["heat_sources"]

    csv_dir = os.path.join(output_dir, "frame_csv")
    os.makedirs(csv_dir, exist_ok=True)

    speed = np.sqrt(u**2 + v**2)
    x_flat = grid.X.ravel()
    y_flat = grid.Y.ravel()
    u_flat = u.ravel()
    v_flat = v.ravel()
    s_flat = speed.ravel()

    for k, (t, T) in enumerate(frames):
        path = os.path.join(csv_dir, f"frame_{k:04d}_t{t:.1f}s.csv")
        T_flat = T.ravel()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["x_m", "y_m", "T_degC", "u_m_s", "v_m_s", "speed_m_s"])
            for row in zip(x_flat, y_flat, T_flat, u_flat, v_flat, s_flat):
                w.writerow([f"{v:.6f}" for v in row])

    summary_path = os.path.join(csv_dir, "frame_summary.csv")
    header = ["frame", "time_s", "T_max_degC", "T_avg_degC"]
    header += [f"{hs.name}_degC" for hs in heat_sources]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k, (t, T) in enumerate(frames):
            fluid_T = T[~solid]
            row = [k, f"{t:.2f}", f"{np.max(fluid_T):.2f}", f"{np.mean(fluid_T):.2f}"]
            for hs in heat_sources:
                i0, i1, j0, j1 = grid.rect_to_indices(*hs.position, *hs.size)
                region = T[j0:j1, i0:i1]
                row.append(f"{np.mean(region):.2f}" if region.size else "NaN")
            w.writerow(row)

    print(f"  Saved {len(frames)} frame CSVs + summary to {csv_dir}/")


def plot_timeseries(history: dict, output_path: str = None):
    t = history["time"]
    keys = [k for k in history if k not in ("time",)]

    fig, ax = plt.subplots(figsize=(10, 5))
    for k in keys:
        style = "--" if k == "T_max" else "-"
        lw = 2.0 if k in ("T_max", "CPU", "GPU") else 1.2
        ax.plot(t, history[k], style, lw=lw, label=k)

    ax.set(xlabel="Time [s]", ylabel="Temperature [°C]",
           title="Temperature vs. Time")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150); print(f"  Saved: {output_path}")
    plt.close(fig)
    return fig
