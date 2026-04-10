"""
Fan configuration comparison tool with animation output.

V4: Added high/low power variants and physics diagnostics.

Usage:
    python compare.py                         # default base config
    python compare.py config/my_case.json     # custom base
"""

import sys
import os
import copy

from core.solver import load_config, run_simulation
from core.analysis import (analyze_results, print_report, comparison_table,
                           compute_calibration, print_calibration_report)
from core.visualization import (plot_comparison, plot_temperature,
                                create_comparison_animation)


def _scale_fan_speed(fan_cfg: dict, factor: float):
    """Scale both speed_m_per_s and max_cfm by a factor."""
    fan_cfg["speed_m_per_s"] *= factor
    if fan_cfg.get("max_cfm", 0) > 0:
        fan_cfg["max_cfm"] *= factor


def make_variants(base_cfg: dict) -> list:
    """Generate fan-configuration variants from a base config."""
    variants = []

    # 0: baseline
    variants.append(("Baseline (all fans)", copy.deepcopy(base_cfg)))

    # 1: front intake only
    cfg = copy.deepcopy(base_cfg)
    for f in cfg["fans"]:
        if "bottom" in f["name"].lower():
            f["enabled"] = False
    variants.append(("Front intake only", cfg))

    # 2: bottom intake only
    cfg = copy.deepcopy(base_cfg)
    for f in cfg["fans"]:
        if "front" in f["name"].lower() and f["mode"] == "intake":
            f["enabled"] = False
    variants.append(("Bottom intake only", cfg))

    # 3: high speed
    cfg = copy.deepcopy(base_cfg)
    for f in cfg["fans"]:
        _scale_fan_speed(f, 1.5)
    variants.append(("All fans +50% speed", cfg))

    # 4: low speed
    cfg = copy.deepcopy(base_cfg)
    for f in cfg["fans"]:
        _scale_fan_speed(f, 0.6)
    variants.append(("All fans -40% speed", cfg))

    # 5: no exhaust
    cfg = copy.deepcopy(base_cfg)
    for f in cfg["fans"]:
        if f["mode"] == "exhaust":
            f["enabled"] = False
    variants.append(("No exhaust fan", cfg))

    # 6: add top exhaust
    cfg = copy.deepcopy(base_cfg)
    cfg["fans"].append({
        "name": "top_exhaust",
        "position": [0.15, 0.228],
        "size": [0.10, 0.012],
        "direction": [0.0, 1.0],
        "mode": "exhaust",
        "speed_m_per_s": 2.0,
        "enabled": True,
    })
    variants.append(("+ Top exhaust fan", cfg))

    # 7: LOW POWER (200W total: CPU=100, GPU=80, VRM=15, SSD=5)
    cfg = copy.deepcopy(base_cfg)
    power_map = {"CPU": 100, "GPU": 80, "VRM": 15, "SSD": 5}
    for hs in cfg["heat_sources"]:
        if hs["name"] in power_map:
            hs["power_watts"] = power_map[hs["name"]]
    variants.append(("Low power (200W)", cfg))

    # 8: HIGH POWER (1600W: CPU=800, GPU=800)
    cfg = copy.deepcopy(base_cfg)
    power_map = {"CPU": 800, "GPU": 800}
    for hs in cfg["heat_sources"]:
        if hs["name"] in power_map:
            hs["power_watts"] = power_map[hs["name"]]
    variants.append(("High power (1600W)", cfg))

    # 9: 2x fan speed (for sensitivity check)
    cfg = copy.deepcopy(base_cfg)
    for f in cfg["fans"]:
        _scale_fan_speed(f, 2.0)
    variants.append(("All fans 2x speed", cfg))

    return variants


def make_validation_variants(base_cfg: dict) -> list:
    """Generate conservative validation sweep: power x ambient x fan speed."""
    variants = []
    power_combos = [
        ("125W/350W", {"CPU": 125, "GPU": 350}),
        ("180W/450W", {"CPU": 180, "GPU": 450}),
    ]
    ambients = [25.0, 30.0]
    speeds = [2.0, 4.0, 6.0]

    for pwr_label, pwr_map in power_combos:
        for t_amb in ambients:
            for spd in speeds:
                cfg = copy.deepcopy(base_cfg)
                for hs in cfg["heat_sources"]:
                    if hs["name"] in pwr_map:
                        hs["power_watts"] = pwr_map[hs["name"]]
                cfg["environment"]["ambient_temperature"] = t_amb
                for f in cfg["fans"]:
                    if f.get("max_cfm", 0) > 0:
                        # Scale CFM proportionally to speed change
                        ratio = spd / max(f["speed_m_per_s"], 0.1)
                        f["max_cfm"] *= ratio
                    f["speed_m_per_s"] = spd
                label = f"{pwr_label} T={t_amb}C v={spd}m/s"
                variants.append((label, cfg))
    return variants


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fan configuration comparison")
    parser.add_argument("config", nargs="?",
                        default=os.path.join("config", "sample_case.json"))
    parser.add_argument("--validation", action="store_true",
                        help="Run conservative validation sweep")
    parser.add_argument("--calibrate", action="store_true",
                        help="Print calibration error against reference data")
    args = parser.parse_args()

    config_path = args.config
    print(f"Base config: {config_path}")
    base_cfg = load_config(config_path)

    # Force steady-state for comparison runs
    if "transient" in base_cfg:
        base_cfg["transient"]["enabled"] = False

    if args.validation:
        variants = make_validation_variants(base_cfg)
    else:
        variants = make_variants(base_cfg)
    os.makedirs("outputs", exist_ok=True)

    results_analyses = []
    labels = []

    for label, cfg in variants:
        print(f"\n{'='*70}")
        print(f"  Running: {label}")
        print(f"{'='*70}")
        result = run_simulation(cfg)
        analysis = analyze_results(result)
        print_report(result, analysis)

        # Calibration check
        cal_cfg = result.get("calibration") or cfg.get("calibration")
        if args.calibrate and cal_cfg:
            cal = compute_calibration(analysis, cal_cfg,
                                      cfg["environment"]["ambient_temperature"])
            print_calibration_report(cal)

        results_analyses.append((result, analysis))
        labels.append(label)

        safe = label.replace(" ", "_").replace("+", "plus").replace("%", "pct").replace("/", "-")
        plot_temperature(result, output_path=f"outputs/temp_{safe}.png",
                         title=f"Temperature: {label}")

    # Comparison table
    comparison_table(results_analyses, labels)

    # Fan sensitivity check
    print("\n" + "=" * 70)
    print("  FAN SENSITIVITY ANALYSIS")
    print("=" * 70)
    baseline_tmax = results_analyses[0][1]["T_max"]
    for i, (label, (_, ana)) in enumerate(zip(labels, results_analyses)):
        if i == 0:
            continue
        delta_pct = (ana["T_max"] - baseline_tmax) / max(baseline_tmax - 25, 1) * 100
        flag = ""
        if "2x speed" in label and abs(delta_pct) < 10:
            flag = " [!] LOW SENSITIVITY"
        if "exhaust" in label.lower() and "no" not in label.lower() and delta_pct > 0:
            flag = " [!] SUSPICIOUS (adding exhaust increases temp)"
        print(f"  {label:<30s}  ΔT_max = {ana['T_max']-baseline_tmax:>+6.1f}°C  "
              f"({delta_pct:>+5.1f}%){flag}")
    print("=" * 70)

    plot_comparison(results_analyses, labels, output_path="outputs/comparison.png")

    # Comparison animation (just first 7 configs to keep it manageable)
    print("\nGenerating comparison animation ...")
    create_comparison_animation(results_analyses[:7], labels[:7], "outputs",
                                hold_seconds=3.0, fps=5)

    print("\nAll outputs saved to outputs/ directory.")


if __name__ == "__main__":
    main()
