"""
ITX Thermal Simulation — main entry point.

Supports both steady-state and transient modes.

Usage:
    python main.py                         # default sample_case.json
    python main.py config/my_case.json     # custom config
"""

import sys
import os

from core.solver import load_config, run_simulation, run_transient
from core.analysis import (analyze_results, print_report,
                           export_timeseries_csv, export_per_frame_csv,
                           plot_timeseries)
from core.visualization import (plot_temperature, plot_velocity, plot_streamlines,
                                create_transient_animation,
                                create_transient_velocity_animation,
                                create_streamline_animation,
                                save_frame_pngs)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("config", "sample_case.json")
    print(f"Config: {config_path}")
    cfg = load_config(config_path)
    os.makedirs("outputs", exist_ok=True)

    transient_enabled = cfg.get("transient", {}).get("enabled", False)

    if transient_enabled:
        print("\n=== TRANSIENT MODE ===")
        result = run_transient(cfg)

        # Analyse final state
        analysis = analyze_results(result)
        print_report(result, analysis)

        # Static plots of final state
        print("\nGenerating static plots ...")
        plot_temperature(result, output_path="outputs/temperature_final.png",
                         title="Final Temperature (Steady State)")
        plot_velocity(result, output_path="outputs/velocity.png")
        plot_streamlines(result, output_path="outputs/streamlines.png")

        # Time-series CSV (summary)
        print("\nExporting time-series ...")
        export_timeseries_csv(result["history"], "outputs/timeseries.csv")
        plot_timeseries(result["history"], "outputs/timeseries.png")

        # Per-frame PNG + CSV
        print("\nExporting per-frame data ...")
        save_frame_pngs(result, "outputs")
        export_per_frame_csv(result, "outputs")

        # Animations
        print("\nGenerating animations ...")
        create_transient_animation(result, "outputs", fps=8)
        create_transient_velocity_animation(result, "outputs", fps=8)
        create_streamline_animation(result, "outputs", fps=8)

    else:
        print("\n=== STEADY-STATE MODE ===")
        result = run_simulation(cfg)
        analysis = analyze_results(result)
        print_report(result, analysis)

        print("\nGenerating plots ...")
        plot_temperature(result, output_path="outputs/temperature.png")
        plot_velocity(result, output_path="outputs/velocity.png")
        plot_streamlines(result, output_path="outputs/streamlines.png")

    print("\nAll outputs saved to outputs/ directory.")


if __name__ == "__main__":
    main()
