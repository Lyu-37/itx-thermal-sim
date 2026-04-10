"""
ITX Thermal Simulation — Streamlit Interactive UI (Bilingual EN/ZH)

Usage:
    streamlit run app.py
"""

import json
import os
import sys
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# Ensure core package is importable
sys.path.insert(0, os.path.dirname(__file__))

from core.solver import load_config, run_simulation
from core.analysis import analyze_results, print_report, compute_calibration
from core.visualization import plot_temperature, plot_velocity, plot_streamlines

# ---------------------------------------------------------------------------
#  Translations
# ---------------------------------------------------------------------------

LANG = {
    "en": {
        "page_title": "ITX Thermal Simulator",
        "title": "ITX Thermal Simulator",
        "language": "Language",
        "config": "Configuration",
        "config_file": "Config file",
        "environment": "Environment",
        "ambient_temp": "Ambient temperature (C)",
        "fans": "Fans",
        "heat_sources": "Heat Sources",
        "power_w": "power (W)",
        "speed_ms": "speed (m/s)",
        "grid": "Grid",
        "run": "Run Simulation",
        "thermal_summary": "Thermal Summary",
        "t_max_air": "T_max (air)",
        "t_avg_fluid": "T_avg (fluid)",
        "hotspot": "Hotspot",
        "solve_time": "Solve time",
        "component_temps": "Component Temperatures",
        "die_temp": "Die Temp",
        "air_temp": "Air Temp",
        "r_th_sys": "System R_th",
        "r_th_cooler": "Cooler R_th",
        "chamber_temps": "Chamber Temperatures",
        "visualization": "Visualization",
        "temperature": "Temperature",
        "velocity": "Velocity",
        "streamlines": "Streamlines",
        "fan_config": "Fan Configuration",
        "energy_balance": "Energy Balance",
        "heat_input": "Heat input",
        "exhaust_conv": "Exhaust convection",
        "wall_conv": "Wall conv. leakage",
        "wall_htc": "Wall HTC loss",
        "solid_absorb": "Solid absorption",
        "total_output": "Total output",
        "imbalance": "Imbalance",
        "diagnostics": "Diagnostics",
        "peclet": "Peclet number",
        "warnings": "Warnings",
        "no_warnings": "No warnings.",
        "adjust_msg": "Adjust parameters in the sidebar and click **Run Simulation** to start.",
        "calibration": "Calibration",
        "cal_ref": "Reference",
        "cal_component": "Component",
        "cal_type": "Type",
        "cal_sim": "Simulated",
        "cal_measured": "Measured",
        "cal_error": "Error",
        "cal_rmse": "RMSE",
        "on": "ON",
        "off": "OFF",
        "name": "Name",
        "mode": "Mode",
        "speed": "Speed (m/s)",
        "status": "Status",
        "flow_cfm": "Flow (CFM)",
        "avg": "avg",
        "min": "min",
        "max": "max",
    },
    "zh": {
        "page_title": "ITX 散热仿真器",
        "title": "ITX 散热仿真器",
        "language": "语言 Language",
        "config": "配置",
        "config_file": "配置文件",
        "environment": "环境参数",
        "ambient_temp": "环境温度 (°C)",
        "fans": "风扇",
        "heat_sources": "热源",
        "power_w": "功率 (W)",
        "speed_ms": "转速 (m/s)",
        "grid": "网格",
        "run": "运行仿真",
        "thermal_summary": "温度概览",
        "t_max_air": "最高温度 (空气)",
        "t_avg_fluid": "平均温度 (流体)",
        "hotspot": "热点位置",
        "solve_time": "求解耗时",
        "component_temps": "元件温度",
        "die_temp": "芯片结温",
        "air_temp": "空气温度",
        "r_th_sys": "系统热阻",
        "r_th_cooler": "散热器热阻",
        "chamber_temps": "腔体温度",
        "visualization": "可视化",
        "temperature": "温度场",
        "velocity": "速度场",
        "streamlines": "流线图",
        "fan_config": "风扇配置",
        "energy_balance": "能量平衡",
        "heat_input": "热量输入",
        "exhaust_conv": "排风对流散热",
        "wall_conv": "壁面对流泄漏",
        "wall_htc": "壁面传热损失",
        "solid_absorb": "固体吸热",
        "total_output": "总散热量",
        "imbalance": "不平衡度",
        "diagnostics": "诊断信息",
        "peclet": "佩克莱数",
        "warnings": "警告",
        "no_warnings": "无警告。",
        "adjust_msg": "在侧边栏调整参数，然后点击 **运行仿真** 开始。",
        "calibration": "校准对比",
        "cal_ref": "参考数据",
        "cal_component": "元件",
        "cal_type": "类型",
        "cal_sim": "仿真值",
        "cal_measured": "实测值",
        "cal_error": "误差",
        "cal_rmse": "均方根误差",
        "on": "开",
        "off": "关",
        "name": "名称",
        "mode": "模式",
        "speed": "风速 (m/s)",
        "status": "状态",
        "flow_cfm": "风量 (CFM)",
        "avg": "平均",
        "min": "最低",
        "max": "最高",
    },
}


def t(key: str) -> str:
    """Get translated string for current language."""
    lang = st.session_state.get("lang", "en")
    return LANG.get(lang, LANG["en"]).get(key, key)


# ---------------------------------------------------------------------------
#  Page config
# ---------------------------------------------------------------------------

st.set_page_config(page_title="ITX Thermal Simulator", layout="wide")

# ---------------------------------------------------------------------------
#  Sidebar: language + config + parameter overrides
# ---------------------------------------------------------------------------

lang_choice = st.sidebar.radio(
    "Language / 语言", ["English", "中文"], horizontal=True,
    key="lang_radio")
st.session_state["lang"] = "en" if lang_choice == "English" else "zh"

st.title(t("title"))

st.sidebar.header(t("config"))

config_dir = os.path.join(os.path.dirname(__file__), "config")
config_files = sorted([f for f in os.listdir(config_dir) if f.endswith(".json")])
selected_config = st.sidebar.selectbox(
    t("config_file"), config_files,
    index=config_files.index("fractal_ridge.json")
    if "fractal_ridge.json" in config_files else 0)
cfg_path = os.path.join(config_dir, selected_config)
cfg = load_config(cfg_path)

# --- Environment overrides ---
st.sidebar.subheader(t("environment"))
T_amb = st.sidebar.slider(
    t("ambient_temp"), 15.0, 45.0,
    float(cfg["environment"]["ambient_temperature"]), 0.5)
cfg["environment"]["ambient_temperature"] = T_amb

# --- Fan controls ---
st.sidebar.subheader(t("fans"))
for i, fan_cfg in enumerate(cfg.get("fans", [])):
    col1, col2 = st.sidebar.columns([3, 1])
    with col1:
        speed = st.slider(
            f"{fan_cfg['name']} {t('speed_ms')}",
            0.0, 6.0, float(fan_cfg["speed_m_per_s"]), 0.1,
            key=f"fan_speed_{i}")
        cfg["fans"][i]["speed_m_per_s"] = speed
    with col2:
        enabled = st.checkbox(
            t("on"), value=fan_cfg.get("enabled", True),
            key=f"fan_en_{i}")
        cfg["fans"][i]["enabled"] = enabled

# --- Heat source overrides ---
st.sidebar.subheader(t("heat_sources"))
for i, hs_cfg in enumerate(cfg.get("heat_sources", [])):
    power = st.sidebar.slider(
        f"{hs_cfg['name']} {t('power_w')}",
        0.0, 800.0, float(hs_cfg["power_watts"]), 5.0,
        key=f"hs_power_{i}")
    cfg["heat_sources"][i]["power_watts"] = power

# --- Grid resolution ---
st.sidebar.subheader(t("grid"))
nx = st.sidebar.number_input("nx", 40, 300, int(cfg["grid"]["nx"]), 10)
ny = st.sidebar.number_input("ny", 30, 200, int(cfg["grid"]["ny"]), 5)
cfg["grid"]["nx"] = nx
cfg["grid"]["ny"] = ny

# --- Run button ---
run_clicked = st.sidebar.button(
    t("run"), type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
#  Main area: run solver + display results
# ---------------------------------------------------------------------------

if run_clicked:
    with st.spinner("..." if st.session_state["lang"] == "en" else "..."):
        result = run_simulation(cfg, quiet=True)
        analysis = analyze_results(result)
    st.session_state["result"] = result
    st.session_state["analysis"] = analysis

if "result" in st.session_state:
    result = st.session_state["result"]
    analysis = st.session_state["analysis"]
    env = result["env"]
    T_amb_val = env["ambient_temperature"]

    # --- Stats panel ---
    st.subheader(t("thermal_summary"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("t_max_air"), f"{analysis['T_max']:.1f} °C",
              delta=f"+{analysis['T_max'] - T_amb_val:.1f}")
    c2.metric(t("t_avg_fluid"), f"{analysis['T_avg_fluid']:.1f} °C")
    hx, hy = analysis["hotspot_position"]
    c3.metric(t("hotspot"), f"({hx*1000:.0f}, {hy*1000:.0f}) mm")
    c4.metric(t("solve_time"), f"{result['elapsed_s']:.3f} s")

    # --- Component temperatures (die + air clearly separated) ---
    st.subheader(t("component_temps"))
    comp_cols = st.columns(len(analysis["source_die_temperatures"]))
    for col, name in zip(comp_cols, analysis["source_die_temperatures"]):
        t_die = analysis["source_die_temperatures"][name]
        t_air = analysis["source_air_temperatures"][name]
        r_th_sys = analysis["thermal_resistance"].get(name, float("nan"))
        hs_obj = None
        for hs in result["heat_sources"]:
            if hs.name == name:
                hs_obj = hs
                break
        r_th_cooler = getattr(hs_obj, 'cooler_thermal_resistance', 0.0) if hs_obj else 0.0

        col.metric(f"{name} ({t('die_temp')})", f"{t_die:.1f} °C",
                   delta=f"+{t_die - T_amb_val:.1f}")
        col.caption(
            f"{t('air_temp')}: {t_air:.1f} °C\n\n"
            f"{t('r_th_sys')}: {r_th_sys*1000:.0f} mK/W | "
            f"{t('r_th_cooler')}: {r_th_cooler*1000:.0f} mK/W")

    # --- Chamber temperatures ---
    if analysis.get("chamber_stats"):
        st.subheader(t("chamber_temps"))
        ch_cols = st.columns(len(analysis["chamber_stats"]))
        for col, (name, cs) in zip(ch_cols, analysis["chamber_stats"].items()):
            col.metric(name, f"{t('max')} {cs['T_max']:.1f} °C")
            col.caption(f"{t('avg')} {cs['T_avg']:.1f} °C  /  "
                        f"{t('min')} {cs['T_min']:.1f} °C")

    # --- Energy Balance + Diagnostics ---
    st.subheader(t("energy_balance"))
    eb = analysis.get("energy_balance", {})
    if eb:
        e1, e2, e3 = st.columns(3)
        e1.metric(t("heat_input"), f"{eb['Q_in_W']:.0f} W")
        e2.metric(t("total_output"), f"{eb['Q_total_out_W']:.0f} W")
        imb = eb['imbalance_pct']
        e3.metric(t("imbalance"), f"{imb:.1f} %",
                  delta=None,
                  delta_color="inverse" if abs(imb) < 10 else "off")

        with st.expander(t("diagnostics")):
            dcols = st.columns(4)
            dcols[0].metric(t("exhaust_conv"), f"{eb['Q_exhaust_W']:.1f} W")
            q_wc = eb.get('Q_wall_conv_W', 0)
            dcols[1].metric(t("wall_conv"), f"{q_wc:.1f} W")
            q_wh = eb.get('Q_wall_htc_W', 0)
            dcols[2].metric(t("wall_htc"), f"{q_wh:.1f} W")
            q_s = eb.get('Q_solid_W', 0)
            dcols[3].metric(t("solid_absorb"), f"{q_s:.1f} W")

            pe = analysis.get("peclet_stats", {})
            if pe:
                st.caption(
                    f"{t('peclet')}: mean={pe['Pe_mean']:.1f}  "
                    f"median={pe['Pe_median']:.1f}  max={pe['Pe_max']:.0f}")

    # --- Warnings ---
    warnings = analysis.get("warnings", [])
    if warnings:
        st.subheader(t("warnings"))
        for w in warnings:
            st.warning(w)

    # --- Calibration ---
    cal_cfg = result.get("calibration")
    if cal_cfg:
        cal = compute_calibration(analysis, cal_cfg,
                                  env["ambient_temperature"])
        if cal and cal.get("errors"):
            st.subheader(t("calibration"))
            st.caption(f"{t('cal_ref')}: {cal['reference']}")
            cal_rows = []
            for name, e in cal["errors"].items():
                if "die_error" in e:
                    cal_rows.append({
                        t("cal_component"): name,
                        t("cal_type"): t("die_temp"),
                        t("cal_sim"): f"{e['die_sim']:.1f}",
                        t("cal_measured"): f"{e['die_ref']:.1f}",
                        t("cal_error"): f"{e['die_error']:+.1f}",
                    })
                if "air_error" in e:
                    cal_rows.append({
                        t("cal_component"): name,
                        t("cal_type"): t("air_temp"),
                        t("cal_sim"): f"{e['air_sim']:.1f}",
                        t("cal_measured"): f"{e['air_ref']:.1f}",
                        t("cal_error"): f"{e['air_error']:+.1f}",
                    })
            st.table(cal_rows)
            st.caption(f"{t('cal_rmse')}: {cal['rmse']:.1f} °C")

    # --- Plot tabs ---
    st.subheader(t("visualization"))
    tab1, tab2, tab3 = st.tabs([t("temperature"), t("velocity"), t("streamlines")])

    with tab1:
        fig = plot_temperature(result, close=False)
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        fig = plot_velocity(result, close=False)
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        fig = plot_streamlines(result, close=False)
        st.pyplot(fig)
        plt.close(fig)

    # --- Fan configuration table with CFM ---
    st.subheader(t("fan_config"))
    fan_rates = analysis.get("fan_flow_rates", {})
    fan_data = []
    for f in result["fans"]:
        rate = fan_rates.get(f.name, {})
        cfm = rate.get("cfm", 0)
        fan_data.append({
            t("name"): f.name,
            t("mode"): f.mode,
            t("speed"): f"{f.speed_m_per_s:.1f}",
            t("status"): t("on") if f.enabled else t("off"),
            t("flow_cfm"): f"{cfm:.1f}",
        })
    st.table(fan_data)

else:
    st.info(t("adjust_msg"))
