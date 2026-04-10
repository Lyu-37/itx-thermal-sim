"""
Visualization: static plots and animations.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _draw_overlays(ax, result, alpha=0.5):
    """Draw obstacles, partitions, chambers, heat-source outlines, and fan regions."""
    geometry = result["geometry"]

    # Chamber regions (light background)
    _CHAMBER_COLORS = ["#d0e8ff", "#ffe0d0", "#d0ffd0", "#f0d0ff"]
    for idx, ch in enumerate(getattr(geometry, "chambers", [])):
        c = _CHAMBER_COLORS[idx % len(_CHAMBER_COLORS)]
        w = ch.x_range[1] - ch.x_range[0]
        h = ch.y_range[1] - ch.y_range[0]
        rect = Rectangle((ch.x_range[0], ch.y_range[0]), w, h,
                         lw=2, ec=c, fc=c, alpha=0.12, zorder=0)
        ax.add_patch(rect)
        cx = (ch.x_range[0] + ch.x_range[1]) / 2
        cy = ch.y_range[1] - 0.003
        ax.text(cx, cy, ch.name, ha="center", va="top",
                fontsize=7, color="#333", style="italic")

    # Partitions (thick lines with opening gaps)
    for part in getattr(geometry, "partitions", []):
        grid = result["grid"]
        if part.axis == "y":
            ax.axhline(part.position, color="black", lw=2.5, alpha=0.7, zorder=5)
            for op in part.openings:
                ax.plot([op.offset, op.offset + op.length],
                        [part.position, part.position],
                        color="lime", lw=3.5, alpha=0.8, zorder=6)
        else:
            ax.axvline(part.position, color="black", lw=2.5, alpha=0.7, zorder=5)
            for op in part.openings:
                ax.plot([part.position, part.position],
                        [op.offset, op.offset + op.length],
                        color="lime", lw=3.5, alpha=0.8, zorder=6)

    # Obstacles
    for obs in geometry.obstacles:
        rect = Rectangle(obs.position, obs.size[0], obs.size[1],
                         lw=1, ec="gray", fc="gray", alpha=alpha)
        ax.add_patch(rect)
        cx, cy = obs.position[0] + obs.size[0]/2, obs.position[1] + obs.size[1]/2
        ax.text(cx, cy, obs.name, ha="center", va="center",
                fontsize=5, color="white", weight="bold")

    # Heat sources
    for hs in result["heat_sources"]:
        rect = Rectangle(hs.position, hs.size[0], hs.size[1],
                         lw=1.5, ec="red", fc="none", ls="--")
        ax.add_patch(rect)
        cx, cy = hs.position[0] + hs.size[0]/2, hs.position[1] + hs.size[1]/2
        ax.text(cx, cy, f"{hs.name}\n{hs.power_watts}W",
                ha="center", va="center", fontsize=5, color="red")

    # Fans
    for fan in result["fans"]:
        if not fan.enabled:
            continue
        c = "blue" if fan.mode == "intake" else "orange"
        rect = Rectangle(fan.position, fan.size[0], fan.size[1],
                         lw=1.5, ec=c, fc=c, alpha=0.3)
        ax.add_patch(rect)
        cx, cy = fan.position[0] + fan.size[0]/2, fan.position[1] + fan.size[1]/2
        ax.text(cx, cy, fan.name, ha="center", va="center",
                fontsize=4, color=c, weight="bold")


# ---------------------------------------------------------------------------
#  Static plots (unchanged API)
# ---------------------------------------------------------------------------

def plot_temperature(result, output_path=None, title=None, close=True):
    grid, T, env = result["grid"], result["T"], result["env"]
    T_amb = env["ambient_temperature"]

    fig, ax = plt.subplots(figsize=(10, 6))
    vmax = max(T_amb + 1, np.max(T))
    im = ax.pcolormesh(grid.X, grid.Y, T, cmap="hot",
                       vmin=T_amb, vmax=vmax, shading="auto")
    fig.colorbar(im, ax=ax, label="Temperature [°C]")
    _draw_overlays(ax, result, alpha=0.4)
    ax.set(xlim=(0, grid.lx), ylim=(0, grid.ly),
           xlabel="x [m]", ylabel="y [m]", aspect="equal",
           title=title or "Temperature Distribution")
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150); print(f"  Saved: {output_path}")
    if close:
        plt.close(fig)
    return fig


def plot_velocity(result, output_path=None, title=None, close=True):
    grid = result["grid"]
    u, v, solid = result["u"], result["v"], result["solid_mask"]
    speed = np.ma.array(np.sqrt(u**2 + v**2), mask=solid)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(grid.X, grid.Y, speed, cmap="viridis", shading="auto")
    fig.colorbar(im, ax=ax, label="Speed [m/s]")

    sx, sy = max(1, grid.nx // 25), max(1, grid.ny // 18)
    ax.quiver(grid.X[::sy, ::sx], grid.Y[::sy, ::sx],
              u[::sy, ::sx], v[::sy, ::sx],
              color="white", alpha=0.8, headwidth=3, headlength=4)
    _draw_overlays(ax, result, alpha=0.5)
    ax.set(xlim=(0, grid.lx), ylim=(0, grid.ly),
           xlabel="x [m]", ylabel="y [m]", aspect="equal",
           title=title or "Velocity Field")
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150); print(f"  Saved: {output_path}")
    if close:
        plt.close(fig)
    return fig


def plot_streamlines(result, output_path=None, title=None, close=True):
    grid = result["grid"]
    u, v, T, env = result["u"], result["v"], result["T"], result["env"]
    T_amb = env["ambient_temperature"]

    fig, ax = plt.subplots(figsize=(10, 6))
    vmax = max(T_amb + 1, np.max(T))
    ax.pcolormesh(grid.X, grid.Y, T, cmap="coolwarm",
                  vmin=T_amb, vmax=vmax, shading="auto", alpha=0.5)
    speed = np.sqrt(u**2 + v**2)
    lw = 1.5 * speed / max(speed.max(), 1e-6)
    ax.streamplot(grid.x, grid.y, u, v, color="black",
                  linewidth=lw, density=1.5, arrowsize=1)
    _draw_overlays(ax, result, alpha=0.5)
    ax.set(xlim=(0, grid.lx), ylim=(0, grid.ly),
           xlabel="x [m]", ylabel="y [m]", aspect="equal",
           title=title or "Streamlines + Temperature")
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150); print(f"  Saved: {output_path}")
    if close:
        plt.close(fig)
    return fig


def plot_comparison(results_list, labels, output_path=None):
    n = len(results_list)
    T_max = [a["T_max"] for _, a in results_list]
    T_avg = [a["T_avg_fluid"] for _, a in results_list]
    source_names = list(results_list[0][1]["source_temperatures"].keys()) if results_list else []

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(n); w = 0.35
    axes[0].bar(x - w/2, T_max, w, label="T_max", color="red", alpha=0.7)
    axes[0].bar(x + w/2, T_avg, w, label="T_avg", color="steelblue", alpha=0.7)
    axes[0].set(xticks=x, ylabel="Temperature [°C]", title="Overall Comparison")
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[0].legend()

    if source_names:
        ns = len(source_names); w2 = 0.8 / max(ns, 1)
        for k, sn in enumerate(source_names):
            vals = [a["source_temperatures"].get(sn, 0) for _, a in results_list]
            axes[1].bar(x + (k - ns/2 + 0.5)*w2, vals, w2, label=sn, alpha=0.7)
        axes[1].set(xticks=x, ylabel="Temperature [°C]", title="Component Comparison")
        axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        axes[1].legend(fontsize=7)

    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150); print(f"  Saved: {output_path}")
    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
#  Transient animations
# ---------------------------------------------------------------------------

def create_transient_animation(result, output_dir, fps=10):
    """Create temperature-evolution GIF from transient frames."""
    frames = result["frames"]
    grid   = result["grid"]
    env    = result["env"]
    T_amb  = env["ambient_temperature"]

    # Determine global colour range
    T_all = np.array([f[1] for f in frames])
    vmax = max(T_amb + 1, float(np.max(T_all)))

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(grid.X, grid.Y, frames[0][1], cmap="hot",
                       vmin=T_amb, vmax=vmax, shading="auto")
    fig.colorbar(im, ax=ax, label="Temperature [°C]")
    _draw_overlays(ax, result, alpha=0.35)
    ax.set(xlim=(0, grid.lx), ylim=(0, grid.ly),
           xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ttl = ax.set_title("")

    def update(k):
        t, T = frames[k]
        im.set_array(T.ravel())
        Tmax = float(np.max(T[~result["solid_mask"]]))
        ttl.set_text(f"t = {t:.1f} s   |   T_max = {Tmax:.1f} °C")
        return [im, ttl]

    anim = FuncAnimation(fig, update, frames=len(frames),
                         blit=False, interval=1000//fps)
    gif_path = os.path.join(output_dir, "transient_temperature.gif")
    anim.save(gif_path, writer=PillowWriter(fps=fps))
    print(f"  Saved: {gif_path}")

    # Try MP4
    try:
        from matplotlib.animation import FFMpegWriter
        mp4_path = os.path.join(output_dir, "transient_temperature.mp4")
        anim.save(mp4_path, writer=FFMpegWriter(fps=fps))
        print(f"  Saved: {mp4_path}")
    except Exception:
        print("  (ffmpeg not available — MP4 skipped)")

    plt.close(fig)


def create_transient_velocity_animation(result, output_dir, fps=10):
    """Temperature + velocity quiver animation."""
    frames = result["frames"]
    grid   = result["grid"]
    env    = result["env"]
    u, v   = result["u"], result["v"]
    T_amb  = env["ambient_temperature"]

    T_all = np.array([f[1] for f in frames])
    vmax  = max(T_amb + 1, float(np.max(T_all)))

    sx, sy = max(1, grid.nx // 22), max(1, grid.ny // 16)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(grid.X, grid.Y, frames[0][1], cmap="hot",
                       vmin=T_amb, vmax=vmax, shading="auto")
    fig.colorbar(im, ax=ax, label="Temperature [°C]")
    Q = ax.quiver(grid.X[::sy, ::sx], grid.Y[::sy, ::sx],
                  u[::sy, ::sx], v[::sy, ::sx],
                  color="cyan", alpha=0.7, headwidth=3, headlength=4)
    _draw_overlays(ax, result, alpha=0.3)
    ax.set(xlim=(0, grid.lx), ylim=(0, grid.ly),
           xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ttl = ax.set_title("")

    def update(k):
        t, T = frames[k]
        im.set_array(T.ravel())
        Tmax = float(np.max(T[~result["solid_mask"]]))
        ttl.set_text(f"t = {t:.1f} s   |   T_max = {Tmax:.1f} °C")
        return [im, ttl]

    anim = FuncAnimation(fig, update, frames=len(frames),
                         blit=False, interval=1000//fps)
    gif_path = os.path.join(output_dir, "transient_velocity_temp.gif")
    anim.save(gif_path, writer=PillowWriter(fps=fps))
    print(f"  Saved: {gif_path}")

    try:
        from matplotlib.animation import FFMpegWriter
        mp4_path = os.path.join(output_dir, "transient_velocity_temp.mp4")
        anim.save(mp4_path, writer=FFMpegWriter(fps=fps))
        print(f"  Saved: {mp4_path}")
    except Exception:
        pass

    plt.close(fig)


# ---------------------------------------------------------------------------
#  Configuration comparison animation
# ---------------------------------------------------------------------------

def create_comparison_animation(results_analyses, labels, output_dir,
                                hold_seconds=3.0, fps=5):
    """Cycle through configurations in an animated GIF.

    Each config is displayed for *hold_seconds*.
    """
    frames_per = int(hold_seconds * fps)
    total_frames = len(results_analyses) * frames_per

    # Global colour range
    T_amb = results_analyses[0][0]["env"]["ambient_temperature"]
    vmax = max(a["T_max"] for _, a in results_analyses)
    vmax = max(T_amb + 1, vmax)

    grid = results_analyses[0][0]["grid"]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(grid.X, grid.Y,
                       results_analyses[0][0]["T"],
                       cmap="hot", vmin=T_amb, vmax=vmax, shading="auto")
    fig.colorbar(im, ax=ax, label="Temperature [°C]")
    ax.set(xlim=(0, grid.lx), ylim=(0, grid.ly),
           xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ttl = ax.set_title("", fontsize=11)

    # Cache overlay patches per config (draw once per switch)
    drawn_config = [-1]
    overlay_artists = []

    def update(frame_idx):
        ci = frame_idx // frames_per
        ci = min(ci, len(results_analyses) - 1)

        if ci != drawn_config[0]:
            # Remove old overlays
            for a in overlay_artists:
                a.remove()
            overlay_artists.clear()
            drawn_config[0] = ci

            res, ana = results_analyses[ci]
            im.set_array(res["T"].ravel())

            # Draw new overlays
            for obs in res["geometry"].obstacles:
                r = Rectangle(obs.position, obs.size[0], obs.size[1],
                              lw=1, ec="gray", fc="gray", alpha=0.4)
                ax.add_patch(r); overlay_artists.append(r)
            for hs in res["heat_sources"]:
                r = Rectangle(hs.position, hs.size[0], hs.size[1],
                              lw=1.5, ec="red", fc="none", ls="--")
                ax.add_patch(r); overlay_artists.append(r)
            for fan in res["fans"]:
                if not fan.enabled:
                    continue
                c = "blue" if fan.mode == "intake" else "orange"
                r = Rectangle(fan.position, fan.size[0], fan.size[1],
                              lw=1.5, ec=c, fc=c, alpha=0.25)
                ax.add_patch(r); overlay_artists.append(r)

            src_str = "  |  ".join(
                f"{n}: {t:.1f}°C" for n, t in ana["source_temperatures"].items())
            ttl.set_text(f"[{ci+1}/{len(results_analyses)}] {labels[ci]}\n"
                         f"T_max={ana['T_max']:.1f}°C   {src_str}")

        return [im, ttl]

    anim = FuncAnimation(fig, update, frames=total_frames,
                         blit=False, interval=1000//fps)
    gif_path = os.path.join(output_dir, "comparison_animation.gif")
    anim.save(gif_path, writer=PillowWriter(fps=fps))
    print(f"  Saved: {gif_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Per-frame PNG export
# ---------------------------------------------------------------------------

def save_frame_pngs(result, output_dir, fps=None):
    """Save each transient frame as an individual PNG file."""
    frames = result["frames"]
    grid   = result["grid"]
    env    = result["env"]
    T_amb  = env["ambient_temperature"]
    u, v   = result["u"], result["v"]
    solid  = result["solid_mask"]

    frame_dir = os.path.join(output_dir, "frames")
    os.makedirs(frame_dir, exist_ok=True)

    T_all = np.array([f[1] for f in frames])
    vmax = max(T_amb + 1, float(np.max(T_all)))

    sx, sy = max(1, grid.nx // 22), max(1, grid.ny // 16)

    for k, (t, T) in enumerate(frames):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

        # Left: temperature heatmap
        im0 = axes[0].pcolormesh(grid.X, grid.Y, T, cmap="hot",
                                 vmin=T_amb, vmax=vmax, shading="auto")
        fig.colorbar(im0, ax=axes[0], label="Temperature [°C]")
        _draw_overlays(axes[0], result, alpha=0.35)
        Tmax = float(np.max(T[~solid]))
        axes[0].set(xlim=(0, grid.lx), ylim=(0, grid.ly),
                    xlabel="x [m]", ylabel="y [m]", aspect="equal",
                    title=f"Temperature  |  t={t:.1f}s  Tmax={Tmax:.1f}°C")

        # Right: streamlines + temperature
        axes[1].pcolormesh(grid.X, grid.Y, T, cmap="coolwarm",
                           vmin=T_amb, vmax=vmax, shading="auto", alpha=0.5)
        speed = np.sqrt(u**2 + v**2)
        lw = 1.5 * speed / max(speed.max(), 1e-6)
        axes[1].streamplot(grid.x, grid.y, u, v, color="black",
                           linewidth=lw, density=1.4, arrowsize=1)
        _draw_overlays(axes[1], result, alpha=0.35)
        axes[1].set(xlim=(0, grid.lx), ylim=(0, grid.ly),
                    xlabel="x [m]", ylabel="y [m]", aspect="equal",
                    title=f"Streamlines + Temperature  |  t={t:.1f}s")

        fig.tight_layout()
        path = os.path.join(frame_dir, f"frame_{k:04d}_t{t:.1f}s.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)

    print(f"  Saved {len(frames)} frame PNGs to {frame_dir}/")


# ---------------------------------------------------------------------------
#  Streamline animation
# ---------------------------------------------------------------------------

def create_streamline_animation(result, output_dir, fps=8):
    """Streamlines + evolving temperature field animation."""
    frames = result["frames"]
    grid   = result["grid"]
    env    = result["env"]
    u, v   = result["u"], result["v"]
    solid  = result["solid_mask"]
    T_amb  = env["ambient_temperature"]

    T_all = np.array([f[1] for f in frames])
    vmax = max(T_amb + 1, float(np.max(T_all)))

    # Pre-compute streamplot on first call, then only update background colour
    fig, ax = plt.subplots(figsize=(10, 6))

    # Background temperature (will be updated per frame)
    im = ax.pcolormesh(grid.X, grid.Y, frames[0][1], cmap="coolwarm",
                       vmin=T_amb, vmax=vmax, shading="auto", alpha=0.55)
    fig.colorbar(im, ax=ax, label="Temperature [°C]")

    # Static streamlines (velocity field is constant)
    speed = np.sqrt(u**2 + v**2)
    lw = 1.5 * speed / max(speed.max(), 1e-6)
    ax.streamplot(grid.x, grid.y, u, v, color="black",
                  linewidth=lw, density=1.4, arrowsize=1)

    _draw_overlays(ax, result, alpha=0.35)
    ax.set(xlim=(0, grid.lx), ylim=(0, grid.ly),
           xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ttl = ax.set_title("")

    def update(k):
        t, T = frames[k]
        im.set_array(T.ravel())
        Tmax = float(np.max(T[~solid]))
        ttl.set_text(f"Streamlines + Temperature  |  t={t:.1f}s  |  Tmax={Tmax:.1f}°C")
        return [im, ttl]

    anim = FuncAnimation(fig, update, frames=len(frames),
                         blit=False, interval=1000//fps)
    gif_path = os.path.join(output_dir, "transient_streamlines.gif")
    anim.save(gif_path, writer=PillowWriter(fps=fps))
    print(f"  Saved: {gif_path}")

    try:
        from matplotlib.animation import FFMpegWriter
        mp4_path = os.path.join(output_dir, "transient_streamlines.mp4")
        anim.save(mp4_path, writer=FFMpegWriter(fps=fps))
        print(f"  Saved: {mp4_path}")
    except Exception:
        pass

    plt.close(fig)
