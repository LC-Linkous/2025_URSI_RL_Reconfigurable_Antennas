##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'ui/polar.py'
#   Renders a node's radiation pattern as two principal-plane polar
#   plots (elevation cut and azimuth cut) to a base64 PNG. Used both as
#   an inline thumbnail next to the 3D scene and full-size in the
#   Patterns tab. Falls back to a drawn ideal cone outline when the node
#   has no measured pattern.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import base64
import io

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

MAIN_BACKGROUND_COLOR = "#E0E0FF"
DEPTH_DB = 30.0  # radial dynamic range shown below the peak


def _polar_axis(fig, pos, ang_deg, gain_dbi, peak, title, color,
                depth_db=DEPTH_DB):
    ax = fig.add_subplot(pos, projection="polar")
    floor = peak - depth_db
    r = np.clip(gain_dbi, floor, None) - floor
    ang = np.radians(ang_deg)
    ax.plot(ang, r, color=color, lw=1.5)
    ax.fill(ang, r, color=color, alpha=0.18)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(135)
    ticks = np.linspace(0, depth_db, 4)
    ax.set_rticks(ticks)
    ax.set_yticklabels([f"{peak - depth_db + t:.0f}" for t in ticks],
                       fontsize=6)
    ax.set_title(title, fontsize=9, pad=10)
    ax.tick_params(labelsize=7)
    return ax


def _auto_depth(gain_dbi, peak, default=DEPTH_DB):
    """Pick a radial dynamic range. For a near-omni cut (tiny spread) a
    30 dB scale hides the shape, so zoom in to the actual variation."""
    spread = float(peak - np.min(gain_dbi))
    if spread < 3.0:
        return max(2.0, round(spread + 1.0))
    return default


def render_pattern_png(pattern, name, color="tab:blue",
                       width_px=640, height_px=320, dpi=100,
                       auto_zoom=True):
    """Two principal great-circle cuts through the beam peak
    (elevation, azimuth), with 0° at the peak, matching the cone
    placeholder's orientation."""
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi,
                 tight_layout=True)
    fig.patch.set_facecolor(MAIN_BACKGROUND_COLOR)
    peak = pattern.peak_gain_dbi
    el_a, el_g = pattern.principal_cut("elevation")
    az_a, az_g = pattern.principal_cut("azimuth")
    el_depth = _auto_depth(el_g, peak) if auto_zoom else DEPTH_DB
    az_depth = _auto_depth(az_g, peak) if auto_zoom else DEPTH_DB
    _polar_axis(fig, 121, el_a, el_g, peak,
                f"{name} elevation plane\nHPBW {pattern.hpbw_theta:.0f}°",
                color, depth_db=el_depth)
    az_note = "  (near-omni)" if (peak - np.min(az_g)) < 3 else ""
    _polar_axis(fig, 122, az_a, az_g, peak,
                f"{name} azimuth plane{az_note}\nHPBW {pattern.hpbw_phi:.0f}°",
                color, depth_db=az_depth)
    fig.suptitle(f"{name}: peak {peak:.1f} dBi", fontsize=10)
    return _fig_to_png(fig)


def render_cone_placeholder_png(name, hpbw, color="tab:blue",
                                width_px=640, height_px=320, dpi=100):
    """When a node has no measured pattern, show the ideal cone as a
    pair of polar wedges so the panel always has something to display."""
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi,
                 tight_layout=True)
    fig.patch.set_facecolor(MAIN_BACKGROUND_COLOR)
    # synthesize the analytic main-lobe shape for both planes
    ang = np.linspace(-180, 180, 361)
    from sim.link_budget import gain_at, peak_gain_dbi
    peak = peak_gain_dbi(hpbw)
    g = np.array([gain_at(hpbw, abs(a)) for a in ang])
    _polar_axis(fig, 121, ang, g, peak,
                f"{name} elevation (ideal)\nHPBW {hpbw:.0f}°", color)
    _polar_axis(fig, 122, ang, g, peak,
                f"{name} azimuth (ideal)\nHPBW {hpbw:.0f}°", color)
    fig.suptitle(f"{name}: ideal cone (no pattern loaded)", fontsize=10)
    return _fig_to_png(fig)


def render_pattern_base64(pattern, name, **kw):
    """render_pattern_png(), base64-encoded."""
    return base64.b64encode(render_pattern_png(pattern, name, **kw)
                            ).decode("ascii")


def render_cone_placeholder_base64(name, hpbw, **kw):
    """render_cone_placeholder_png(), base64-encoded."""
    return base64.b64encode(render_cone_placeholder_png(name, hpbw, **kw)
                            ).decode("ascii")


def _fig_to_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    return buf.getvalue()
