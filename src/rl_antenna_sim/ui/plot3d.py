##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'ui/plot3d.py'
#   Renders the two-antenna scene (panels, boresights, HPBW cones,
#   line-of-sight) with matplotlib's Agg backend and returns base64
#   PNGs for display in a Flet Image control.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import base64
import io

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

# palette (matches ui/app.py)
MAIN_BACKGROUND_COLOR = "#E0E0FF"
LINK_UP_COLOR = "#2E8B57"
LINK_DOWN_COLOR = "#B22222"


class SceneRenderer:
    def __init__(self, env, width_px=760, height_px=560, dpi=100):
        self.env = env
        self.figure = Figure(figsize=(width_px / dpi, height_px / dpi),
                             dpi=dpi, tight_layout=True)
        self.figure.patch.set_facecolor(MAIN_BACKGROUND_COLOR)
        self.ax = self.figure.add_subplot(111, projection="3d")

    def _draw_antenna(self, ant, aligned, cone_len=12.0):
        # travel range for any unlocked linear axis
        for ax in ant.movable_axes():
            lim = ant.linear_limits[ax]
            lo = ant.base_position.copy()
            hi = ant.base_position.copy()
            lo[ax] -= lim
            hi[ax] += lim
            self.ax.plot([lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]],
                         color="gray", lw=1, alpha=0.6, linestyle=":")
        # panel
        X, Y, Z = ant.panel_mesh()
        self.ax.plot_surface(X, Y, Z, color=ant.color, alpha=0.6)
        # center point + boresight line
        bs = ant.boresight()
        p = ant.position
        end = p + bs * (cone_len * 0.55)
        self.ax.scatter(*p, color=ant.color, s=40)
        self.ax.plot([p[0], end[0]], [p[1], end[1]], [p[2], end[2]],
                     color="black", lw=1.5)
        # HPBW cone wireframe (ring + spokes), green when on target
        cone_color = LINK_UP_COLOR if aligned else ant.color
        ring = ant.cone_rings(cone_len)
        self.ax.plot(ring[:, 0], ring[:, 1], ring[:, 2],
                     color=cone_color, alpha=0.5)
        for i in range(0, len(ring), 4):
            q = ring[i]
            self.ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]],
                         color=cone_color, alpha=0.25)
        self.ax.text(p[0], p[1], p[2] + 1.5, ant.name, fontsize=9)

    def render_png(self, episode=None, step=None, epsilon=None):
        env = self.env
        ax = self.ax
        ax.clear()

        st = env.status()
        self._draw_antenna(env.tx, st["tx_aligned"])
        self._draw_antenna(env.rx, st["rx_aligned"])

        # line of sight between the nodes
        t, r = env.tx.position, env.rx.position
        los_color = LINK_UP_COLOR if st["link_up"] else LINK_DOWN_COLOR
        ax.plot([t[0], r[0]], [t[1], r[1]], [t[2], r[2]],
                linestyle="--", color=los_color, lw=1.8)

        # axes/limits sized to the geometry
        lo = [min(t[i], r[i]) - 12 for i in range(3)]
        hi = [max(t[i], r[i]) + 12 for i in range(3)]
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(max(0, lo[2]), hi[2])
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        scn = st.get("scenario", "search")
        if scn == "track":
            scn = f"track/{st.get('drift_mode', 'beam')} drift"
        sns = st.get("sensing", "error")
        sns_label = {"error": "pointing error",
                     "encoder": "blind (encoder)",
                     "encoder_signal": "blind (encoder + signal)"
                     }.get(sns, sns)
        head = "LINK UP" if st["link_up"] else "searching..."
        title = f"{head}    [{scn} · {sns_label}]"
        sub = (f"Pr {st['pr_dbm']:6.1f} dBm (sens {st['sensitivity_dbm']:.0f}, "
               f"margin {st['margin_db']:+.1f} dB)\n"
               f"TX err {st['tx_error']:5.1f}°   RX err {st['rx_error']:5.1f}°"
               f"   d {st['distance_m']:.1f} m")
        if episode is not None:
            sub += f"   |  ep {episode}"
            if step is not None:
                sub += f", step {step}"
        if epsilon is not None:
            sub += f"   ε={epsilon:.3f}"
        ax.set_title(f"{title}\n{sub}", fontsize=10,
                     color=los_color if st["link_up"] else "black")

        buf = io.BytesIO()
        self.figure.savefig(buf, format="png",
                            facecolor=self.figure.get_facecolor())
        return buf.getvalue()

    def render_base64(self, episode=None, step=None, epsilon=None):
        """As render_png(), base64-encoded (used by the run export)."""
        png = self.render_png(episode=episode, step=step, epsilon=epsilon)
        return base64.b64encode(png).decode("ascii")
