##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'sim/pattern.py'
#   Measured/simulated radiation pattern loaded from a CSV of
#   (phi, theta, gain_dBi) over a sphere — e.g. an HFSS gain export.
#   Provides bilinear gain interpolation at any off-axis angle pair so
#   the link budget can use a real pattern (sidelobes and all) instead
#   of the analytic cone model. Also derives peak gain and principal-
#   plane HPBW for display and for the fallback cone geometry.
#
#   Angle convention (matches sim/antenna.py boresight = local +Y):
#     The antenna's own (phi, theta) sphere is mapped so that the beam
#     peak sits along the boresight. We index the pattern by the
#     direction to the target expressed in the antenna's local frame,
#     decomposed into an azimuth-like and elevation-like angle.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np


class RadiationPattern:
    def __init__(self, phi_deg, theta_deg, gain_grid, source="pattern"):
        """phi_deg: 1D array of phi samples (deg, typically -180..180)
        theta_deg: 1D array of theta samples (deg, typically 0..180)
        gain_grid: 2D array shape (len(theta), len(phi)) in dBi
        """
        self.phi = np.asarray(phi_deg, dtype=float)
        self.theta = np.asarray(theta_deg, dtype=float)
        self.G = np.asarray(gain_grid, dtype=float)
        self.source = source
        if self.G.shape != (len(self.theta), len(self.phi)):
            raise ValueError(
                f"gain grid {self.G.shape} doesn't match "
                f"(theta,phi)=({len(self.theta)},{len(self.phi)})")
        self._finalize()

    # ---------- construction ----------

    @classmethod
    def from_csv(cls, path, source=None):
        """Parse a 3-column CSV: phi, theta, gain(dBi). Header optional.
        Column names containing 'phi'/'theta'/'gain' are auto-detected;
        otherwise the first three columns are taken in order."""
        rows = _read_numeric_csv(path)
        phi_col, theta_col, gain_col = _identify_columns(path, rows)
        phi_vals = rows[:, phi_col]
        theta_vals = rows[:, theta_col]
        gain_vals = rows[:, gain_col]

        phi = np.unique(phi_vals)
        theta = np.unique(theta_vals)
        if len(phi) * len(theta) != len(rows):
            raise ValueError(
                "CSV is not a complete phi x theta grid "
                f"({len(phi)}x{len(theta)} != {len(rows)} rows). "
                "Expected one gain value per (phi, theta) pair.")
        # build grid (theta rows, phi cols)
        pi = {v: i for i, v in enumerate(phi)}
        ti = {v: i for i, v in enumerate(theta)}
        G = np.full((len(theta), len(phi)), np.nan)
        for p, t, g in zip(phi_vals, theta_vals, gain_vals):
            G[ti[t], pi[p]] = g
        if np.isnan(G).any():
            raise ValueError("CSV grid has missing (phi, theta) entries.")
        import os
        return cls(phi, theta, G,
                   source=source or os.path.basename(path))

    def _finalize(self):
        # peak and its direction
        ti, pi = np.unravel_index(np.argmax(self.G), self.G.shape)
        self.peak_gain_dbi = float(self.G[ti, pi])
        self.peak_phi = float(self.phi[pi])
        self.peak_theta = float(self.theta[ti])
        # principal-plane HPBW around the peak
        self.hpbw_theta = self._hpbw_along(axis="theta")
        self.hpbw_phi = self._hpbw_along(axis="phi")
        # a single representative HPBW for the fallback cone: the
        # tighter of the two principal planes (what bounds the main beam)
        self.hpbw = float(min(self.hpbw_theta, self.hpbw_phi))

    def _hpbw_along(self, axis):
        """Half-power beamwidth (deg) in a principal cut through the peak."""
        g0 = self.peak_gain_dbi
        ti, pi = self._peak_idx()
        if axis == "theta":
            ang = self.theta
            cut = self.G[:, pi]
        else:
            ang = self.phi
            cut = self.G[ti, :]
        above = ang[cut >= g0 - 3.0]
        if len(above) < 2:
            return float(ang.max() - ang.min())
        return float(above.max() - above.min())

    def _peak_idx(self):
        ti, pi = np.unravel_index(np.argmax(self.G), self.G.shape)
        return ti, pi

    # ---------- gain lookup for the RL / link budget ----------

    def gain_at_offsets(self, az_off_deg, el_off_deg):
        """Gain (dBi) for a direction that is az_off in the azimuth-like
        plane and el_off in the elevation-like plane, RELATIVE TO THE
        BEAM PEAK. (0, 0) returns the peak gain.

        We translate offsets into the pattern's own (phi, theta) by
        anchoring (0,0) at (peak_phi, peak_theta) and adding the
        offsets, then bilinearly interpolate, wrapping phi.
        """
        phi_q = _wrap_to(self.peak_phi + az_off_deg, self.phi)
        theta_q = float(np.clip(self.peak_theta + el_off_deg,
                                self.theta.min(), self.theta.max()))
        return self._bilinear(phi_q, theta_q)

    def gain_at(self, off_axis_deg):
        """Single-angle convenience: gain at a total off-axis angle,
        split evenly so the link budget can call it like the analytic
        model. Uses the elevation-like plane (usually the directional
        one). For asymmetric patterns prefer gain_at_offsets."""
        return self.gain_at_offsets(0.0, off_axis_deg)

    def _bilinear(self, phi_q, theta_q):
        phi, theta, G = self.phi, self.theta, self.G
        # locate bracketing indices
        pi = int(np.clip(np.searchsorted(phi, phi_q) - 1, 0, len(phi) - 2))
        ti = int(np.clip(np.searchsorted(theta, theta_q) - 1, 0,
                         len(theta) - 2))
        p0, p1 = phi[pi], phi[pi + 1]
        t0, t1 = theta[ti], theta[ti + 1]
        fp = 0.0 if p1 == p0 else (phi_q - p0) / (p1 - p0)
        ft = 0.0 if t1 == t0 else (theta_q - t0) / (t1 - t0)
        g00, g01 = G[ti, pi], G[ti, pi + 1]
        g10, g11 = G[ti + 1, pi], G[ti + 1, pi + 1]
        top = g00 * (1 - fp) + g01 * fp
        bot = g10 * (1 - fp) + g11 * fp
        return float(top * (1 - ft) + bot * ft)

    # ---------- principal-plane cuts for the polar plots ----------

    def elevation_cut(self):
        """Raw (theta, gain) along theta at the peak phi (half-plane,
        theta 0..180). Kept for reference / tests."""
        _, pi = self._peak_idx()
        return self.theta.copy(), self.G[:, pi].copy()

    def azimuth_cut(self):
        """Raw (phi, gain) along phi at the peak theta — the full
        horizontal plane (phi already spans the circle)."""
        ti, _ = self._peak_idx()
        return self.phi.copy(), self.G[ti, :].copy()

    def elevation_plane(self):
        """Full vertical-plane pattern as (angle_deg, gain_dbi) ready to
        plot on a 360° polar axis.

        Theta only spans 0..180 (one half-plane), so the complete
        vertical plane is built by walking theta 0->180 at the peak phi,
        then theta 180->0 at the opposite phi (peak_phi + 180). The two
        halves meet at theta=0 (straight up) and theta=180 (straight
        down). The first point is repeated at the end to close the curve.
        """
        ti, pi = self._peak_idx()
        opp_phi = _wrap_to(self.phi[pi] + 180.0, self.phi)
        pi_opp = int(np.argmin(np.abs(self.phi - opp_phi)))
        near = self.G[:, pi]          # theta 0..180 at peak phi
        far = self.G[:, pi_opp]       # theta 0..180 at opposite phi
        # angle around the vertical circle: 0..180 going down the near
        # side, then 180..360 coming back up the far side
        ang_near = self.theta                         # 0..180
        ang_far = 360.0 - self.theta[::-1]            # 180..360
        ang = np.concatenate([ang_near, ang_far])
        gain = np.concatenate([near, far[::-1]])
        return _close_loop(ang, gain)

    def azimuth_plane(self):
        """Full horizontal-plane pattern as (angle_deg, gain_dbi) on a
        360° polar axis, with the loop closed."""
        ti, _ = self._peak_idx()
        ang = self.phi.copy()
        gain = self.G[ti, :].copy()
        # shift phi from -180..180 into 0..360 for a clean polar sweep
        ang = (ang + 360.0) % 360.0
        order = np.argsort(ang)
        return _close_loop(ang[order], gain[order])

    def summary(self):
        return (f"{self.source}: peak {self.peak_gain_dbi:.2f} dBi, "
                f"HPBW {self.hpbw_theta:.0f}° (el) x {self.hpbw_phi:.0f}° (az)")


# ---------------- CSV helpers ----------------

def _read_numeric_csv(path):
    """Read a CSV into a float array, skipping a header row if present."""
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip().replace("\r", "")
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            try:
                rows.append([float(x) for x in parts[:3]])
            except ValueError:
                continue  # header or non-numeric line
    if not rows:
        raise ValueError("No numeric rows found in CSV.")
    return np.asarray(rows, dtype=float)


def _identify_columns(path, rows):
    """Return (phi_col, theta_col, gain_col). Uses header names if
    available, else assumes column order phi, theta, gain."""
    header = None
    with open(path, "r") as f:
        first = f.readline().strip().replace("\r", "").lower()
    if any(c.isalpha() for c in first):
        header = [h.strip() for h in first.split(",")]
    if header and len(header) >= 3:
        def find(key, default):
            for i, h in enumerate(header[:3]):
                if key in h:
                    return i
            return default
        return find("phi", 0), find("theta", 1), find("gain", 2)
    return 0, 1, 2


def _close_loop(ang, gain):
    """Repeat the first sample at the end so a polar curve closes
    without a gap between the last and first points."""
    if len(ang) and (ang[0] % 360) != (ang[-1] % 360):
        ang = np.concatenate([ang, [ang[0] + 360.0]])
        gain = np.concatenate([gain, [gain[0]]])
    return ang, gain


def _wrap_to(value, samples):
    """Wrap an angle into the periodic range covered by `samples`
    (assumes phi-like samples spanning ~360°)."""
    lo, hi = samples.min(), samples.max()
    span = hi - lo
    if span <= 0:
        return lo
    # treat as periodic with period = span + one step (samples are
    # endpoints of a full turn, e.g. -180..180)
    step = (hi - lo) / (len(samples) - 1)
    period = span + step
    return ((value - lo) % period) + lo
