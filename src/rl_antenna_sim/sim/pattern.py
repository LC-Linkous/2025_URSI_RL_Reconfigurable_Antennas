##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'sim/pattern.py'
#   Measured/simulated radiation pattern loaded from a CSV of
#   (phi, theta, gain_dBi) over a sphere — e.g. an HFSS gain export.
#   Provides gain in any 3-D direction (bilinear over the phi/theta
#   grid) so the link budget can use the real pattern, sidelobes and
#   asymmetry included, instead of the analytic cone. Also derives
#   peak gain and the HPBW of the two principal cuts through the peak.
#
#   Frames:
#     Pattern frame : the CSV's own (x, y, z); theta from +z, phi from
#                     +x toward +y (standard spherical, as HFSS uses).
#     Antenna frame : sim/antenna.py local axes; panel in local XZ,
#                     boresight along local +Y.
#   The mapping between them is fixed so the pattern's PEAK points
#   along the antenna boresight: first local (x, y, z) -> pattern
#   (x, -z, y), which sends boresight to pattern +z (the natural
#   normal of a patch modelled in the XY plane), then the minimal
#   rotation from +z to the peak direction. For a patch whose peak is
#   at theta ~ 0 this is nearly the identity "panel normal = +z" map;
#   for any other pattern it still puts the main beam on boresight.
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
        """Parse a 3-column CSV file: phi, theta, gain(dBi). Header
        optional. Column names containing 'phi'/'theta'/'gain' are
        auto-detected; otherwise the first three columns are taken in
        order."""
        import os
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            text = f.read()
        return cls.from_csv_text(text, source=source or
                                 os.path.basename(path))

    @classmethod
    def from_csv_bytes(cls, data, source="pattern.csv"):
        """As from_csv(), from the file's raw bytes (e.g. what a browser
        file picker hands over, where there is no path)."""
        return cls.from_csv_text(
            data.decode("utf-8-sig", errors="replace"), source=source)

    @classmethod
    def from_csv_text(cls, text, source="pattern.csv"):
        """As from_csv(), from the file's text."""
        lines = text.splitlines()
        rows = _read_numeric_csv(lines)
        phi_col, theta_col, gain_col = _identify_columns(lines, rows)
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
        return cls(phi, theta, G, source=source)

    def _finalize(self):
        # peak and its direction
        ti, pi = np.unravel_index(np.argmax(self.G), self.G.shape)
        self.peak_gain_dbi = float(self.G[ti, pi])
        self.peak_phi = float(self.phi[pi])
        self.peak_theta = float(self.theta[ti])
        # principal-plane HPBW around the peak
        self._build_frame()
        # principal-cut HPBWs in the antenna's mount frame: "theta" = the
        # elevation cut (the plane swept by tilting), "phi" = the
        # azimuth cut (swept by panning). Names kept for compatibility.
        self.hpbw_theta = _contiguous_hpbw(*self.principal_cut("elevation"))
        self.hpbw_phi = _contiguous_hpbw(*self.principal_cut("azimuth"))
        # a single representative HPBW for the fallback cone: the
        # tighter of the two principal planes (what bounds the main beam)
        self.hpbw = float(min(self.hpbw_theta, self.hpbw_phi))

    def _build_frame(self):
        """Precompute the antenna-local -> pattern-frame rotation."""
        th, ph = np.radians(self.peak_theta), np.radians(self.peak_phi)
        self._peak_vec = np.array([np.sin(th) * np.cos(ph),
                                   np.sin(th) * np.sin(ph), np.cos(th)])
        # local (x, y, z) -> pattern (x, -z, y): boresight -> +z
        m_fix = np.array([[1.0, 0.0, 0.0],
                          [0.0, 0.0, -1.0],
                          [0.0, 1.0, 0.0]])
        A = _rotation_z_to(self._peak_vec) @ m_fix
        self._local_to_pattern = A
        # principal-cut tangents at the peak, defined by the MOUNT so
        # they stay meaningful when the peak sits at a pole (where the
        # pattern's own phi direction is arbitrary):
        #   elevation: local +Z (tilting up), azimuth: local +X (panning)
        self._e_el = A @ np.array([0.0, 0.0, 1.0])
        self._e_az = A @ np.array([1.0, 0.0, 0.0])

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
        """Gain at an off-axis angle along the elevation principal cut.
        Kept for callers that only have an angle; the link budget uses
        gain_local() with the full 3-D direction."""
        t = np.radians(off_axis_deg)
        return self.gain_pattern_dir(self._peak_vec * np.cos(t) +
                                     self._e_el * np.sin(t))

    def gain_local(self, v_local):
        """Gain (dBi) toward a direction given in the ANTENNA's local
        frame (boresight = +Y). Any length; zero vector -> peak."""
        return self.gain_pattern_dir(self._local_to_pattern @
                                     np.asarray(v_local, dtype=float))

    def gain_pattern_dir(self, w):
        """Gain (dBi) toward direction w in the pattern's own frame."""
        n = float(np.linalg.norm(w))
        if n == 0.0:
            return self.peak_gain_dbi
        w = np.asarray(w, dtype=float) / n
        theta = float(np.degrees(np.arccos(np.clip(w[2], -1.0, 1.0))))
        phi = float(np.degrees(np.arctan2(w[1], w[0])))
        return self._bilinear(_wrap_to(phi, self.phi), theta)

    def principal_cut(self, plane, step_deg=0.5):
        """A full great-circle cut through the beam peak, as
        (angle_deg 0..360, gain_dbi) with angle 0 at the peak.

        plane = "elevation": the plane the beam sweeps when the mount
                tilts (positive angle = up);
        plane = "azimuth":   the plane it sweeps when the mount pans.
        Unlike the raw constant-theta ring (azimuth_plane()), these are
        true principal planes even when the peak is near theta = 0."""
        if plane not in ("elevation", "azimuth"):
            raise ValueError(f"unknown plane {plane!r}")
        e = self._e_el if plane == "elevation" else self._e_az
        ang = np.arange(0.0, 360.0 + step_deg / 2, step_deg)
        t = np.radians(ang)
        gain = np.array([self.gain_pattern_dir(self._peak_vec * np.cos(a) +
                                               e * np.sin(a)) for a in t])
        return ang, gain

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


# ---------------- geometry helpers ----------------

def _rotation_z_to(p):
    """Minimal rotation matrix taking +z onto unit vector p."""
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, p))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])   # 180 deg about x
    axis = np.cross(z, p)
    s = float(np.linalg.norm(axis))
    k = axis / s
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _contiguous_hpbw(ang, gain):
    """Width (deg) of the contiguous region around angle 0 (the peak)
    where gain stays within 3 dB of gain[0], with the -3 dB crossings
    linearly interpolated. `ang` runs 0..360 on a closed great circle.
    Returns 360 if the cut never drops 3 dB (omni in that plane)."""
    ref = gain[0] - 3.0
    n = len(ang) - 1                      # last sample repeats the first

    def walk(direction):
        idx = 0
        for k in range(1, n + 1):
            j = (direction * k) % n
            if gain[j] < ref:
                # interpolate between previous sample (idx) and j
                g0, g1 = gain[idx], gain[j]
                frac = (g0 - ref) / (g0 - g1) if g0 != g1 else 0.0
                step = (ang[1] - ang[0])
                return (k - 1 + frac) * step
            idx = j
        return None

    right, left = walk(+1), walk(-1)
    if right is None or left is None:
        return 360.0
    return float(min(right + left, 360.0))


# ---------------- CSV helpers ----------------

def _read_numeric_csv(lines):
    """Parse CSV lines into a float array, skipping a header row if
    present."""
    rows = []
    for line in lines:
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


def _identify_columns(lines, rows):
    """Return (phi_col, theta_col, gain_col). Uses header names if
    available, else assumes column order phi, theta, gain."""
    header = None
    first = next((ln for ln in lines if ln.strip()), "")
    first = first.strip().replace("\r", "").lower()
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
    step = span / (len(samples) - 1)
    if abs(span - 360.0) <= 1e-6 * 360.0:
        # grid includes BOTH ends of the turn (e.g. -180 and 180, as
        # HFSS exports do): those are the same direction, period 360
        period = 360.0
    else:
        # grid covers a full turn minus one step (e.g. -180..178)
        period = span + step
    return ((value - lo) % period) + lo
