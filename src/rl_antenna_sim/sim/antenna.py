##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'sim/antenna.py'
#   Antenna node: position, pan/tilt orientation, HPBW cone geometry.
#   Replaces the empty nodes/tx_node.py / rx_node.py stubs.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np


def _rot_x(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_z(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Antenna:
    """A panel antenna with a conical (HPBW) radiation pattern.

    Convention (matches the original wx GUI's plane drawing):
      - The panel lies in the local XZ plane; the boresight (normal)
        points along local +Y.
      - `pan`  rotates about the global Z axis (azimuth).
      - `tilt` rotates about the local X axis (elevation).
    """

    def __init__(self, name, position, pan=0.0, tilt=0.0, hpbw=15.0,
                 pan_limits=(-180.0, 180.0), tilt_limits=(-90.0, 90.0),
                 linear_limits=(0.0, 0.0, 0.0),
                 tx_power_dbm=10.0, sensitivity_dbm=-30.0,
                 panel_w=2.0, panel_h=1.5, color="tab:blue"):
        self.name = name
        self.position = np.asarray(position, dtype=float)
        self.base_position = self.position.copy()
        self.pan = float(pan)
        self.tilt = float(tilt)
        self.hpbw = float(hpbw)          # full apex angle, degrees
        self.pan_limits = tuple(pan_limits)
        self.tilt_limits = tuple(tilt_limits)
        # +/- travel from base_position per axis; 0 = axis locked
        # (the original wx GUI's "Linear Movement Limits")
        self.linear_limits = tuple(float(v) for v in linear_limits)
        self.tx_power_dbm = float(tx_power_dbm)
        self.sensitivity_dbm = float(sensitivity_dbm)
        self.panel_w = panel_w
        self.panel_h = panel_h
        self.color = color
        # optional measured/simulated radiation pattern. When set, the
        # link budget uses it instead of the analytic cone gain, and the
        # node's effective HPBW is taken from the pattern's main lobe.
        self.pattern = None

    def set_pattern(self, pattern):
        """Attach a RadiationPattern (or None to revert to the cone).

        On attach, the node's HPBW is taken from the pattern's main lobe
        (for the fallback cone drawing); on revert, the original cone
        HPBW is restored."""
        if pattern is not None:
            if self.pattern is None:
                self._cone_hpbw = self.hpbw  # remember the analytic value
            self.hpbw = pattern.hpbw
        else:
            if getattr(self, "_cone_hpbw", None) is not None:
                self.hpbw = self._cone_hpbw
        self.pattern = pattern

    @property
    def effective_hpbw(self):
        return self.pattern.hpbw if self.pattern is not None else self.hpbw

    # ---------------- orientation ----------------

    def rotation(self):
        """World rotation matrix for the panel (pan about Z, then tilt)."""
        return _rot_z(self.pan) @ _rot_x(self.tilt)

    def boresight(self):
        """Unit vector along the antenna's main beam."""
        return self.rotation() @ np.array([0.0, 1.0, 0.0])

    def rotate(self, d_pan=0.0, d_tilt=0.0):
        """Apply a rotation step, respecting this node's rotational limits.

        A pan axis whose limits span the full circle wraps around
        (continuous rotation); otherwise the angle is clamped.
        """
        lo, hi = self.pan_limits
        if hi - lo >= 360.0:
            self.pan = (self.pan + d_pan + 180.0) % 360.0 - 180.0
        else:
            self.pan = float(np.clip(self.pan + d_pan, lo, hi))
        self.tilt = float(np.clip(self.tilt + d_tilt, *self.tilt_limits))

    def move(self, dx=0.0, dy=0.0, dz=0.0):
        """Translate, clamped to +/- linear_limits around base_position."""
        delta = np.array([dx, dy, dz], dtype=float)
        for i in range(3):
            lim = self.linear_limits[i]
            lo = self.base_position[i] - lim
            hi = self.base_position[i] + lim
            self.position[i] = float(np.clip(self.position[i] + delta[i],
                                             lo, hi))

    def set_base_position(self, x, y, z):
        """Move the node's home position (and snap to it)."""
        self.base_position = np.array([x, y, z], dtype=float)
        self.position[:] = self.base_position

    def movable_axes(self):
        return [i for i in range(3) if self.linear_limits[i] > 0]

    def randomize_orientation(self, rng=None):
        rng = rng or np.random.default_rng()
        self.pan = float(rng.uniform(*self.pan_limits))
        self.tilt = float(rng.uniform(*self.tilt_limits))
        # random offset on any unlocked linear axis
        for i in self.movable_axes():
            lim = self.linear_limits[i]
            self.position[i] = self.base_position[i] + rng.uniform(-lim, lim)

    # ---------------- link geometry ----------------

    def pointing_error_to(self, target_pos):
        """Angle (deg) between the boresight and the line to `target_pos`."""
        v = np.asarray(target_pos, dtype=float) - self.position
        n = np.linalg.norm(v)
        if n == 0:
            return 0.0
        cos_a = np.clip(np.dot(self.boresight(), v / n), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_a)))

    def illuminates(self, target_pos):
        """True if `target_pos` falls inside this antenna's HPBW cone."""
        return self.pointing_error_to(target_pos) <= self.hpbw / 2.0

    # ---------------- drawing helpers ----------------

    def panel_mesh(self):
        """(X, Y, Z) meshgrid of the rotated panel for plot_surface."""
        w2, h2 = self.panel_w / 2.0, self.panel_h / 2.0
        x = np.array([-w2, w2])
        z = np.array([-h2, h2])
        X, Z = np.meshgrid(x, z)
        Y = np.zeros_like(X)
        pts = self.rotation() @ np.vstack([X.ravel(), Y.ravel(), Z.ravel()])
        pts = pts + self.position.reshape(3, 1)
        shape = X.shape
        return (pts[0].reshape(shape), pts[1].reshape(shape), pts[2].reshape(shape))

    def cone_rings(self, length, n_points=24):
        """Base-circle points of the HPBW cone, for wireframe drawing."""
        radius = length * np.tan(np.radians(self.hpbw / 2.0))
        ang = np.linspace(0, 2 * np.pi, n_points)
        circle = np.vstack([radius * np.cos(ang),
                            np.full_like(ang, length),
                            radius * np.sin(ang)])
        pts = self.rotation() @ circle + self.position.reshape(3, 1)
        return pts.T  # (n_points, 3)
