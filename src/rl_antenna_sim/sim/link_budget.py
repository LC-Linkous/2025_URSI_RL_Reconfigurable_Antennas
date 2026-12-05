##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'sim/link_budget.py'
#   RF link budget: Friis free-space path loss plus a Gaussian
#   (parabolic-in-dB) beam rolloff derived from each antenna's HPBW,
#   or a loaded radiation pattern when one is attached.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np

C = 299_792_458.0  # m/s

# analytic-beam surrogate (see gain_at): where the parabolic main lobe
# stops, and how fast gain keeps falling past it
SIDELOBE_FLOOR_DB = 30.0
OFF_LOBE_TAPER_DB_PER_DEG = 0.05


def peak_gain_dbi(hpbw_deg):
    """Approximate boresight gain of a symmetric pencil beam.

    Uses the classic G ~ 41253 / (theta_az * theta_el) directivity
    estimate for a beam with equal azimuth/elevation HPBW.
    """
    hpbw_deg = max(float(hpbw_deg), 0.5)
    return 10.0 * np.log10(41253.0 / (hpbw_deg * hpbw_deg))


def gain_at(hpbw_deg, off_axis_deg, floor_db=SIDELOBE_FLOOR_DB):
    """Gain (dBi) at an off-axis angle.

    Inside the main lobe: parabolic-in-dB model -12*(theta/HPBW)^2,
    giving exactly -3 dB at theta = HPBW/2. Past the point where that
    would hit the sidelobe floor, the gain keeps decreasing very gently
    (a shallow linear taper) rather than going perfectly flat. The real
    pattern has structured sidelobes; this smooth surrogate keeps a
    weak but non-zero gradient everywhere, which is what lets a
    signal-strength-only ("blind") agent climb toward the beam from
    anywhere instead of getting stuck on a flat plateau.
    """
    g0 = peak_gain_dbi(hpbw_deg)
    hp = max(hpbw_deg, 0.5)
    rolloff = 12.0 * (off_axis_deg / hp) ** 2
    if rolloff <= floor_db:
        return g0 - rolloff
    # beyond the floor: continue dropping ~0.05 dB per extra degree
    extra_deg = off_axis_deg - hp * np.sqrt(floor_db / 12.0)
    return g0 - floor_db - OFF_LOBE_TAPER_DB_PER_DEG * extra_deg


def antenna_gain(antenna, off_axis_deg):
    """Gain (dBi) at an off-axis angle from boresight.

    Angle-only, so for a loaded pattern this follows the elevation
    principal cut. The link budget uses antenna_gain_toward(), which
    sees the pattern's full 3-D shape.
    """
    if antenna.pattern is not None:
        return antenna.pattern.gain_at(off_axis_deg)
    return gain_at(antenna.hpbw, off_axis_deg)


def antenna_gain_toward(antenna, target_pos):
    """Gain (dBi) of `antenna` toward the point `target_pos`.

    With a loaded pattern the direction is expressed in the antenna's
    local frame and looked up in 3-D, so a pattern that is wider in one
    plane than the other (or has asymmetric sidelobes) gives different
    gains for the same off-axis angle in different directions. Without
    a pattern the analytic cone depends only on the off-axis angle.
    """
    if antenna.pattern is not None:
        v = np.asarray(target_pos, dtype=float) - antenna.position
        return antenna.pattern.gain_local(antenna.rotation().T @ v)
    return gain_at(antenna.hpbw, antenna.pointing_error_to(target_pos))


class LinkBudget:
    def __init__(self, freq_ghz=5.8):
        self.freq_ghz = float(freq_ghz)

    @property
    def wavelength_m(self):
        return C / (self.freq_ghz * 1e9)

    def fspl_db(self, distance_m):
        d = max(float(distance_m), 0.1)
        return 20.0 * np.log10(4.0 * np.pi * d / self.wavelength_m)

    def received_power_dbm(self, tx, rx):
        """Pr = Pt + Gt(theta_t) + Gr(theta_r) - FSPL(d).

        tx/rx are Antenna objects. Each gain is that node's gain toward
        the other node: from its loaded pattern (full 3-D lookup) if
        present, else the analytic cone at its pointing error.
        """
        d = float(np.linalg.norm(rx.position - tx.position))
        gt = antenna_gain_toward(tx, rx.position)
        gr = antenna_gain_toward(rx, tx.position)
        return tx.tx_power_dbm + gt + gr - self.fspl_db(d)

    def budget(self, tx, rx):
        """Full breakdown for display/logging."""
        d = float(np.linalg.norm(rx.position - tx.position))
        et = tx.pointing_error_to(rx.position)
        er = rx.pointing_error_to(tx.position)
        gt = antenna_gain_toward(tx, rx.position)
        gr = antenna_gain_toward(rx, tx.position)
        fspl = self.fspl_db(d)
        pr = tx.tx_power_dbm + gt + gr - fspl
        return {
            "distance_m": d, "fspl_db": fspl,
            "tx_gain_dbi": gt, "rx_gain_dbi": gr,
            "tx_error_deg": et, "rx_error_deg": er,
            "pr_dbm": pr, "sensitivity_dbm": rx.sensitivity_dbm,
            "margin_db": pr - rx.sensitivity_dbm,
            "link_up": pr >= rx.sensitivity_dbm,
        }
