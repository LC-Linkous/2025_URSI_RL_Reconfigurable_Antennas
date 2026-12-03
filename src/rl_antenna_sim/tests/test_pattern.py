##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_pattern.py'
#   Radiation-pattern parsing, interpolation, principal-plane cuts
#   (full 360 stitching + loop closure), and integration with the
#   antenna gain / link budget. Exercises both a synthetic grid and
#   the real sample CSV under tests/data/.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np
import pytest

from sim.antenna import Antenna
from sim.link_budget import antenna_gain, gain_at


# ---- parsing & interpolation (synthetic, fast/deterministic) ----

def test_parses_and_peak_is_at_origin(synthetic_pattern):
    p = synthetic_pattern
    assert abs(p.gain_at_offsets(0, 0) - p.peak_gain_dbi) < 1e-6


def test_interpolation_between_samples(synthetic_pattern):
    p = synthetic_pattern
    g = p.gain_at_offsets(0, 5)         # between 0 and 10 deg samples
    assert p.gain_at_offsets(0, 10) < g < p.gain_at_offsets(0, 0)


def test_full_planes_span_360_and_close(synthetic_pattern):
    p = synthetic_pattern
    for ang, gain in (p.elevation_plane(), p.azimuth_plane()):
        assert ang.max() - ang.min() >= 359.0
        assert abs((ang[0] % 360) - (ang[-1] % 360)) < 1e-6
        assert abs(gain[0] - gain[-1]) < 1e-6


def test_elevation_plane_mirrors_half_sphere(synthetic_pattern):
    # theta spans only 0..180; the full vertical plane comes from
    # stitching two half-planes, so ~twice the theta sample count
    ang, _ = synthetic_pattern.elevation_plane()
    assert len(ang) >= 2 * len(synthetic_pattern.theta) - 1


# ---- integration with antenna gain ----

def test_pattern_drives_antenna_gain(synthetic_pattern):
    a = Antenna("t", (0, 0, 5), hpbw=15)
    g_cone = antenna_gain(a, 0.0)
    a.set_pattern(synthetic_pattern)
    assert abs(antenna_gain(a, 0.0) - synthetic_pattern.peak_gain_dbi) < 1e-6
    assert a.effective_hpbw == synthetic_pattern.hpbw
    a.set_pattern(None)                 # revert restores the cone
    assert a.pattern is None
    assert abs(antenna_gain(a, 0.0) - g_cone) < 1e-6


def test_auto_calibrate_makes_link_feasible(env, synthetic_pattern):
    env.rx.set_pattern(synthetic_pattern)
    env.auto_calibrate_sensitivity(margin_db=6.0)
    assert env.link_feasible()


# ---- real sample data (skips if the file is absent) ----

def test_sample_pattern_parses(sample_pattern):
    p = sample_pattern
    assert p.peak_gain_dbi > -50
    assert len(p.phi) > 1 and len(p.theta) > 1
    # peak lookup is self-consistent
    assert abs(p.gain_at_offsets(0, 0) - p.peak_gain_dbi) < 1e-6


def test_sample_pattern_cuts_close(sample_pattern):
    for ang, gain in (sample_pattern.elevation_plane(),
                      sample_pattern.azimuth_plane()):
        assert abs((ang[0] % 360) - (ang[-1] % 360)) < 1e-6
        assert abs(gain[0] - gain[-1]) < 1e-6


def test_wrap_handles_duplicated_seam():
    # HFSS-style grids include both -180 and 180 (same direction)
    from sim.pattern import _wrap_to
    phi = np.arange(-180, 181, 2.0)
    assert _wrap_to(181.0, phi) == pytest.approx(-179.0)
    assert _wrap_to(-181.0, phi) == pytest.approx(179.0)
    assert _wrap_to(540.0, phi) == pytest.approx(-180.0)


def test_wrap_handles_open_seam():
    # grids that stop one step short of the turn (-180..178)
    from sim.pattern import _wrap_to
    phi = np.arange(-180, 180, 2.0)
    assert _wrap_to(181.0, phi) == pytest.approx(-179.0)


def test_cone_hpbw_edit_does_not_clobber_pattern(synthetic_pattern):
    a = Antenna("t", (0, 0, 5), hpbw=15)
    a.set_pattern(synthetic_pattern)
    a.hpbw = 30.0                      # user edits the cone field
    assert a.hpbw == synthetic_pattern.hpbw
    a.set_pattern(None)
    assert a.hpbw == 30.0              # the edit applies after revert


# ---------------- 3-D lookup and principal-cut HPBW ----------------

def _write_pattern(path, fn, dphi=2, dtheta=2):
    with open(path, "w") as f:
        f.write("Phi[deg],Theta[deg],dB(GainTotal)\n")
        for p in range(-180, 181, dphi):
            for t in range(0, 181, dtheta):
                f.write(f"{p},{t},{fn(np.radians(p), np.radians(t)):.5f}\n")
    from sim.pattern import RadiationPattern
    return RadiationPattern.from_csv(str(path))


@pytest.fixture
def elliptical_pattern(tmp_path):
    """Peak on +z; HPBW 40 deg along pattern x, 20 deg along pattern y.
    Pattern x is the mount's pan direction and pattern y its tilt."""
    def g(ph, th):
        a = np.degrees(th)
        return 10.0 - 12.0 * ((a * np.cos(ph) / 40.0) ** 2 +
                              (a * np.sin(ph) / 20.0) ** 2)
    return _write_pattern(tmp_path / "ellipse.csv", g)


@pytest.fixture
def endfire_pattern(tmp_path):
    """Peak on the equator at phi = 0 (along pattern +x), symmetric
    rolloff of 0.01 dB/deg^2 with angle from the peak."""
    def g(ph, th):
        c = np.clip(np.sin(th) * np.cos(ph), -1, 1)
        return 10.0 - 0.01 * np.degrees(np.arccos(c)) ** 2
    return _write_pattern(tmp_path / "endfire.csv", g)


def _point_with_offset(env, d_pan=0.0, d_tilt=0.0):
    env.reset()
    p, t = env.rx_ctl._required_angles()
    env.rx.pan, env.rx.tilt = p + d_pan, t + d_tilt
    return env.status()["rx_gain_dbi"]


def test_principal_hpbw_of_elliptical_beam(elliptical_pattern):
    assert elliptical_pattern.hpbw_phi == pytest.approx(40.0, abs=1.0)
    assert elliptical_pattern.hpbw_theta == pytest.approx(20.0, abs=1.0)
    assert elliptical_pattern.hpbw == pytest.approx(20.0, abs=1.0)


def test_3d_lookup_sees_beam_asymmetry(env_factory, elliptical_pattern):
    env = env_factory()
    env.rx.set_pattern(elliptical_pattern)
    peak = _point_with_offset(env)
    pan_off = _point_with_offset(env, d_pan=10)
    tilt_off = _point_with_offset(env, d_tilt=10)
    assert peak == pytest.approx(10.0, abs=0.05)
    # 10 deg off in the wide (pan) plane: -12*(10/40)^2 = -0.75 dB
    assert pan_off == pytest.approx(10.0 - 0.75, abs=0.2)
    # 10 deg off in the narrow (tilt) plane: -12*(10/20)^2 = -3 dB
    assert tilt_off == pytest.approx(10.0 - 3.0, abs=0.2)


def test_off_pole_peak_is_put_on_boresight(env_factory, endfire_pattern):
    env = env_factory()
    env.rx.set_pattern(endfire_pattern)
    assert _point_with_offset(env) == pytest.approx(10.0, abs=0.05)
    # symmetric beam: same loss for the same off-axis angle either way
    for dp, dt in ((20, 0), (-20, 0), (0, 20), (0, -20)):
        assert _point_with_offset(env, dp, dt) == pytest.approx(
            10.0 - 0.01 * 20 ** 2, abs=0.3)


def test_principal_cuts_close_and_start_at_peak(sample_pattern):
    for plane in ("elevation", "azimuth"):
        ang, g = sample_pattern.principal_cut(plane)
        assert ang[0] == 0.0 and ang[-1] == pytest.approx(360.0)
        assert g[0] == pytest.approx(sample_pattern.peak_gain_dbi)
        assert g[-1] == pytest.approx(g[0])


def test_sample_pattern_hpbw_is_two_sided(sample_pattern):
    # peak near theta = 0: the old one-sided measurement gave 42 / 360
    assert 80 < sample_pattern.hpbw_theta < 110
    assert 65 < sample_pattern.hpbw_phi < 95


def test_contiguous_hpbw_matches_cone_model():
    from sim.pattern import _contiguous_hpbw
    ang = np.arange(0, 360.25, 0.5)
    off = np.minimum(ang, 360 - ang)
    g = np.array([gain_at(20.0, a) for a in off])
    assert _contiguous_hpbw(ang, g) == pytest.approx(20.0, abs=0.1)
