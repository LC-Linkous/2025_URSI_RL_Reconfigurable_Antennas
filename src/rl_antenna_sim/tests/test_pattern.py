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
