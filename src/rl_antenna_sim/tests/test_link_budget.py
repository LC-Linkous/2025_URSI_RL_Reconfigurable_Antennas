##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_link_budget.py'
#   Friis link budget, beam-rolloff gain model, and the off-lobe
#   gradient that makes blind search learnable.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

from sim.antenna import Antenna
from sim.link_budget import (LinkBudget, peak_gain_dbi, gain_at,
                            antenna_gain)


def test_peak_gain_formula():
    assert abs(peak_gain_dbi(15) - 22.63) < 0.1


def test_minus_3db_at_half_hpbw():
    assert abs(gain_at(15, 7.5) - (peak_gain_dbi(15) - 3.0)) < 1e-6


def test_fspl_known_value():
    lb = LinkBudget(5.8)
    # 30 m at 5.8 GHz is ~77.2 dB
    assert abs(lb.fspl_db(30) - 77.2) < 0.3


def test_gain_has_gradient_off_lobe():
    # the gentle off-lobe taper must keep decreasing (no flat plateau),
    # which is what makes blind/encoder search learnable
    assert gain_at(15, 120) < gain_at(15, 60)


def test_aligned_link_is_up(env):
    env.rx.pan, env.rx.tilt = env.rx_ctl._required_angles()
    assert env.link_up()
    assert env.status()["margin_db"] > 0


def test_antenna_gain_falls_back_to_cone():
    a = Antenna("t", (0, 0, 5), hpbw=15)
    assert abs(antenna_gain(a, 0.0) - gain_at(15, 0.0)) < 1e-9
