##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_antenna.py'
#   Antenna geometry: boresight convention, pointing error, pan
#   wrap/clamp, and linear movement limits.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np

from sim.antenna import Antenna


def test_boresight_convention():
    a = Antenna("t", (0, 0, 5))
    assert np.allclose(a.boresight(), [0, 1, 0])
    a.pan, a.tilt = 90, 0
    assert np.allclose(a.boresight(), [-1, 0, 0], atol=1e-9)
    a.pan, a.tilt = 0, 90
    assert np.allclose(a.boresight(), [0, 0, 1], atol=1e-9)


def test_pointing_error():
    a = Antenna("t", (0, 0, 5))
    assert abs(a.pointing_error_to((0, 10, 5))) < 1e-9
    assert abs(a.pointing_error_to((10, 0, 5)) - 90) < 1e-9


def test_pan_wraps_when_full_circle():
    a = Antenna("t", (0, 0, 0), pan=175, pan_limits=(-180, 180))
    a.rotate(d_pan=10)
    assert abs(a.pan - (-175)) < 1e-9


def test_pan_clamps_when_limited():
    a = Antenna("t", (0, 0, 0), pan=85, pan_limits=(-90, 90))
    a.rotate(d_pan=10)
    assert a.pan == 90


def test_move_respects_linear_limits():
    a = Antenna("t", (0, 0, 5), linear_limits=(0, 0, 3))
    a.move(dz=10)
    assert a.position[2] == 8
    a.move(dx=5)
    assert a.position[0] == 0  # x axis locked


def test_movable_axes_reports_unlocked():
    a = Antenna("t", (0, 0, 5), linear_limits=(0, 4, 0))
    assert a.movable_axes() == [1]
