##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_rendering.py'
#   Smoke tests that the matplotlib renderers produce valid PNG bytes
#   for the 3D scene and the principal-plane polar plots, with and
#   without a loaded pattern.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import base64

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _is_png(b64):
    return base64.b64decode(b64)[:8] == PNG_MAGIC


def test_scene_renders(env_factory):
    from ui.plot3d import SceneRenderer
    env = env_factory(rx_lin=(0, 0, 6))
    env.reset()
    b64 = SceneRenderer(env).render_base64(episode=1, step=1, epsilon=0.3)
    assert _is_png(b64)


def test_polar_pattern_renders(synthetic_pattern):
    from ui.polar import render_pattern_base64
    assert _is_png(render_pattern_base64(synthetic_pattern, "RX"))


def test_polar_cone_placeholder_renders():
    from ui.polar import render_cone_placeholder_base64
    assert _is_png(render_cone_placeholder_base64("TX", 15))


def test_sample_pattern_renders(sample_pattern):
    from ui.polar import render_pattern_base64
    assert _is_png(render_pattern_base64(sample_pattern, "RX"))
