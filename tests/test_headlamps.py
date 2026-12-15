import numpy as np
from tensorflow.keras import layers

from headlamps.controller import HeadlampController
from headlamps.model import build_cnn


def test_cnn_has_13_layers_and_two_outputs():
    model = build_cnn((64, 64, 3))
    assert len(model.layers) == 13
    out = model(np.zeros((1, 64, 64, 3), np.float32)).numpy()
    assert out.shape == (1, 2) and abs(out.sum() - 1.0) < 1e-5
    assert sum(isinstance(l, layers.Conv2D) for l in model.layers) == 6


def test_dims_immediately_and_restores_after_hold():
    c = HeadlampController(hold_s=1.0)
    assert c.update(0.9, 0, 80, 0.1).low_beam
    assert c.update(0.5, 0, 80, 0.1).low_beam          # in hysteresis band: stay low
    for _ in range(9):
        assert c.update(0.1, 0, 80, 0.1).low_beam      # clear, but hold time not over
    assert not c.update(0.1, 0, 80, 0.1).low_beam


def test_swivel_follows_steering_with_limit():
    c = HeadlampController()
    assert c.update(0, 20, 50, 0.1).swivel_deg == 5.0
    assert c.update(0, -200, 50, 0.1).swivel_deg == -15.0


def test_brightness_increases_with_speed():
    c = HeadlampController()
    slow = c.update(0, 0, 20, 0.1).brightness
    fast = c.update(0, 0, 120, 0.1).brightness
    assert slow < fast == 1.0
