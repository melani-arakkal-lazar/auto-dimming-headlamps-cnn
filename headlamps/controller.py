"""Headlamp control logic, separate from the camera model so it can be tested alone.

- Dimming: switch to low beam when the CNN reports an oncoming vehicle.
  Hysteresis (different on/off thresholds plus a hold time) stops the
  lamps from flickering when the probability hovers around 0.5.
- Direction: the beam swivels with the steering angle, limited to +-15 degrees.
- Brightness: high-beam intensity grows with GPS speed, because a faster car
  needs to see further.
"""
from dataclasses import dataclass


@dataclass
class HeadlampState:
    low_beam: bool
    swivel_deg: float
    brightness: float  # 0..1


class HeadlampController:
    def __init__(self, dim_on=0.7, dim_off=0.3, hold_s=1.0, max_swivel=15.0, steer_ratio=0.25,
                 min_brightness=0.6, full_brightness_kmh=100.0):
        self.dim_on, self.dim_off, self.hold_s = dim_on, dim_off, hold_s
        self.max_swivel, self.steer_ratio = max_swivel, steer_ratio
        self.min_brightness, self.full_kmh = min_brightness, full_brightness_kmh
        self.low_beam, self._clear_for = False, 0.0

    def update(self, p_oncoming, steering_deg, speed_kmh, dt):
        if p_oncoming >= self.dim_on:
            self.low_beam, self._clear_for = True, 0.0
        elif p_oncoming <= self.dim_off:
            self._clear_for += dt
            if self._clear_for >= self.hold_s - 1e-9:  # tolerate float rounding
                self.low_beam = False
        else:
            self._clear_for = 0.0

        swivel = max(-self.max_swivel, min(self.max_swivel, steering_deg * self.steer_ratio))
        speed_factor = min(max(speed_kmh, 0.0) / self.full_kmh, 1.0)
        brightness = self.min_brightness + (1 - self.min_brightness) * speed_factor
        if self.low_beam:
            brightness = min(brightness, 0.5)
        return HeadlampState(self.low_beam, swivel, round(brightness, 3))
