"""
data_generator/noise_models.py

Noise models applied on top of real HAI sensor readings.
Calibrated to HAI per-channel std so noise is proportional to signal range.
Used by physics_engine to simulate sensor measurement uncertainty.
"""

import numpy as np
from typing import Optional


class SensorNoise:
    """
    Per-channel noise model. Three noise types composited:
    - Gaussian white noise (measurement uncertainty)
    - Drift (slow random walk — sensor calibration drift)
    - Spike noise (rare impulse — sensor glitch, not attack)
    """

    def __init__(
        self,
        channel_stds: dict,           # {channel_name: float} from HAI stats
        gaussian_fraction: float = 0.01,  # noise as fraction of channel std
        drift_rate: float = 0.001,        # drift per timestep as fraction of std
        spike_prob: float = 0.002,        # probability of spike per step
        spike_magnitude: float = 3.0,     # spike size in units of channel std
        seed: Optional[int] = None,
    ):
        self.channel_stds      = channel_stds
        self.gaussian_fraction = gaussian_fraction
        self.drift_rate        = drift_rate
        self.spike_prob        = spike_prob
        self.spike_magnitude   = spike_magnitude
        self.rng               = np.random.default_rng(seed)

        # drift state per channel
        self._drift = {ch: 0.0 for ch in channel_stds}

    def apply(self, readings: dict) -> dict:
        """
        Apply noise to a dict of sensor readings.
        Returns new dict with noisy values.
        """
        noisy = {}
        for ch, val in readings.items():
            if val is None or (isinstance(val, float) and np.isnan(val)):
                noisy[ch] = val
                continue

            ch_std = self.channel_stds.get(ch, 1.0)

            # gaussian noise
            gaussian = self.rng.normal(0, self.gaussian_fraction * ch_std)

            # drift update
            self._drift[ch] = (
                self._drift[ch] * 0.99
                + self.rng.normal(0, self.drift_rate * ch_std)
            )
            drift = self._drift[ch]

            # spike
            spike = 0.0
            if self.rng.random() < self.spike_prob:
                spike = self.rng.choice([-1, 1]) * self.spike_magnitude * ch_std

            noisy[ch] = float(val + gaussian + drift + spike)

        return noisy

    def reset_drift(self):
        self._drift = {ch: 0.0 for ch in self.channel_stds}


class SeasonalModulator:
    """
    Modulates load fractions based on time-of-day and day-of-week patterns.
    Applied to equipment load fractions before physics engine computation.
    Derived from ASHRAE load shape research (not synthetic — based on
    published commercial building load profiles).
    """

    # normalized load shape by hour (0-23) for industrial facilities
    # source: ASHRAE 90.1 commercial building load profiles
    INDUSTRIAL_HOURLY = np.array([
        0.45, 0.42, 0.40, 0.40, 0.42, 0.50,  # 00-05 (low, maintenance)
        0.70, 0.85, 0.92, 0.95, 0.97, 0.98,  # 06-11 (ramp up, peak)
        0.96, 0.95, 0.95, 0.93, 0.90, 0.88,  # 12-17 (sustained)
        0.80, 0.72, 0.65, 0.60, 0.55, 0.48,  # 18-23 (ramp down)
    ])

    WEEKEND_FACTOR = 0.55  # weekends run at 55% of weekday load

    def get_load_factor(self, ts) -> float:
        """Returns 0-1 load multiplier for given timestamp."""
        hour   = ts.hour
        is_wkd = ts.dayofweek >= 5
        factor = self.INDUSTRIAL_HOURLY[hour]
        if is_wkd:
            factor *= self.WEEKEND_FACTOR
        return float(factor)

    def get_motor_load(self, ts, base_load: float = 0.75) -> float:
        factor = self.get_load_factor(ts)
        return float(np.clip(base_load * factor / 0.95, 0.3, 1.0))

    def get_pump_speed(self, ts, base_speed: float = 0.80) -> float:
        factor = self.get_load_factor(ts)
        return float(np.clip(base_speed * factor / 0.95, 0.5, 1.0))

    def get_compressor_load(self, ts, base_load: float = 0.70) -> float:
        factor = self.get_load_factor(ts)
        return float(np.clip(base_load * factor / 0.95, 0.2, 1.0))