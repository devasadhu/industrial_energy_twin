"""
physics_engine/hvac.py

HVAC thermodynamic model.
Equations from plant_config.yaml section 1.5.
Weather input from Open-Meteo (real data).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class HVACState:
    zone_temps: List[float]      # current zone temperatures (°C)
    setpoint_C: float
    outdoor_temp_C: float
    power_kw: float = 0.0
    cop: float = 3.2


class HVACModel:
    def __init__(self, config: dict):
        hvac = config['plant']['hvac']
        self.n_zones       = hvac['zones']
        self.setpoint_C    = hvac['setpoint_C']
        self.deadband_C    = hvac['deadband_C']
        self.rated_kw      = hvac['rated_power_kw']
        self.cop           = hvac['cop']
        self.thermal_mass  = hvac['thermal_mass_kJ_K']   # kJ/K
        self.ua            = hvac['ua_kW_K']              # kW/K

        # internal heat gain per zone (W/m² × area, rough estimate)
        self.q_internal_kw = 5.0  # kW per zone (equipment + occupants)

        # initial zone temperatures
        self.zone_temps = [self.setpoint_C] * self.n_zones

    def compute_thermal_load(self, outdoor_temp_C: float, zone_idx: int = 0) -> float:
        """
        Q_load = UA * (T_outdoor - T_zone) + Q_internal  [kW]
        Positive = heating load, negative = cooling load.
        """
        t_zone = self.zone_temps[zone_idx]
        q_load = self.ua * (outdoor_temp_C - t_zone) + self.q_internal_kw
        return float(q_load)

    def compute_hvac_power(self, q_load_kw: float) -> float:
        """
        P_hvac = |Q_load| / COP  [kW]
        Clamped to rated power.
        """
        p = abs(q_load_kw) / self.cop
        return float(np.clip(p, 0.0, self.rated_kw))

    def step(self, outdoor_temp_C: float, setpoint_delta: float = 0.0, dt_min: float = 1.0) -> dict:
        """
        Advance HVAC state by dt_min minutes.
        setpoint_delta: optimizer-commanded setpoint adjustment (°C).

        Returns dict with power, zone temps, loads.
        """
        effective_setpoint = self.setpoint_C + setpoint_delta
        dt_sec = dt_min * 60.0

        total_power = 0.0
        zone_results = []

        for i in range(self.n_zones):
            q_load = self.compute_thermal_load(outdoor_temp_C, i)

            # HVAC cooling/heating power directed at this zone
            q_hvac_kw = self.compute_hvac_power(q_load)
            total_power += q_hvac_kw

            # zone temperature ODE: dT/dt = (Q_load - Q_hvac) / thermal_mass
            # thermal_mass in kJ/K → divide by 1 to keep kW·s = kJ consistent
            # dt in seconds, thermal_mass per zone = total / n_zones
            mass_zone = self.thermal_mass / self.n_zones

            # sign convention: q_load positive = zone warming, q_hvac opposes it
            q_net_kw = q_load - np.sign(q_load) * q_hvac_kw
            dT = (q_net_kw * dt_sec) / mass_zone   # kW·s / (kJ/K) = K

            self.zone_temps[i] = float(np.clip(
                self.zone_temps[i] + dT,
                effective_setpoint - self.deadband_C * 2,
                effective_setpoint + self.deadband_C * 2,
            ))

            zone_results.append({
                'zone':       i,
                'temp_C':     round(self.zone_temps[i], 3),
                'q_load_kw':  round(q_load, 3),
                'q_hvac_kw':  round(q_hvac_kw, 3),
            })

        return {
            'total_power_kw': round(total_power, 3),
            'zones':          zone_results,
            'setpoint_C':     effective_setpoint,
            'cop':            self.cop,
        }