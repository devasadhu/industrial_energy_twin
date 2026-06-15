"""
physics_engine/__init__.py

Orchestrates all subsystem models into a single step() call.
"""

import numpy as np
import pandas as pd
from typing import Optional

from .hvac        import HVACModel
from .motors      import MotorBank
from .pumps       import PumpBank
from .compressors import CompressorBank
from .lighting    import LightingModel
from .stress      import aggregate_stress


class PhysicsEngine:
    def __init__(self, config: dict):
        self.config      = config
        self.hvac        = HVACModel(config)
        self.motors      = MotorBank(config)
        self.pumps       = PumpBank(config)
        self.compressors = CompressorBank(config)
        self.lighting    = LightingModel(config)

    def step(
        self,
        plant_state: dict,
        control_actions: Optional[dict] = None,
    ) -> dict:
        """
        Run one physics step given a plant_state dict (from loader.build_plant_state)
        and optional control_actions from the optimizer.

        Returns complete computed state including power totals and stress indices.
        """
        if control_actions is None:
            control_actions = {}

        sensors  = plant_state.get('sensors', {})
        weather  = plant_state.get('weather', {})
        lighting = plant_state.get('lighting', {})
        plc      = plant_state.get('plc', {})

        outdoor_temp = weather.get('temperature_C', 25.0)

        # ── HVAC ──────────────────────────────────────────────────────────
        hvac_delta   = control_actions.get('hvac_setpoint_delta', 0.0)
        hvac_result  = self.hvac.step(outdoor_temp, hvac_delta)

        # ── Motors ────────────────────────────────────────────────────────
        # load fractions: from optimizer if provided, else from seasonal model
        motor_loads = control_actions.get('motor_load_fractions', {
            'M1': 0.75, 'M2': 0.70, 'M3': 0.72
        })
        vib_readings = {
            'motor_M1_vibration': sensors.get('motor_M1_vibration'),
            'motor_M2_vibration': sensors.get('motor_M2_vibration'),
            'motor_M3_vibration': sensors.get('motor_M3_vibration'),
        }
        motor_result = self.motors.compute_all(motor_loads, vib_readings)

        # ── Pumps ─────────────────────────────────────────────────────────
        pump_speeds = control_actions.get('pump_speed_fractions', {
            'P1': 0.80, 'P2': 0.75
        })
        hai_flows = {
            'pump_P1_flow': sensors.get('pump_P1_flow'),
            'pump_P2_flow': sensors.get('pump_P2_flow'),
        }
        hai_pressures_pump = {
            'pump_P1_pressure': sensors.get('pump_P1_pressure'),
            'pump_P2_pressure': sensors.get('pump_P2_pressure'),
        }
        pump_result = self.pumps.compute_all(pump_speeds, hai_flows, hai_pressures_pump)

        # ── Compressors ───────────────────────────────────────────────────
        comp_loads = control_actions.get('compressor_load_fractions', {
            'C1': 0.70, 'C2': 0.65
        })
        hai_pressures_comp = {
            'compressor_pressure':         sensors.get('compressor_pressure'),
            'compressor_pressure_suction': sensors.get('compressor_pressure_suction'),
        }
        comp_result = self.compressors.compute_all(comp_loads, hai_pressures_comp)

        # ── Lighting ──────────────────────────────────────────────────────
        light_dims = control_actions.get('lighting_dimming', lighting)
        light_result = self.lighting.compute_all(light_dims)

        # ── PLC loads ─────────────────────────────────────────────────────
        plc_power = sum(
            p['rated_kw'] * plc.get(p['id'], 0)
            for p in self.config['plant']['plc_loads']
        )

        # ── Totals ────────────────────────────────────────────────────────
        total_kw = (
            hvac_result['total_power_kw']
            + motor_result['_total_kw']
            + pump_result['_total_kw']
            + comp_result['_total_kw']
            + light_result['_total_kw']
            + plc_power
        )

        tariff_rate = plant_state.get('tariff', {}).get('rate_kwh', 0.09)
        cost_per_min = total_kw * tariff_rate / 60.0  # $/min

        # ── Stress ────────────────────────────────────────────────────────
        stress = aggregate_stress(motor_result, pump_result, comp_result)

        return {
            'timestamp':       plant_state.get('timestamp'),
            'total_power_kw':  round(total_kw, 3),
            'cost_per_min':    round(cost_per_min, 5),
            'hvac':            hvac_result,
            'motors':          motor_result,
            'pumps':           pump_result,
            'compressors':     comp_result,
            'lighting':        light_result,
            'plc_power_kw':    round(plc_power, 3),
            'stress':          stress,
            'weather':         weather,
            'attack_label':    plant_state.get('attack_label', 0),
        }