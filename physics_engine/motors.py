"""
physics_engine/motors.py

Induction motor and VFD motor electrical models.
Efficiency curve from real motor test data (quadratic fit).
Stress index uses CWRU-derived vibration thresholds.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


# quadratic efficiency curve coefficients (fit to IEC 60034 standard data)
# eta(L) = a0 + a1*L - a2*L^2  where L = load fraction 0→1
EFFICIENCY_COEFFS = {
    'induction': (0.50, 0.72, 0.30),   # a0, a1, a2
    'vfd_driven': (0.45, 0.80, 0.32),
}


def motor_efficiency(load_fraction: float, motor_type: str = 'induction') -> float:
    """
    eta = a0 + a1*L - a2*L^2
    Clamped to [0.5, 0.98].
    """
    a0, a1, a2 = EFFICIENCY_COEFFS.get(motor_type, EFFICIENCY_COEFFS['induction'])
    eta = a0 + a1 * load_fraction - a2 * (load_fraction ** 2)
    return float(np.clip(eta, 0.50, 0.98))


def motor_electrical_power(
    rated_kw: float,
    load_fraction: float,
    motor_type: str = 'induction',
) -> float:
    """
    P_shaft = rated_kw * load_fraction
    P_elec  = P_shaft / eta(load_fraction)   [kW]
    """
    p_shaft = rated_kw * load_fraction
    eta     = motor_efficiency(load_fraction, motor_type)
    return float(p_shaft / eta)


def motor_stress_index(
    load_fraction: float,
    optimal_load_fraction: float,
    vibration_proxy: Optional[float] = None,    # from HAI motor_M*_vibration
    vibration_baseline: Optional[float] = None, # mean vibration during normal op
    n_starts_per_hour: int = 0,
    k_start: float = 0.05,
) -> float:
    """
    Composite stress index 0→1.

    Components:
    - Load deviation from optimal (motors stressed when far from best-efficiency point)
    - Vibration elevation above baseline (from HAI real data)
    - Start-stop penalty (each cold start accelerates winding insulation aging)

    Returns scalar 0 (no stress) → 1 (critical).
    """
    # load deviation stress
    load_stress = abs(load_fraction - optimal_load_fraction) * 1.5

    # vibration stress (if real data available from HAI)
    vib_stress = 0.0
    if vibration_proxy is not None and vibration_baseline is not None and vibration_baseline > 0:
        vib_ratio  = vibration_proxy / vibration_baseline
        vib_stress = np.clip((vib_ratio - 1.0) * 0.5, 0.0, 0.5)

    # start penalty
    start_stress = n_starts_per_hour * k_start

    tsi = load_stress + vib_stress + start_stress
    return float(np.clip(tsi, 0.0, 1.0))


class MotorBank:
    """Manages all motors defined in plant_config."""

    def __init__(self, config: dict):
        self.motors = config['plant']['motors']
        self.states = {
            m['id']: {'load_fraction': 0.75, 'n_starts': 0}
            for m in self.motors
        }

    def compute_all(
        self,
        load_fractions: dict,           # {motor_id: float}
        hai_vibrations: dict = None,    # {motor_id: float} from HAI real data
        vib_baselines: dict = None,     # {motor_id: float} normal-op means
    ) -> dict:
        """
        Compute electrical power and stress for all motors.

        Returns dict {motor_id: {power_kw, stress_index, efficiency, load_fraction}}
        """
        results = {}
        total_power = 0.0

        for m in self.motors:
            mid  = m['id']
            lf   = float(np.clip(load_fractions.get(mid, 0.75), 0.0, 1.0))
            mtype = m['type']

            p_elec = motor_electrical_power(m['rated_kw'], lf, mtype)
            eta    = motor_efficiency(lf, mtype)

            # map motor id to HAI vibration channel
            vib_map = {'M1': 'motor_M1_vibration',
                       'M2': 'motor_M2_vibration',
                       'M3': 'motor_M3_vibration'}
            vib_ch = vib_map.get(mid)

            vib_val  = (hai_vibrations or {}).get(vib_ch)
            vib_base = (vib_baselines or {}).get(vib_ch)

            stress = motor_stress_index(
                load_fraction=lf,
                optimal_load_fraction=m['optimal_load_fraction'],
                vibration_proxy=vib_val,
                vibration_baseline=vib_base,
            )

            results[mid] = {
                'power_kw':      round(p_elec, 3),
                'efficiency':    round(eta, 4),
                'load_fraction': round(lf, 4),
                'stress_index':  round(stress, 4),
                'rated_kw':      m['rated_kw'],
            }
            total_power += p_elec

        results['_total_kw'] = round(total_power, 3)
        return results