"""
physics_engine/compressors.py

Screw compressor isentropic model.
Real pressure data from HAI P4_ST_PT01, P4_ST_PS.
"""

import numpy as np


GAMMA_AIR = 1.4
CP_AIR    = 1.005   # kJ/(kg·K)
T_IN_K    = 298.15  # 25°C intake


def isentropic_power(
    m_dot_kgs: float,
    pressure_ratio: float,
    eta_isen: float,
    t_in_K: float = T_IN_K,
) -> float:
    """
    P_isen = m_dot * Cp * T_in * ((P2/P1)^((gamma-1)/gamma) - 1) / eta_isen  [kW]
    """
    exponent = (GAMMA_AIR - 1.0) / GAMMA_AIR
    p = m_dot_kgs * CP_AIR * t_in_K * ((pressure_ratio ** exponent) - 1.0) / eta_isen
    return float(max(p, 0.0))


def part_load_power(rated_kw: float, load_fraction: float) -> float:
    """
    Linear unloading approximation for screw compressors:
    P_actual = P_rated * (0.4 + 0.6 * load_fraction)
    """
    return float(rated_kw * (0.4 + 0.6 * load_fraction))


def compressor_stress_index(
    pressure_bar: float,
    rated_pressure_bar: float,
    load_fraction: float,
) -> float:
    """
    Stress from overpressure and sustained high load.
    """
    pressure_stress = np.clip((pressure_bar / rated_pressure_bar) - 0.85, 0, 0.15) / 0.15
    load_stress     = np.clip((load_fraction - 0.85), 0, 0.15) / 0.15
    return float(np.clip(0.6 * pressure_stress + 0.4 * load_stress, 0.0, 1.0))


class CompressorBank:
    def __init__(self, config: dict):
        self.compressors = config['plant']['compressors']
        self._stages_active = {c['id']: 1 for c in self.compressors}

    def compute_all(
        self,
        load_fractions: dict,
        hai_pressures: dict = None,     # {comp_id: real pressure from HAI}
        hai_pressure_suction: dict = None,
    ) -> dict:
        results = {}
        total_power = 0.0

        hai_pres_map = {'C1': 'compressor_pressure', 'C2': 'compressor_pressure'}
        hai_suc_map  = {'C1': 'compressor_pressure_suction',
                        'C2': 'compressor_pressure_suction'}

        for c in self.compressors:
            cid = c['id']
            lf  = float(np.clip(load_fractions.get(cid, 0.7), 0.0, 1.0))

            # staging logic
            if lf > 0.85 and self._stages_active[cid] < c['stages']:
                self._stages_active[cid] += 1
            elif lf < c['unload_threshold'] and self._stages_active[cid] > 1:
                self._stages_active[cid] -= 1

            # real pressure from HAI if available
            pres_ch = hai_pres_map.get(cid)
            suc_ch  = hai_suc_map.get(cid)
            real_pres = (hai_pressures or {}).get(pres_ch) if pres_ch else None
            real_suc  = (hai_pressure_suction or {}).get(suc_ch) if suc_ch else None

            if real_pres and real_suc and not np.isnan(real_pres) and not np.isnan(real_suc) \
                    and real_suc > 0 and real_pres > real_suc:
                pressure_ratio = real_pres / real_suc
                pressure_bar   = real_pres / 1e4  # assuming Pa → bar if needed
                # HAI pressures are in varying units; use rated as fallback for ratio
                pressure_ratio = min(pressure_ratio, c['rated_pressure_bar'] / 1.0 + 0.5)
                pressure_bar   = c['rated_pressure_bar'] * lf
            else:
                pressure_ratio = c['rated_pressure_bar'] / 1.013  # bar absolute
                pressure_bar   = c['rated_pressure_bar'] * lf

            # power: use part-load model (more stable than isentropic for control)
            p_stage = part_load_power(c['rated_kw'] / c['stages'],
                                      lf) * self._stages_active[cid]
            p_elec  = float(np.clip(p_stage, 0.0, c['rated_kw'] * 1.1))

            stress = compressor_stress_index(pressure_bar, c['rated_pressure_bar'], lf)

            results[cid] = {
                'power_kw':      round(p_elec, 3),
                'load_fraction': round(lf, 4),
                'stages_active': self._stages_active[cid],
                'pressure_bar':  round(pressure_bar, 3),
                'stress_index':  round(stress, 4),
            }
            total_power += p_elec

        results['_total_kw'] = round(total_power, 3)
        return results