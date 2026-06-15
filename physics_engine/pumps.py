"""
physics_engine/pumps.py

Pump hydraulic model with affinity laws.
Real flow/pressure data from HAI P1_FT01, P1_PIT01 etc.
"""

import numpy as np


def pump_hydraulic_power(flow_m3h: float, head_m: float) -> float:
    """
    P_hydro = rho * g * Q * H   [W → kW]
    rho=1000 kg/m³, g=9.81 m/s²
    Q in m³/s = flow_m3h / 3600
    """
    q_m3s   = flow_m3h / 3600.0
    p_watts = 1000.0 * 9.81 * q_m3s * head_m
    return float(p_watts / 1000.0)  # kW


def affinity_flow(q1: float, n1: float, n2: float) -> float:
    """Q2 = Q1 * (n2/n1)"""
    return float(q1 * (n2 / (n1 + 1e-8)))


def affinity_head(h1: float, n1: float, n2: float) -> float:
    """H2 = H1 * (n2/n1)^2"""
    return float(h1 * (n2 / (n1 + 1e-8)) ** 2)


def affinity_power(p1: float, n1: float, n2: float) -> float:
    """P2 = P1 * (n2/n1)^3"""
    return float(p1 * (n2 / (n1 + 1e-8)) ** 3)


def pump_electrical_power(
    flow_m3h: float,
    head_m: float,
    efficiency: float,
) -> float:
    """P_pump = P_hydro / eta_pump  [kW]"""
    p_hydro = pump_hydraulic_power(flow_m3h, head_m)
    return float(p_hydro / max(efficiency, 0.1))


def pump_stress_index(
    flow_m3h: float,
    rated_flow: float,
    head_m: float,
    rated_head: float,
) -> float:
    """
    Stress based on deviation from rated operating point.
    Running far from BEP (best efficiency point) causes cavitation and wear.
    """
    flow_ratio = flow_m3h / (rated_flow + 1e-8)
    head_ratio = head_m   / (rated_head + 1e-8)
    # BEP = 1.0 for both
    stress = 0.5 * abs(flow_ratio - 1.0) + 0.5 * abs(head_ratio - 1.0)
    return float(np.clip(stress, 0.0, 1.0))


class PumpBank:
    def __init__(self, config: dict):
        self.pumps = config['plant']['pumps']

    def compute_all(
        self,
        speed_fractions: dict,      # {pump_id: 0.5→1.0}
        hai_flows: dict = None,     # {pump_id: real flow from HAI}
        hai_pressures: dict = None, # {pump_id: real pressure from HAI}
    ) -> dict:
        """
        If real HAI flow/pressure available, use them directly for power calc.
        Otherwise derive from affinity laws applied to rated values.
        """
        results = {}
        total_power = 0.0

        hai_flow_map = {
            'P1': 'pump_P1_flow',
            'P2': 'pump_P2_flow',
        }
        hai_pressure_map = {
            'P1': 'pump_P1_pressure',
            'P2': 'pump_P2_pressure',
        }

        for p in self.pumps:
            pid = p['id']
            sf  = float(np.clip(speed_fractions.get(pid, 0.8), 0.3, 1.0))

            # use real HAI data if available
            flow_ch = hai_flow_map.get(pid)
            pres_ch = hai_pressure_map.get(pid)

            real_flow = (hai_flows or {}).get(flow_ch) if flow_ch else None
            real_pres = (hai_pressures or {}).get(pres_ch) if pres_ch else None

            if real_flow is not None and real_pres is not None \
                    and not np.isnan(real_flow) and not np.isnan(real_pres) \
                    and real_flow > 0 and real_pres > 0:
                flow_m3h = float(real_flow)
                head_m   = float(real_pres)
            else:
                # affinity law from rated point
                flow_m3h = affinity_flow(p['rated_flow_m3h'], 1.0, sf)
                head_m   = affinity_head(p['rated_head_m'],   1.0, sf)

            p_elec = pump_electrical_power(flow_m3h, head_m, p['efficiency'])
            p_elec = float(np.clip(p_elec, 0.0, p['rated_kw'] * 1.15))

            stress = pump_stress_index(
                flow_m3h, p['rated_flow_m3h'],
                head_m,   p['rated_head_m'],
            )

            results[pid] = {
                'power_kw':      round(p_elec, 3),
                'flow_m3h':      round(flow_m3h, 3),
                'head_m':        round(head_m, 3),
                'speed_fraction': round(sf, 4),
                'stress_index':  round(stress, 4),
                'data_source':   'hai_real' if (real_flow is not None) else 'affinity_law',
            }
            total_power += p_elec

        results['_total_kw'] = round(total_power, 3)
        return results