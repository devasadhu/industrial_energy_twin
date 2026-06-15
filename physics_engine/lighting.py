# physics_engine/lighting.py

import numpy as np


class LightingModel:
    def __init__(self, config: dict):
        self.zones = config['plant']['lighting']['zones']

    def compute_all(self, dimming_factors: dict) -> dict:
        """
        P_zone = density_W_m2 * area_m2 * dimming_factor / 1000  [kW]
        """
        results = {}
        total_power = 0.0

        for z in self.zones:
            zid    = z['id']
            factor = float(np.clip(dimming_factors.get(zid, 1.0), 0.0, 1.0))
            p_kw   = z['density_W_m2'] * z['area_m2'] * factor / 1000.0

            results[zid] = {
                'power_kw':      round(p_kw, 3),
                'dimming_factor': round(factor, 4),
                'area_m2':       z['area_m2'],
                'type':          z['type'],
            }
            total_power += p_kw

        results['_total_kw'] = round(total_power, 3)
        return results