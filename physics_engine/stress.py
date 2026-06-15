# physics_engine/stress.py
"""
Aggregate equipment stress index across all subsystems.
Feeds into cybersecurity risk scorer and optimizer constraints.
"""

import numpy as np
from typing import Dict


def aggregate_stress(
    motor_results: dict,
    pump_results: dict,
    compressor_results: dict,
    weights: dict = None,
) -> dict:
    """
    Returns per-equipment stress and a plant-level aggregate.
    weights default: motors 0.4, pumps 0.3, compressors 0.3.
    """
    if weights is None:
        weights = {'motors': 0.4, 'pumps': 0.3, 'compressors': 0.3}

    motor_stresses = [
        v['stress_index'] for k, v in motor_results.items()
        if not k.startswith('_') and 'stress_index' in v
    ]
    pump_stresses = [
        v['stress_index'] for k, v in pump_results.items()
        if not k.startswith('_') and 'stress_index' in v
    ]
    comp_stresses = [
        v['stress_index'] for k, v in compressor_results.items()
        if not k.startswith('_') and 'stress_index' in v
    ]

    motor_agg = float(np.mean(motor_stresses)) if motor_stresses else 0.0
    pump_agg  = float(np.mean(pump_stresses))  if pump_stresses  else 0.0
    comp_agg  = float(np.mean(comp_stresses))  if comp_stresses  else 0.0

    plant_stress = (
        weights['motors']      * motor_agg
        + weights['pumps']     * pump_agg
        + weights['compressors'] * comp_agg
    )

    return {
        'motor_stress':       round(motor_agg,   4),
        'pump_stress':        round(pump_agg,    4),
        'compressor_stress':  round(comp_agg,    4),
        'plant_stress_index': round(plant_stress, 4),
        'per_equipment': {
            **{k: v['stress_index'] for k, v in motor_results.items()
               if not k.startswith('_') and 'stress_index' in v},
            **{k: v['stress_index'] for k, v in pump_results.items()
               if not k.startswith('_') and 'stress_index' in v},
            **{k: v['stress_index'] for k, v in compressor_results.items()
               if not k.startswith('_') and 'stress_index' in v},
        },
    }