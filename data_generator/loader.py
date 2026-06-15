"""
data_generator/loader.py

Unified data loader. Loads HAI processed artifacts for the anomaly detector
and Open-Meteo API for weather. Provides a fallback synthetic generator only
for equipment channels not covered by HAI (lighting, PLC loads).
"""

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yaml


# ── paths ─────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
CONFIG_PATH = ROOT / 'config' / 'plant_config.yaml'
HAI_DIR     = ROOT / 'data' / 'raw' / 'hai'
CACHE_DIR   = ROOT / 'data' / 'cache'
PROCESSED   = ROOT / 'data' / 'processed'

CACHE_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── HAI data loader ────────────────────────────────────────────────────────
def load_hai_train() -> pd.DataFrame:
    """
    Load preprocessed HAI 22.04 train data (normal behavior only).
    Returns 1-minute resolution DataFrame with renamed sensor columns.
    """
    path = HAI_DIR / 'train_1min_raw.csv'
    if not path.exists():
        raise FileNotFoundError(
            f'HAI train data not found at {path}. '
            'Download hai_artifacts.zip from Kaggle and unzip into data/raw/hai/'
        )
    df = pd.read_csv(path, parse_dates=['timestamp'])
    df.sort_values('timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_hai_test() -> pd.DataFrame:
    """
    Load preprocessed HAI 22.04 test data (contains attack windows).
    attack_label column: 0=normal, 1=attack.
    """
    path = HAI_DIR / 'test_1min_raw.csv'
    if not path.exists():
        raise FileNotFoundError(
            f'HAI test data not found at {path}. '
            'Download hai_artifacts.zip from Kaggle and unzip into data/raw/hai/'
        )
    df = pd.read_csv(path, parse_dates=['timestamp'])
    df.sort_values('timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_hai_meta() -> dict:
    path = HAI_DIR / 'autoencoder_meta.json'
    if not path.exists():
        raise FileNotFoundError(f'autoencoder_meta.json not found at {path}')
    with open(path) as f:
        return json.load(f)


# ── sensor column definitions (HAI → plant equipment mapping) ─────────────
# These are the columns present in train_1min_raw.csv / test_1min_raw.csv
HAI_SENSOR_COLS = [
    'pump_P1_flow', 'pump_P2_flow',
    'pump_P1_pressure', 'pump_P2_pressure',
    'tank_level',
    'fluid_temp_1', 'fluid_temp_2', 'fluid_temp_3',
    'valve_P1_cmd', 'valve_P2_cmd',
    'pump_P1_drive_cmd', 'pump_P1_drive_feedback',
    'pump_P2_drive_cmd', 'pump_P2_drive_feedback',
    'motor_M1_vibration', 'motor_M2_vibration', 'motor_M3_vibration',
    'motor_voltage', 'motor_M1_speed_feedback', 'motor_M2_speed_feedback',
    'motor_current', 'motor_run_state', 'motor_control_output',
    'secondary_flow', 'secondary_level', 'secondary_pressure',
    'secondary_valve_cmd',
    'compressor_pressure', 'compressor_temp',
    'compressor_power_output', 'compressor_pressure_suction',
    'heat_pressure_suction', 'heat_power_output',
    'system_load', 'steam_load', 'governor_position',
]


def get_hai_sensor_stats(df: pd.DataFrame) -> dict:
    """
    Compute per-channel mean and std from HAI train data.
    Used by anomaly detector as normal behavior baseline.
    """
    stats = {}
    for col in HAI_SENSOR_COLS:
        if col in df.columns:
            stats[col] = {
                'mean': float(df[col].mean()),
                'std':  float(df[col].std()),
                'min':  float(df[col].min()),
                'max':  float(df[col].max()),
            }
    return stats


# ── weather loader (Open-Meteo, no API key required) ──────────────────────
OPEN_METEO_URL = 'https://api.open-meteo.com/v1/forecast'

# default coordinates — SVNIT Surat area as placeholder
# override via config or direct call
DEFAULT_LAT = 21.16
DEFAULT_LON = 72.78


def fetch_weather(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    days_back: int = 7,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch hourly temperature and humidity from Open-Meteo.
    Free, no API key. Caches responses to data/cache/.

    Returns DataFrame with columns:
        timestamp, temperature_2m, relativehumidity_2m, apparent_temperature
    """
    cache_key  = f'weather_{lat}_{lon}_{days_back}.csv'
    cache_path = CACHE_DIR / cache_key

    if use_cache and cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        if age_hours < 6:
            df = pd.read_csv(cache_path, parse_dates=['timestamp'])
            return df

    end_date   = datetime.utcnow().date()
    start_date = end_date - timedelta(days=days_back)

    params = {
        'latitude':        lat,
        'longitude':       lon,
        'hourly':          'temperature_2m,relativehumidity_2m,apparent_temperature',
        'start_date':      start_date.isoformat(),
        'end_date':        end_date.isoformat(),
        'timezone':        'UTC',
    }

    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        df = pd.DataFrame({
            'timestamp':            pd.to_datetime(data['hourly']['time']),
            'temperature_2m':       data['hourly']['temperature_2m'],
            'relativehumidity_2m':  data['hourly']['relativehumidity_2m'],
            'apparent_temperature': data['hourly']['apparent_temperature'],
        })
        df.dropna(inplace=True)
        df.to_csv(cache_path, index=False)
        return df

    except Exception as e:
        # fallback: return synthetic weather if API unavailable
        print(f'[loader] Weather API failed ({e}), using synthetic fallback.')
        return _synthetic_weather(days_back)


def _synthetic_weather(days_back: int) -> pd.DataFrame:
    """Minimal synthetic weather fallback — only used if Open-Meteo is down."""
    hours = days_back * 24
    timestamps = pd.date_range(
        end=datetime.utcnow(), periods=hours, freq='h'
    )
    rng = np.random.default_rng(42)
    hour_of_day = np.array([t.hour for t in timestamps])
    temp = 22.0 + 6.0 * np.sin(2 * np.pi * hour_of_day / 24) + rng.normal(0, 1.5, hours)
    humidity = 55.0 + 15.0 * np.cos(2 * np.pi * hour_of_day / 24) + rng.normal(0, 5, hours)
    return pd.DataFrame({
        'timestamp':            timestamps,
        'temperature_2m':       temp,
        'relativehumidity_2m':  humidity.clip(20, 95),
        'apparent_temperature': temp - 2.0,
    })


def get_weather_at_timestamp(
    weather_df: pd.DataFrame,
    ts: pd.Timestamp,
) -> dict:
    """
    Get nearest weather reading for a given timestamp.
    Merges on closest hour.
    """
    weather_df = weather_df.copy()
    weather_df['timestamp'] = pd.to_datetime(weather_df['timestamp'])
    ts = pd.Timestamp(ts).floor('h')
    row = weather_df.iloc[
        (weather_df['timestamp'] - ts).abs().argsort().iloc[0]
    ]
    return {
        'temperature_C': float(row['temperature_2m']),
        'humidity_pct':  float(row['relativehumidity_2m']),
    }


# ── operating schedule (from plant_config) ────────────────────────────────
def is_operating_hours(ts: pd.Timestamp, config: dict) -> bool:
    ops   = config['plant']['operating_hours']
    start = datetime.strptime(ops['start'], '%H:%M').time()
    end   = datetime.strptime(ops['end'],   '%H:%M').time()
    return start <= ts.time() <= end


def is_peak_tariff(ts: pd.Timestamp, config: dict) -> bool:
    peak_hours = config['plant']['tariff']['peak_hours']
    return ts.hour in peak_hours


def get_tariff_rate(ts: pd.Timestamp, config: dict) -> float:
    tariff = config['plant']['tariff']
    if is_peak_tariff(ts, config):
        return tariff['peak_rate_kwh']
    return tariff['offpeak_rate_kwh']


# ── lighting + PLC synthetic schedules ────────────────────────────────────
# These have no real dataset equivalent — generated from config rules
def get_lighting_schedule(
    ts: pd.Timestamp,
    config: dict,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """
    Returns dimming factor per lighting zone based on time of day.
    L_external follows inverse schedule (on at night).
    """
    if rng is None:
        rng = np.random.default_rng(int(ts.timestamp()) % (2**32))

    operating = is_operating_hours(ts, config)
    hour = ts.hour
    schedule = {}

    for zone in config['plant']['lighting']['zones']:
        zid = zone['id']
        if zid == 'L_production':
            factor = 1.0 if operating else 0.1
            # slight dim during off-peak
            if operating and not is_peak_tariff(ts, config):
                factor = 0.85
        elif zid == 'L_warehouse':
            factor = 0.9 if operating else 0.1
        elif zid == 'L_office':
            # office hours only
            factor = 1.0 if (8 <= hour <= 18 and ts.dayofweek < 5) else 0.0
        elif zid == 'L_external':
            # on after dark
            factor = 1.0 if (hour >= 19 or hour <= 6) else 0.0
        else:
            factor = 1.0 if operating else 0.0

        if zone.get('dimmable') and factor > 0:
            factor = float(np.clip(factor + rng.normal(0, 0.02), 0.0, 1.0))

        schedule[zid] = round(factor, 4)

    return schedule


def get_plc_schedule(ts: pd.Timestamp, config: dict) -> dict:
    """
    Returns on/off state per PLC load based on schedule rules.
    PLC3 is not schedulable — always follows operating hours.
    """
    operating = is_operating_hours(ts, config)
    schedule  = {}

    for plc in config['plant']['plc_loads']:
        pid = plc['id']
        if not plc['schedulable']:
            schedule[pid] = 1 if operating else 0
        else:
            # schedulable PLCs shift to off-peak when possible
            if operating and not is_peak_tariff(ts, config):
                schedule[pid] = 1
            elif operating and is_peak_tariff(ts, config):
                schedule[pid] = 0
            else:
                schedule[pid] = 0

    return schedule


# ── unified state snapshot ─────────────────────────────────────────────────
def build_plant_state(
    ts: pd.Timestamp,
    config: dict,
    hai_row: Optional[pd.Series] = None,
    weather_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Build a complete plant state dict for a given timestamp.
    Real data from HAI where available, schedule-derived for lighting/PLC,
    weather from Open-Meteo or synthetic fallback.

    Args:
        ts:         timestamp for this state
        config:     loaded plant_config.yaml
        hai_row:    a row from load_hai_train() or load_hai_test()
                    if None, sensor values default to NaN
        weather_df: output of fetch_weather(), used for HVAC thermal load

    Returns:
        dict with keys: timestamp, sensors, lighting, plc, weather, tariff
    """
    # sensors from HAI (real data)
    sensors = {}
    if hai_row is not None:
        for col in HAI_SENSOR_COLS:
            sensors[col] = float(hai_row[col]) if col in hai_row.index else np.nan
    else:
        for col in HAI_SENSOR_COLS:
            sensors[col] = np.nan

    # weather
    if weather_df is not None:
        weather = get_weather_at_timestamp(weather_df, ts)
    else:
        weather = {'temperature_C': 25.0, 'humidity_pct': 60.0}

    # schedule-derived
    lighting = get_lighting_schedule(ts, config)
    plc      = get_plc_schedule(ts, config)

    return {
        'timestamp': ts.isoformat(),
        'sensors':   sensors,
        'lighting':  lighting,
        'plc':       plc,
        'weather':   weather,
        'tariff': {
            'rate_kwh':  get_tariff_rate(ts, config),
            'is_peak':   is_peak_tariff(ts, config),
            'is_operating': is_operating_hours(ts, config),
        },
        'attack_label': int(hai_row['attack_label'])
            if hai_row is not None and 'attack_label' in hai_row.index
            else 0,
    }


# ── batch state builder (for ML training / simulation runs) ───────────────
def build_state_sequence(
    start: datetime,
    end: datetime,
    config: dict,
    use_hai: bool = True,
    freq: str = '1min',
) -> pd.DataFrame:
    """
    Build a DataFrame of plant states from start to end at given frequency.
    Aligns HAI data by time-of-day pattern (HAI timestamps don't match
    real calendar, so we cycle through HAI rows by index).

    Returns DataFrame with one row per timestep, columns = all state fields
    flattened.
    """
    timestamps = pd.date_range(start=start, end=end, freq=freq)

    hai_train = None
    weather_df = None

    if use_hai:
        try:
            hai_train = load_hai_train()
        except FileNotFoundError as e:
            print(f'[loader] {e}')
            print('[loader] Falling back to NaN sensors.')

    try:
        weather_df = fetch_weather(days_back=max(7, (end - start).days + 1))
    except Exception as e:
        print(f'[loader] Weather fetch failed: {e}')

    rows = []
    n_hai = len(hai_train) if hai_train is not None else 0

    for i, ts in enumerate(timestamps):
        hai_row = None
        if hai_train is not None and n_hai > 0:
            # cycle through HAI rows — preserves sensor correlations
            hai_row = hai_train.iloc[i % n_hai]

        state = build_plant_state(ts, config, hai_row, weather_df)

        flat = {'timestamp': state['timestamp']}
        flat.update({f'sensor_{k}': v for k, v in state['sensors'].items()})
        flat.update({f'light_{k}':  v for k, v in state['lighting'].items()})
        flat.update({f'plc_{k}':    v for k, v in state['plc'].items()})
        flat['weather_temp_C']    = state['weather']['temperature_C']
        flat['weather_humidity']  = state['weather']['humidity_pct']
        flat['tariff_rate']       = state['tariff']['rate_kwh']
        flat['tariff_is_peak']    = int(state['tariff']['is_peak'])
        flat['is_operating']      = int(state['tariff']['is_operating'])
        flat['attack_label']      = state['attack_label']
        rows.append(flat)

    df = pd.DataFrame(rows)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


# ── quick test ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    config = load_config()
    print('Config loaded:', config['plant']['name'])

    print('\nLoading HAI train...')
    try:
        train = load_hai_train()
        print(f'  Shape: {train.shape}')
        print(f'  Columns: {train.columns.tolist()[:6]}...')
        stats = get_hai_sensor_stats(train)
        print(f'  Sensor stats computed for {len(stats)} channels')
    except FileNotFoundError as e:
        print(f'  {e}')

    print('\nFetching weather...')
    weather = fetch_weather(days_back=3)
    print(f'  Shape: {weather.shape}')
    print(f'  Columns: {weather.columns.tolist()}')
    print(f'  Latest: {weather.iloc[-1].to_dict()}')

    print('\nBuilding sample state sequence (1 hour)...')
    now   = datetime.utcnow()
    start = now - timedelta(hours=1)
    seq   = build_state_sequence(start, now, config, freq='1min')
    print(f'  Shape: {seq.shape}')
    print(f'  Columns: {seq.columns.tolist()[:8]}...')
    print(f'\n  Sample row:\n{seq.iloc[0].to_dict()}')