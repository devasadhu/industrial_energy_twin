# Industrial Energy Twin

A cyber-physical digital twin for industrial plant energy optimization, combining physics-informed simulation, ML-based forecasting, LP optimization, and an OT cybersecurity layer — all surfaced through a FastAPI backend and Streamlit dashboard.

---

## What This Is

This project simulates a configurable industrial plant (HVAC, motors, pumps, compressors, lighting, PLC loads) using thermodynamic and electrical physics equations, trains an LSTM model on the synthetic data to forecast consumption and detect stress, runs a linear programming optimizer to recommend cost-minimizing control actions, and wraps the entire pipeline in a cyber-physical anomaly detection layer that can catch attacks like False Data Injection, load manipulation, and HVAC overrides.

The core architectural idea: the digital twin's physics engine runs in parallel with the sensor stream. Any deviation between what the twin predicts and what the sensors report is the attack signature. Cybersecurity is not a bolt-on — it's a natural consequence of having a high-fidelity simulation running continuously.

---

## Directory Structure

```
industrial_energy_twin/
├── config/
│   ├── plant_config.yaml          # plant model: tariff, equipment specs, schedules
│   └── equipment_profiles.json    # extended equipment parameter library
├── data_generator/
│   ├── generator.py               # synthetic time-series with seasonality and noise
│   ├── loader.py                  # HAI dataset loader + preprocessing
│   └── noise_models.py            # Gaussian, pink, and impulsive noise models
├── physics_engine/
│   ├── hvac.py                    # heat transfer ODE, COP-based power
│   ├── motors.py                  # shaft power, efficiency curve, VFD model
│   ├── pumps.py                   # affinity laws, hydraulic power
│   ├── compressors.py             # isentropic power, staging logic
│   ├── lighting.py                # zone power, occupancy, dimming
│   ├── stress.py                  # thermal stress index, starts penalty, vibration proxy
│   └── __init__.py                # PlantPhysicsEngine: unified compute interface
├── ml_predictor/
│   ├── model.py                   # LSTM encoder → 3-head output (consumption, spike, stress)
│   ├── train.py                   # training loop, early stopping
│   ├── evaluate.py                # metrics, plots
│   └── saved_models/              # serialized model checkpoints
├── optimizer/
│   └── lp_agent.py                # LP optimizer over 4-hour horizon (16 × 15-min steps)
├── cybersecurity/
│   ├── anomaly_detector.py        # z-score + autoencoder + ICS rules + twin deviation
│   ├── plc_integrity.py           # command range, rate, frequency, physics consistency
│   ├── attack_simulator.py        # FDI, load manipulation, HVAC override, lighting flood
│   ├── secure_optimizer.py        # safety wrapper around lp_agent, safe-mode logic
│   └── risk_scorer.py             # aggregate plant-level risk score [0, 1]
├── api/
│   ├── main.py                    # FastAPI app, all endpoints
│   └── schemas.py                 # Pydantic request/response models
├── dashboard/
│   ├── app.py                     # Streamlit entry point
│   └── components.py              # reusable chart and panel components
├── data/
│   └── raw/
│       └── hai/                   # HAI dataset files (train/test CSV, autoencoder artifacts)
├── tests/
│   ├── test_physics.py
│   ├── test_ml.py
│   ├── test_optimizer.py
│   └── test_api.py
├── requirements.txt
└── README.md
```

---

## Data Flow

```
plant_config.yaml
      ↓
data_generator          →  raw time-series (CSV / streaming)
      ↓
physics_engine          →  computed loads, efficiency, stress
      ↓                          ↓
ml_predictor            →  forecasts     cybersecurity/anomaly_detector
      ↓                                          ↓
optimizer → lp_agent → secure_optimizer → validated actions or SAFE MODE
      ↓                      ↓
FastAPI layer        cybersecurity/risk_scorer → risk metadata
      ↓
Streamlit dashboard  (Energy tab + Cybersecurity tab)
```

---

## Modules

### `config/plant_config.yaml`

Defines the full plant model. Key sections:

- **tariff**: peak/off-peak rates ($/kWh), peak hours, demand charge ($/kW)
- **hvac**: zones, setpoint, deadband, rated power, COP, thermal mass
- **motors**: per-unit type (induction / VFD-driven), rated kW, efficiency, load profile
- **pumps**: rated flow, head, power, affinity law flag
- **compressors**: type (screw), rated kW/pressure, staging, unload threshold
- **lighting**: per-zone area, type, W/m², dimmability
- **plc_loads**: schedulable discrete loads with min on-duration

### `data_generator/`

`generator.py` produces synthetic 15-minute resolution time-series for one year (~35,040 rows) with realistic seasonality, operating hour schedules, and controllable parameter sweeps.

`noise_models.py` implements Gaussian, pink (1/f), and impulsive noise. Attack injection hooks are exposed here — the attack simulator calls these to corrupt the sensor stream.

`loader.py` handles the HAI (HIL-based Augmented ICS Security) dataset: column mapping, normalization, train/test splitting, and sliding-window feature extraction for the autoencoder.

### `physics_engine/`

All equations are implemented from first principles. The `PlantPhysicsEngine` class in `__init__.py` takes a plant state dict and returns computed loads, efficiency values, and stress indices for all equipment classes in one call.

Key equations:
- HVAC: `P_hvac = Q_load / COP`, zone ODE `dT/dt = (Q_load - Q_hvac) / thermal_mass`
- Motors: efficiency curve `η = a0 + a1·L − a2·L²`, `P_elec = P_shaft / η(L)`
- Pumps: affinity laws `P2/P1 = (n2/n1)³`, `P_pump = ρgQH / η_pump`
- Compressors: isentropic power with staging trigger at 85% / 40% capacity
- Stress: thermal stress index, starts-per-hour penalty, vibration proxy

### `ml_predictor/`

LSTM encoder with a 96-timestep (24-hour) input window and three output heads:
- `consumption_kw` — regression, next 15-min interval
- `spike_probability` — binary classification, P(load > 0.9 × peak demand)
- `stress_index` — regression per equipment class [0, 1]

Feature vector includes cyclically encoded time features, outdoor conditions, per-equipment load fractions, HVAC zone temperatures, rolling statistics (15-min and 60-min windows), tariff period flag, and production schedule flag.

### `optimizer/lp_agent.py`

Linear programming over a 4-hour horizon (16 steps). Decision variables: HVAC setpoint delta, motor load fractions, pump speed fractions, compressor stage count, lighting dimming levels, PLC on/off. Objective: minimize Σ `P(x[t]) × tariff(t) × dt` subject to production, comfort, ramp rate, and demand charge constraints.

### `cybersecurity/`

**anomaly_detector.py** — four parallel detection methods:
1. Z-score on rolling 24-hour window per sensor channel (threshold: 3.5σ)
2. Autoencoder reconstruction error vs. 95th percentile of training distribution
3. Rule-based ICS checks (hard physics bounds, sensor freeze, impossible values)
4. Twin vs. real deviation: `|sensor_actual − physics_predicted| / expected_variance`

**plc_integrity.py** — validates every optimizer output before execution: range, rate-of-change, command frequency, physics consistency forward pass, sequence coherence, source tag verification.

**attack_simulator.py** — four injectable attack types:
- **False Data Injection**: offsets power meter readings to hide overloads
- **Load Manipulation**: forces all motors to 0.95+ load fraction
- **HVAC Override**: drives HVAC to rated power regardless of setpoint
- **Lighting Flood**: enables all lighting circuits at 100% during off-hours

**secure_optimizer.py** — wraps `lp_agent`. Triggers safe mode on critical anomaly, severe twin deviation (score > 4.0), PLC rejection rate > 20% in 10 min, or autoencoder error in 99th percentile. Safe mode reverts all setpoints to last known safe state snapshot.

**risk_scorer.py** — weighted aggregate of all anomaly signals:
```
risk = 0.20·z_flags + 0.25·ae_error + 0.30·twin_deviation + 0.15·ics_violations + 0.10·plc_rejection_rate
```
Levels: Normal (0–0.2), Elevated (0.2–0.5), High (0.5–0.75), Critical (0.75–1.0).

### `api/`

FastAPI application. Endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/simulate` | POST | Run physics engine for given plant state + duration |
| `/predict` | POST | Run ML model on input feature vector |
| `/optimize` | POST | Run LP optimizer for given horizon |
| `/dashboard-data` | GET | Aggregated state for dashboard polling |
| `/config` | GET/PUT | Read or update plant_config.yaml |
| `/health` | GET | Service health check |
| `/security/status` | GET | Current risk score, active anomalies, safe mode flag |
| `/security/anomalies` | GET | Paginated anomaly event log |
| `/security/attack/simulate` | POST | Trigger named attack simulation |
| `/security/attack/stop` | POST | Stop active attack simulation |
| `/security/plc-log` | GET | PLC command integrity log |

### `dashboard/`

Streamlit app with two tabs.

**Tab 1 — Energy Operations**: real-time plant state, consumption forecast, optimizer recommendations, cost savings over horizon.

**Tab 2 — Cybersecurity Panel**: plant risk score gauge, active anomaly alerts table, twin vs. real deviation chart per equipment class, PLC command log color-coded by integrity status, attack simulation toggle controls, autoencoder reconstruction error time series, safe mode status indicator with manual override.

---

## Dataset: HAI (HIL-based Augmented ICS Security)

The `data/raw/hai/` directory contains artifacts from the HAI dataset used for autoencoder training and anomaly detection benchmarking:
- `train_1min_raw.csv` / `test_1min_raw.csv` — raw 1-minute resolution ICS sensor data
- `autoencoder_v2.pt` — trained autoencoder weights
- `autoencoder_meta.json` — feature list, normalization params, threshold
- `scaler_v2.pkl` — fitted StandardScaler
- `errors_train_v2.npy` / `errors_test_v2.npy` — per-sample reconstruction errors
- `ensemble_score_test.npy` — combined anomaly scores on test set
- `evaluation_v2.csv` — evaluation metrics per attack type
- `feature_importance_v2.csv` — per-feature contribution to reconstruction error

---

## Setup

```bash
pip install -r requirements.txt
```

Run the API:
```bash
uvicorn api.main:app --reload
```

Run the dashboard:
```bash
streamlit run dashboard/app.py
```

Generate synthetic data:
```bash
python -m data_generator.generator
```

Train the ML model:
```bash
python -m ml_predictor.train
```

---

## Status

Work in progress. Physics engine and data generator/loader are complete. ML predictor, optimizer, cybersecurity modules, API, and dashboard are being implemented. See individual module files for current state.

---

## Tech Stack

Python 3.11 · FastAPI · Streamlit · PyTorch · scikit-learn · scipy / PuLP · pandas · numpy · PyYAML · Pydantic