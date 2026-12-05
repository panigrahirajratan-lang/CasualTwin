"""
Ground-truth digital twin of a CNC machining cell (30 s sampling).

This module is the plant's physics: a dynamic structural causal model in which
every effect responds to its parents with one sampling interval of latency
(thermal inertia, mechanical lag, sensor scan order). Two variables are latent
(tool wear, pump age) and never appear in telemetry.

It serves two purposes:
  1. Generate the observational dataset the discovery engine is allowed to see.
  2. Produce TRUE counterfactual rollouts under do(...) so the engine's
     what-if predictions can be scored against ground truth.

All dynamics are written in standardised units; physical units are recovered
through SPEC so the dashboard speaks in degC / rpm / L-min.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

SPEC = {  # name: (operating mean, scale, unit) -- empirical stationary values
    "ambient_temp":  (31.7,   4.0,   "degC"),
    "humidity":      (54.5,   15.0,  "%RH"),
    "coolant_flow":  (39.8,   8.0,   "L/min"),
    "spindle_speed": (7965.0, 880.0, "rpm"),
    "feed_rate":     (219.6,  40.0,  "mm/min"),
    "pump_age":      (0.54,   0.07,  "index"),
    "tool_wear":     (0.42,   0.08,  "index"),   # LATENT
    "load":          (68.7,   11.2,  "%"),
    "oil_pressure":  (4.55,   0.61,  "bar"),
    "bearing_temp":  (66.4,   12.2,  "degC"),
    "vibration":     (2.28,   1.20,  "mm/s"),
    "power_draw":    (10.8,   2.06,  "kW"),
}
LATENT = ["tool_wear"]
OBSERVED = [v for v in SPEC if v not in LATENT] + ["failure"]
CONTROLLABLE = ["coolant_flow", "spindle_speed", "feed_rate", "humidity"]
INTERVENTION_COST = {"coolant_flow": 1.0, "spindle_speed": 1.7,
                     "feed_rate": 1.5, "humidity": 0.9}

# Ground-truth structure: (cause, lag, effect). Used only for scoring.
TRUE_EDGES = [
    ("ambient_temp", 1, "humidity"),
    ("ambient_temp", 1, "bearing_temp"),
    ("coolant_flow", 1, "oil_pressure"),
    ("coolant_flow", 1, "bearing_temp"),
    ("coolant_flow", 1, "failure"),
    ("spindle_speed", 1, "load"),
    ("spindle_speed", 1, "bearing_temp"),
    ("spindle_speed", 1, "vibration"),
    ("spindle_speed", 1, "power_draw"),
    ("feed_rate", 1, "load"),
    ("pump_age", 1, "oil_pressure"),
    ("tool_wear", 1, "load"),
    ("tool_wear", 1, "bearing_temp"),
    ("tool_wear", 1, "vibration"),
    ("tool_wear", 1, "failure"),
    ("load", 1, "bearing_temp"),
    ("load", 1, "power_draw"),
    ("bearing_temp", 1, "vibration"),
    ("bearing_temp", 1, "failure"),
    ("vibration", 1, "failure"),
]
TRUE_OBSERVED = {(a, b) for a, l, b in TRUE_EDGES if a not in LATENT}
# Self-lags (autocorrelation) exist for every variable but are excluded from
# scoring: they are not fault-propagation paths.

PHI = {"ambient_temp": 0.980, "coolant_flow": 0.900, "spindle_speed": 0.850,
       "feed_rate": 0.850, "pump_age": 0.999, "tool_wear": 0.9995}


@dataclass
class State:
    ambient_temp: float = 0.0
    humidity: float = 0.0
    coolant_flow: float = 0.0
    spindle_speed: float = 0.0
    feed_rate: float = 0.0
    pump_age: float = 0.0
    tool_wear: float = 0.0
    load: float = 0.0
    oil_pressure: float = 0.0
    bearing_temp: float = 0.0
    vibration: float = 0.0
    power_draw: float = 0.0


def _ar(rng, phi, n):
    e = rng.normal(0, np.sqrt(max(1 - phi ** 2, 1e-4)), n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def step(s: State, rng, do: dict | None = None, drift: float = 0.0) -> tuple[State, float]:
    """One 30 s transition of the plant. `do` clamps a controllable variable."""
    do = do or {}
    e = lambda sd: rng.normal(0, sd)  # noqa: E731

    n = State()
    n.ambient_temp = PHI["ambient_temp"] * s.ambient_temp + e(np.sqrt(1 - PHI["ambient_temp"] ** 2))
    n.coolant_flow = PHI["coolant_flow"] * s.coolant_flow + e(np.sqrt(1 - PHI["coolant_flow"] ** 2))
    n.spindle_speed = PHI["spindle_speed"] * s.spindle_speed + e(np.sqrt(1 - PHI["spindle_speed"] ** 2))
    n.feed_rate = PHI["feed_rate"] * s.feed_rate + e(np.sqrt(1 - PHI["feed_rate"] ** 2))
    n.pump_age = np.clip(PHI["pump_age"] * s.pump_age + e(0.02), -3, 3)
    n.tool_wear = np.clip(PHI["tool_wear"] * s.tool_wear + e(0.026) + drift, -3, 3)

    for k, v in do.items():
        setattr(n, k, v)

    n.humidity = 0.85 * s.humidity + 0.22 * s.ambient_temp + e(0.50)
    n.load = (0.70 * s.load + 0.16 * s.spindle_speed + 0.10 * s.feed_rate
              + 0.08 * s.tool_wear + e(0.55))
    n.oil_pressure = (0.75 * s.oil_pressure + 0.16 * s.coolant_flow
                      + 0.10 * s.pump_age + e(0.55))
    n.bearing_temp = (0.72 * s.bearing_temp + 0.10 * s.spindle_speed + 0.08 * s.load
                      + 0.28 * s.ambient_temp - 0.12 * s.coolant_flow
                      + 0.08 * s.tool_wear + e(0.50))
    n.vibration = (0.72 * s.vibration + 0.22 * s.bearing_temp + 0.10 * s.spindle_speed
                   + 0.20 * s.tool_wear + e(0.50))
    n.power_draw = (0.70 * s.power_draw + 0.22 * s.load + 0.12 * s.spindle_speed + e(0.50))

    score = (1.00 * s.bearing_temp + 0.70 * s.vibration + 0.80 * s.tool_wear
             - 0.50 * s.coolant_flow - 4.60)
    p = 1.0 / (1.0 + np.exp(-1.6 * score))
    return n, float(p)


def simulate(n: int = 6000, seed: int = 0, do: dict | None = None,
             drift: float = 0.0, warmup: int = 300):
    """Generate a telemetry run. Returns a physical-unit DataFrame."""
    rng = np.random.default_rng(seed)
    s = State(ambient_temp=rng.normal(0, 1), humidity=rng.normal(0, 1),
              coolant_flow=rng.normal(0, 1), spindle_speed=rng.normal(0, 1),
              feed_rate=rng.normal(0, 1), pump_age=rng.normal(0, 1),
              tool_wear=-0.3, load=rng.normal(0, 1), oil_pressure=rng.normal(0, 1),
              bearing_temp=rng.normal(0, 1), vibration=rng.normal(0, 1),
              power_draw=rng.normal(0, 1))
    rows, probs = [], []
    for t in range(n + warmup):
        s, p = step(s, rng, do=do, drift=drift)
        if t >= warmup:
            rows.append(asdict(s))
            probs.append(p)
    df = pd.DataFrame(rows)
    for c in df.columns:
        mu, sd, _ = SPEC[c]
        df[c] = df[c] * sd + mu
    df["failure"] = (rng.random(len(df)) < np.array(probs)).astype(float)
    df.attrs["p"] = np.array(probs)
    return df


def rollout(state_phys: dict, do: dict | None = None, H: int = 60,
            seed: int = 0, drift: float = 0.0):
    """Ground-truth counterfactual: continue the plant for H steps under do()."""
    rng = np.random.default_rng(seed)
    s = State(**{k: (state_phys[k] - SPEC[k][0]) / SPEC[k][1] for k in State.__annotations__})
    do_z = {k: (v - SPEC[k][0]) / SPEC[k][1] for k, v in (do or {}).items()}
    ps, traj = [], []
    for _ in range(H):
        s, p = step(s, rng, do=do_z, drift=drift)
        ps.append(p)
        traj.append(s.bearing_temp * SPEC["bearing_temp"][1] + SPEC["bearing_temp"][0])
    return float(np.mean(ps)), float(np.mean(ps[len(ps) // 3:])), np.array(traj), float(s.tool_wear)


if __name__ == "__main__":
    d = simulate(6000, seed=1)
    print("failure rate:", round(d["failure"].mean(), 4))
    print(d[OBSERVED].corr()["failure"].drop("failure").sort_values(ascending=False).round(3).to_string())
    last = d.iloc[-1].to_dict()
    print("baseline next 30 min:", round(rollout(last, None)[1], 3))
    for iv in [{"coolant_flow": 46.0}, {"spindle_speed": 7200.0}, {"humidity": 63.0}]:
        print(iv, "->", round(rollout(last, iv)[1], 3))
