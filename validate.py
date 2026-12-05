"""
Validation: does the twin actually tell the truth?

Three checks, all scored against the simulator:

1. Structure recovery  - discovered edges vs the known ground-truth graph.
2. Counterfactual accuracy - predicted risk under do() vs the simulator's true
   risk under the same do(), against an association-only predictor (what a
   correlation dashboard or feature-importance table would tell you).
3. Decoy test - a variable with strong spurious association and zero causal
   effect must be reported as inert.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulator import CONTROLLABLE, rollout


def _naive_risk(df: pd.DataFrame, history: pd.DataFrame, var: str, new_value: float,
                base_risk: float):
    """Association-only predictor: univariate logistic fit of fault on lagged var."""
    x = df[var].to_numpy()[:-1]
    y = df["failure"].to_numpy()[1:]
    xm, xs = float(x.mean()), float(x.std() or 1.0)
    z = (x - xm) / xs
    A = np.column_stack([np.ones(len(z)), z])
    beta = np.zeros(2)
    for _ in range(40):
        eta = np.clip(A @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = np.clip(p * (1 - p), 1e-8, None)
        Hm = A.T @ (A * W[:, None]) + 1e-6 * np.eye(2)
        try:
            beta += np.linalg.solve(Hm, A.T @ (y - p))
        except np.linalg.LinAlgError:
            break
    cur = float(history[var].iloc[-1])
    p_of = lambda v: float(1 / (1 + np.exp(-np.clip(  # noqa: E731
        beta[0] + beta[1] * ((v - xm) / xs), -30, 30))))
    return p_of(new_value), p_of(cur)


def counterfactual_benchmark(scm, df: pd.DataFrame, operating_point: pd.Series,
                             cases: list, H: int = 60, seed: int = 0,
                             per_case: int = 4):
    """cases: [(history_df, truth_state_dict), ...]"""
    rng = np.random.default_rng(seed)
    rows = []
    for hist, state in cases:
        base_twin = scm.rollout(hist, H=H, n_samples=300, seed=seed)["risk"]
        base_true = rollout(state, None, H=H, seed=seed)[0]
        picks = []
        for _ in range(per_case):
            v = CONTROLLABLE[int(rng.integers(0, len(CONTROLLABLE)))]
            d = float(rng.choice([-20, -15, -10, -7, 7, 10, 15, 20]))
            picks.append((v, d))
        picks.append(("coolant_flow", 15))
        picks.append(("humidity", 15))
        for v, d in picks:
            new_val = float(operating_point[v] * (1 + d / 100.0))
            twin = scm.rollout(hist, do={v: new_val}, H=H, n_samples=300, seed=seed)["risk"]
            true = rollout(state, {v: new_val}, H=H, seed=seed)[0]
            naive, naive_base = _naive_risk(df, hist, v, new_val, base_true)
            rows.append({"var": v, "delta_pct": d, "twin": float(twin),
                         "naive": float(naive), "true": float(true),
                         "base_twin": float(base_twin), "base_true": float(base_true),
                         "base_naive": float(naive_base)})
    out = pd.DataFrame(rows)
    d_twin = out["twin"] - out["base_twin"]
    d_true = out["true"] - out["base_true"]
    d_naive = out["naive"] - out["base_naive"]
    return {
        "n_cases": int(len(out)),
        "delta_mae_twin": round(float(np.mean(np.abs(d_twin - d_true))), 4),
        "delta_mae_naive": round(float(np.mean(np.abs(d_naive - d_true))), 4),
        "delta_sign_twin": round(float(np.mean(np.sign(d_twin) == np.sign(d_true))), 3),
        "delta_sign_naive": round(float(np.mean(np.sign(d_naive) == np.sign(d_true))), 3),
        "delta_corr_twin": round(float(np.corrcoef(d_twin, d_true)[0, 1]), 3)
        if d_twin.std() > 0 and d_true.std() > 0 else 0.0,
        "delta_corr_naive": round(float(np.corrcoef(d_naive, d_true)[0, 1]), 3)
        if d_naive.std() > 0 and d_true.std() > 0 else 0.0,
        "mae_twin": round(float(np.mean(np.abs(out["twin"] - out["true"]))), 4),
        "mae_naive": round(float(np.mean(np.abs(out["naive"] - out["true"]))), 4),
        "corr_twin": round(float(np.corrcoef(out["twin"], out["true"])[0, 1]), 3),
        "corr_naive": round(float(np.corrcoef(out["naive"], out["true"])[0, 1]), 3),
        "sign_agreement_twin": round(float(np.mean(
            np.sign(out["twin"] - out["base_twin"]) == np.sign(out["true"] - out["base_true"]))), 3),
        "sign_agreement_naive": round(float(np.mean(
            np.sign(out["naive"] - out["base_true"]) == np.sign(out["true"] - out["base_true"]))), 3),
        "rows": out.round(4).to_dict("records"),
    }


def decoy_test(scm, df: pd.DataFrame, history: pd.DataFrame, operating_point: pd.Series,
               H: int = 60, seed: int = 0, state: dict | None = None):
    corr = df.corr()["failure"].drop("failure")
    base = scm.rollout(history, H=H, n_samples=300, seed=seed)["risk"]
    state = state or history.iloc[-1].to_dict()
    rows = []
    for v in corr.index:
        if v not in CONTROLLABLE:
            continue
        new_val = float(operating_point[v] * 1.15)
        twin = scm.rollout(history, do={v: new_val}, H=H, n_samples=300, seed=seed)["risk"]
        true = rollout(state, {v: new_val}, H=H, seed=seed)[0]
        rows.append({"var": v, "corr": round(float(corr[v]), 3),
                     "twin_effect": round(float(twin - base), 4),
                     "true_effect": round(float(true - base), 4)})
    return pd.DataFrame(rows).sort_values("corr", ascending=False).to_dict("records")
