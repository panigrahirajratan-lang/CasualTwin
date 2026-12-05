"""
Intervention recommendation engine.

Given the fitted SCM, the current plant state and an operational constraint
(risk must come down to `target`), search the space of single and paired
setpoint moves, price each one with a cost model, and return the smallest
intervention that clears the constraint. Bootstrap refits of the SCM give every
recommendation a confidence interval instead of a point estimate.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .simulator import INTERVENTION_COST

SINGLE_DELTAS = [-20, -15, -10, -7, -5, 5, 7, 10, 15, 20]
PAIR_DELTAS = [-15, -7, 7, 15]


def _cost(moves: dict) -> float:
    return float(sum(INTERVENTION_COST.get(v, 1.0) * abs(d) for v, d in moves.items()))


def to_physical(moves: dict, operating_point: pd.Series) -> dict:
    return {v: float(operating_point[v] * (1 + d / 100.0)) for v, d in moves.items()}


def build_grid(variables, pairs: bool = True):
    grid = [{v: d} for v in variables for d in SINGLE_DELTAS]
    if pairs:
        for a, b in itertools.combinations(variables, 2):
            for da in PAIR_DELTAS:
                for db in PAIR_DELTAS:
                    grid.append({a: da, b: db})
    return grid


def evaluate(scm, history, moves, operating_point, H=60, n_samples=300, seed=11,
             residuals=None):
    do = to_physical(moves, operating_point)
    out = scm.rollout(history, do=do, H=H, n_samples=n_samples, seed=seed,
                      residuals=residuals)
    return out


def bootstrap_scms(df: pd.DataFrame, graph, max_lag: int, B: int = 16,
                   block: int = 250, seed: int = 0):
    """Moving-block bootstrap refits: keeps autocorrelation intact."""
    from .scm import SCM
    rng = np.random.default_rng(seed)
    n = len(df)
    models = []
    for b in range(B):
        starts = rng.integers(0, n - block, size=int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        models.append(SCM(df.iloc[idx].reset_index(drop=True), graph, max_lag))
    return models


def recommend(scm, history, operating_point, variables, target: float = 0.10,
              H: int = 60, n_samples: int = 300, seed: int = 11,
              boot_models=None, top_k: int = 6, pairs: bool = True):
    """Return a ranked recommendation table."""
    base = evaluate(scm, history, {}, operating_point, H, n_samples, seed)
    base_risk = base["risk"]
    resid = base["residuals"]

    rows = []
    for moves in build_grid(variables, pairs=pairs):
        out = evaluate(scm, history, moves, operating_point, H, n_samples, seed,
                       residuals=resid)
        rows.append({
            "moves": moves,
            "risk": out["risk"],
            "reduction": base_risk - out["risk"],
            "cost": _cost(moves),
            "feasible": out["risk"] <= target,
        })
    df = pd.DataFrame(rows)

    # rank: feasible first, then cheapest, then lowest risk
    df = df.sort_values(["feasible", "cost", "risk"], ascending=[False, True, True])
    df = df.reset_index(drop=True)

    # confidence intervals for the leading candidates
    df["ci_low"] = np.nan
    df["ci_high"] = np.nan
    if boot_models:
        for i in range(min(top_k, len(df))):
            moves = df.loc[i, "moves"]
            risks = [evaluate(m, history, moves, operating_point, H, 200, seed)["risk"]
                     for m in boot_models]
            df.loc[i, "ci_low"] = float(np.percentile(risks, 5))
            df.loc[i, "ci_high"] = float(np.percentile(risks, 95))
    return base_risk, df


def explain(moves: dict, base_risk: float, risk: float, ci=None, cost=None) -> str:
    parts = []
    for v, d in moves.items():
        parts.append(f"{'raise' if d > 0 else 'lower'} {v.replace('_', ' ')} by {abs(d)}%")
    head = " and ".join(parts)
    line = (f"{head} moves 30-minute fault risk from {base_risk*100:.1f}% to "
            f"{risk*100:.1f}%")
    if ci:
        line += f" (90% CI {ci[0]*100:.1f}-{ci[1]*100:.1f}%)"
    if cost is not None:
        line += f" at an operating cost of {cost:.1f} units"
    return line + "."
