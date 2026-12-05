"""
Causal discovery: raw telemetry -> lagged causal graph.

PCMCI (Runge et al., 2019), implemented from scratch on partial correlation:

  Step 1 - PC1: for every target, regress it on all variables' lags 1..L and
           keep the significant coefficients as candidate parents.
  Step 2 - MCI: for every candidate (cause i, lag l, target j), test whether
           i@(t-l) and j@t are still dependent once we condition on j's other
           candidate parents AND i's own parents shifted back by l. This
           removes edges that are only there because of a common driver.

Every edge is time-ordered, so the graph is a DAG by construction: no
orientation heuristics, no undirected edges. Self-lags (autocorrelation) are
kept in the model but flagged so they are not reported as fault paths.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm


def _resid(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    if Z.shape[1] == 0:
        return y - y.mean()
    A = np.column_stack([np.ones(len(y)), Z])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def _pcor(y, Z, y2, Z2, n_eff):
    ra, rb = _resid(y, Z), _resid(y2, Z2)
    den = np.linalg.norm(ra) * np.linalg.norm(rb)
    if den == 0:
        return 1.0, 0.0
    r = float(np.dot(ra, rb) / den)
    r = max(min(r, 0.999999), -0.999999)
    dof = n_eff - 3
    if dof <= 0:
        return 1.0, r
    z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(dof)
    return float(2 * (1 - norm.cdf(abs(z)))), r


def effective_n(X: np.ndarray) -> float:
    """Autocorrelation-corrected sample size (Bartlett / Dawdy-Matalas)."""
    n = len(X)
    rhos = []
    for s in X.T:
        s = s - s.mean()
        d = float(s @ s)
        if d > 0:
            rhos.append(max(abs(float(s[:-1] @ s[1:]) / d), 0.0))
    rho = min(float(np.mean(rhos)), 0.99) if rhos else 0.0
    return max(n * (1 - rho) / (1 + rho), 40.0)


@dataclass
class CausalGraph:
    nodes: list
    edges: list = field(default_factory=list)     # dicts: cause, lag, effect, coef, p, r
    n_eff: float = 0.0

    def parents(self, node):
        return [e for e in self.edges if e["effect"] == node]

    def as_set(self):
        return {(e["cause"], e["effect"]) for e in self.edges if e["cause"] != e["effect"]}


def _aligned(df: pd.DataFrame, max_lag: int):
    cols = list(df.columns)
    X = df[cols].to_numpy(float)
    n = len(X)
    base = X[max_lag:]
    col = {(i, l): X[max_lag - l: n - l, i] for i in range(len(cols)) for l in range(1, max_lag + 1)}
    return cols, base, col


def select_candidates(cols, base, col, max_lag, alpha):
    """PC1: significant lagged coefficients per target."""
    T = len(base)
    design = [np.ones(T)] + [col[(i, l)] for l in range(1, max_lag + 1) for i in range(len(cols))]
    A = np.column_stack(design)
    names = [(None, 0)] + [(i, l) for l in range(1, max_lag + 1) for i in range(len(cols))]
    cand = {}
    for j, target in enumerate(cols):
        y = base[:, j]
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        dof = max(T - A.shape[1], 1)
        s2 = float(resid @ resid / dof)
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(A.T @ A)), 1e-14, None))
        t = beta / se
        p = 2 * (1 - norm.cdf(np.abs(t)))
        cand[target] = [{"cause": cols[i], "lag": l, "coef": float(beta[k]), "p": float(p[k])}
                        for k, (i, l) in enumerate(names)
                        if i is not None and p[k] <= alpha]
    return cand


def mci_prune(cols, base, col, cand, max_lag, alpha, n_eff):
    """Step 2: drop candidates explained away by the other endpoint's parents."""
    idx = {c: i for i, c in enumerate(cols)}
    keep = {}
    for target, items in cand.items():
        j = idx[target]
        survivors = []
        for e in items:
            i, l = idx[e["cause"]], e["lag"]
            cond = [(idx[o["cause"]], o["lag"]) for o in items
                    if (o["cause"], o["lag"]) != (e["cause"], e["lag"])]
            cond += [(idx[o["cause"]], o["lag"] + l) for o in cand.get(e["cause"], [])
                     if o["lag"] + l <= max_lag]
            Zc = [col[(ci, cl)] for ci, cl in cond if (ci, cl) in col]
            Z = np.column_stack(Zc) if Zc else np.empty((len(base), 0))
            p, r = _pcor(col[(i, l)], Z, base[:, j], Z, n_eff)
            if p <= alpha:
                survivors.append({**e, "p": float(p), "r": float(r)})
        keep[target] = survivors
    return keep


def bic_prune(cols, base, col, surv, max_lag):
    """Drop a parent when removing it improves BIC for that node."""
    idx = {c: i for i, c in enumerate(cols)}
    T = len(base)
    out = {}
    for target, items in surv.items():
        j = idx[target]
        y = base[:, j]
        cur = list(items)
        while len(cur) > 1:
            def bic(sel):
                A = np.column_stack([np.ones(T)] + [col[(idx[e["cause"]], e["lag"])] for e in sel])
                beta, *_ = np.linalg.lstsq(A, y, rcond=None)
                rss = float(((y - A @ beta) ** 2).sum())
                k = len(sel) + 2
                return -0.5 * T * (np.log(2 * np.pi * max(rss / T, 1e-12)) + 1) - 0.5 * k * np.log(T)
            base_bic = bic(cur)
            best, best_bic = None, base_bic
            for e in cur:
                trial = [o for o in cur if o is not e]
                b = bic(trial)
                if b > best_bic:
                    best, best_bic = e, b
            if best is None:
                break
            cur = [o for o in cur if o is not best]
        out[target] = cur
    return out


def discover(df: pd.DataFrame, max_lag: int = 2, alpha: float = 0.005,
             use_n_eff: bool = False, prune_bic: bool = True) -> CausalGraph:
    cols, base, col = _aligned(df, max_lag)
    n_eff = effective_n(base)
    cand = select_candidates(cols, base, col, max_lag, alpha)
    surv = mci_prune(cols, base, col, cand, max_lag, alpha,
                     n_eff if use_n_eff else float(len(base)))
    if prune_bic:
        surv = bic_prune(cols, base, col, surv, max_lag)
    edges = []
    for target, items in surv.items():
        for e in items:
            edges.append({"cause": e["cause"], "lag": e["lag"], "effect": target,
                          "coef": e["coef"], "p": e["p"], "r": e["r"],
                          "self": e["cause"] == target})
    edges.sort(key=lambda e: (e["effect"], -abs(e["r"])))
    return CausalGraph(nodes=cols, edges=edges, n_eff=n_eff)


def score_graph(g: CausalGraph, truth: set, drop_self: bool = True):
    got = g.as_set() if drop_self else {(e["cause"], e["effect"]) for e in g.edges}
    tp = len(got & truth)
    p = tp / len(got) if got else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "n_found": len(got), "n_true": len(truth),
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "missed": sorted(truth - got), "spurious": sorted(got - truth)}
