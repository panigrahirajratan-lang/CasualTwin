"""
Structural equation model fitted on the discovered graph, plus the what-if
(counterfactual) simulator built on it.

For a discovered lagged graph the SCM is a set of per-node equations:

    x_j(t) = c_j + sum_k b_jk * x_k(t - lag_k) + e_j(t)

Continuous nodes get an OLS fit with an empirical residual pool (resampled
during simulation, so uncertainty propagates rather than being averaged away).
The fault indicator is binary, so it gets a logistic fit and contributes its
probability directly.

Simulation under do(X = x) follows Pearl's mutilation rule: X's own equation is
deleted and X is clamped. Because every edge is time-ordered, the resulting
system is acyclic and rolls forward deterministically in structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _logistic(Xm, y, iters=40, ridge=1e-6):
    n, k = Xm.shape
    beta = np.zeros(k)
    for _ in range(iters):
        eta = np.clip(Xm @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = np.clip(p * (1 - p), 1e-8, None)
        grad = Xm.T @ (y - p) - ridge * beta
        H = Xm.T @ (Xm * W[:, None]) + ridge * np.eye(k)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


@dataclass
class NodeModel:
    name: str
    intercept: float
    parents: list            # [(name, lag, coef)]
    binary: bool = False
    residuals: np.ndarray = field(default_factory=lambda: np.zeros(0))
    temperature: float = 1.0  # Platt scaling on the fault head


class SCM:
    """Fitted structural causal model with counterfactual rollout."""

    def __init__(self, df: pd.DataFrame, graph, max_lag: int):
        self.cols = list(df.columns)
        self.max_lag = max_lag
        self.mu = df.mean()
        self.sd = df.std().replace(0, 1.0)
        self.bin_cols = [c for c in self.cols
                         if df[c].notna().all() and set(pd.unique(df[c])) <= {0.0, 1.0}]
        Z = (df - self.mu) / self.sd
        for c in self.bin_cols:          # never standardise an indicator
            Z[c] = df[c]
        self.Z = Z
        self.models: dict[str, NodeModel] = {}
        self.graph = graph
        for node in self.cols:
            self.models[node] = self._fit_node(node, Z, graph)

    # -- fitting ---------------------------------------------------------
    def _fit_node(self, node, Z: pd.DataFrame, graph) -> NodeModel:
        L = self.max_lag
        parents = [(e["cause"], e["lag"]) for e in graph.parents(node)]
        T = len(Z) - L
        y = Z[node].to_numpy()[L:]
        if parents:
            A = np.column_stack([np.ones(T)] + [Z[c].to_numpy()[L - l: len(Z) - l] for c, l in parents])
        else:
            A = np.ones((T, 1))
        is_bin = bool(np.all(np.isin(np.unique(y), [0.0, 1.0])))
        if is_bin:
            cut = int(0.7 * T)
            beta = _logistic(A[:cut], y[:cut])
            eta = A @ beta
            # temperature scaling on the held-out tail: fixes over-confidence
            # caused by latent drivers that the graph cannot see
            Ts = np.linspace(0.5, 4.0, 71)
            best, best_nll = 1.0, np.inf
            for Tv in Ts:
                pv = 1 / (1 + np.exp(-np.clip(eta[cut:] / Tv, -30, 30)))
                pv = np.clip(pv, 1e-9, 1 - 1e-9)
                nll = -float(np.sum(y[cut:] * np.log(pv) + (1 - y[cut:]) * np.log(1 - pv)))
                if nll < best_nll:
                    best, best_nll = float(Tv), nll
            p = 1 / (1 + np.exp(-np.clip(eta / best, -30, 30)))
            resid = y - p
            return NodeModel(node, float(beta[0]), [(c, l, float(b)) for (c, l), b in zip(parents, beta[1:])],
                             True, resid, best)
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        return NodeModel(node, float(beta[0]), [(c, l, float(b)) for (c, l), b in zip(parents, beta[1:])],
                         False, resid)

    # -- simulation ------------------------------------------------------
    def rollout(self, history: pd.DataFrame, do: dict | None = None, H: int = 60,
                n_samples: int = 400, seed: int = 0, residuals: np.ndarray | None = None):
        """Counterfactual rollout.

        history : last `max_lag` rows of observed telemetry (physical units).
        do      : {column: physical value} clamped for the whole horizon.
        Returns dict with per-step fault probability and per-variable trajectories.
        """
        do = do or {}
        rng = np.random.default_rng(seed)
        L = self.max_lag
        hist = history.tail(L)
        # z-space window: shape (L, V)
        win = ((hist[self.cols] - self.mu) / self.sd).to_numpy()
        V = len(self.cols)
        idx = {c: i for i, c in enumerate(self.cols)}

        # replicate window across samples
        state = np.repeat(win[None, :, :], n_samples, axis=0)   # (S, L, V)
        do_z = {idx[c]: (v - self.mu[c]) / self.sd[c] for c, v in do.items()}

        if residuals is None:
            # one residual matrix per node, fixed for the whole horizon so that
            # every candidate intervention is scored on identical randomness
            resid = {n: rng.choice(m.residuals, size=(H, n_samples), replace=True)
                     for n, m in self.models.items() if not m.binary}
        else:
            resid = residuals

        traj = {c: np.zeros((H, n_samples)) for c in self.cols}
        p_fail = np.zeros((H, n_samples))

        for t in range(H):
            cur = np.zeros((n_samples, V))
            for c, i in idx.items():
                m = self.models[c]
                if i in do_z:
                    cur[:, i] = do_z[i]
                    continue
                val = np.full(n_samples, m.intercept)
                for (pname, lag, coef) in m.parents:
                    val = val + coef * state[:, L - lag, idx[pname]]
                if m.binary:
                    p = 1 / (1 + np.exp(-np.clip(val / m.temperature, -30, 30)))
                    cur[:, i] = p
                    p_fail[t] = p
                else:
                    cur[:, i] = val + resid[c][t]
            state = np.concatenate([state[:, 1:, :], cur[:, None, :]], axis=1)
            for c, i in idx.items():
                traj[c][t] = cur[:, i]

        out = {}
        for c in self.cols:
            z = traj[c]
            out[c] = z if c in self.bin_cols else z * self.sd[c] + self.mu[c]
        return {"risk_steps": p_fail.mean(axis=1),
                "risk": float(p_fail.mean()),
                "traj": out,
                "residuals": resid}

    def forecast(self, history, H=60, n_samples=400, seed=0):
        return self.rollout(history, do=None, H=H, n_samples=n_samples, seed=seed)
