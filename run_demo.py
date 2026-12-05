"""
CausalTwin end-to-end demo.

    python run_demo.py            # writes data/, results.json

Runs the whole pipeline on the simulated CNC cell: discover the causal graph,
fit the twin, let the twin pick the worst 30-minute window in the run, run the
what-if analysis and the intervention search there, then score everything
against the simulator's true counterfactuals.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from causaltwin.discovery import discover, score_graph
from causaltwin.intervene import (bootstrap_scms, explain, recommend, to_physical)
from causaltwin.scm import SCM
from causaltwin.simulator import (CONTROLLABLE, INTERVENTION_COST, LATENT, OBSERVED,
                                  TRUE_OBSERVED, rollout, simulate)
from causaltwin.validate import counterfactual_benchmark, decoy_test

H = 60          # horizon in steps (60 x 30 s = 30 minutes)
N = 6000        # 50 hours of 30 s telemetry
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")


def main(seed: int = 1):
    t0 = time.time()
    os.makedirs("data", exist_ok=True)

    # ---- 1. telemetry -------------------------------------------------
    raw = simulate(N, seed=seed)
    # the plant has latent drivers; the engine must never see them
    df = raw[[c for c in raw.columns if c not in LATENT]].copy()
    df.to_csv("data/telemetry.csv", index=False)
    op = df[OBSERVED].mean()
    corr_all = df.corr()["failure"].drop("failure")

    # ---- 2. discovery --------------------------------------------------
    graph = discover(df, max_lag=2)
    gmetrics = score_graph(graph, TRUE_OBSERVED)

    # ---- 3. twin -------------------------------------------------------
    scm = SCM(df, graph, max_lag=2)

    # ---- 4. let the twin find the worst window in the run --------------
    trail = df["failure"].rolling(H).mean()
    t_star = int(trail.idxmax()) + 1
    cands = [int(c) for c in trail.nlargest(12).index]
    scores = [float(trail[c]) for c in cands]
    history = df.iloc[t_star - 2:t_star]
    state = raw.iloc[t_star - 1].to_dict()

    base = scm.rollout(history, H=H, n_samples=500, seed=11)
    base_true = rollout(state, None, H=H, seed=7)[0]

    # ---- 5. recommendation search --------------------------------------
    boots = bootstrap_scms(df, graph, 2, B=16, seed=3)
    base_risk, table = recommend(scm, history, op, CONTROLLABLE, target=0.10,
                                 H=H, n_samples=400, seed=11, boot_models=boots)
    top = table.head(6).to_dict("records")
    best = table.iloc[0]
    best_moves = best["moves"]
    best_do = to_physical(best_moves, op)

    # what-if trajectories for the chart
    cf = scm.rollout(history, do=best_do, H=H, n_samples=500, seed=11)
    true_best = rollout(state, best_do, H=H, seed=7)[0]

    # ---- 5b. sensitivity: best single move per lever ---------------------
    from causaltwin.intervene import SINGLE_DELTAS, evaluate as ev
    sens = []
    for v in CONTROLLABLE:
        best_r, best_d = 1e9, 0
        for d in SINGLE_DELTAS:
            r = ev(scm, history, {v: d}, op, H=H, n_samples=300, seed=11)["risk"]
            if r < best_r:
                best_r, best_d = r, d
        tr = rollout(state, to_physical({v: best_d}, op), H=H, seed=7)[0]
        sens.append({"var": v, "best_delta": best_d, "twin_risk": round(float(best_r), 4),
                     "true_risk": round(float(tr), 4),
                     "corr": round(float(corr_all[v]), 4),
                     "cost": float(INTERVENTION_COST[v] * abs(best_d))})
    sens.sort(key=lambda x: x["twin_risk"])
    cheapest = min(table.to_dict("records"), key=lambda r: r["cost"])

    # ---- 6. validation --------------------------------------------------
    states = []
    for t in [t_star] + cands[1:4]:
        states.append((df.iloc[t - 2:t], raw.iloc[t - 1].to_dict()))
    bench = counterfactual_benchmark(scm, df, op, states, H=H, seed=0, per_case=4)
    decoy = decoy_test(scm, df, history, op, H=H, seed=0, state=state)

    # ---- 7. bundle ------------------------------------------------------
    res = {
        "meta": {
            "n_rows": int(len(df)),
            "horizon_steps": H,
            "horizon_minutes": H // 2,
            "base_fault_rate": round(float(df["failure"].mean()), 4),
            "runtime_sec": round(time.time() - t0, 1),
            "max_lag": 2,
            "n_eff": round(float(graph.n_eff), 1),
        },
        "operating_point": {k: round(float(v), 3) for k, v in op.items()},
        "correlation": {k: round(float(v), 4) for k, v in corr_all.sort_values(ascending=False).items()},
        "graph": {
            "metrics": gmetrics,
            "edges": [{"cause": e["cause"], "effect": e["effect"], "lag": e["lag"],
                       "r": round(abs(e["r"]), 3), "p": e["p"]}
                      for e in graph.edges if not e["self"]],
            "self_edges": [{"cause": e["cause"], "effect": e["effect"], "lag": e["lag"],
                            "r": round(abs(e["r"]), 3)}
                           for e in graph.edges if e["self"]],
            "true_edges": sorted([list(x) for x in TRUE_OBSERVED]),
        },
        "incident": {
            "t_star": t_star,
            "hours_into_run": round(t_star * 30 / 3600, 2),
            "state": {k: round(float(v), 3) for k, v in state.items()},
            "base_risk_twin": round(float(base["risk"]), 4),
            "base_risk_true": round(float(base_true), 4),
            "risk_steps": [round(float(x), 4) for x in base["risk_steps"]],
            "cf_risk_steps": [round(float(x), 4) for x in cf["risk_steps"]],
            "cf_risk_twin": round(float(cf["risk"]), 4),
            "cf_risk_true": round(float(true_best), 4),
            "bearing_temp_base": [round(float(x), 2) for x in base["traj"]["bearing_temp"].mean(axis=1)],
            "bearing_temp_cf": [round(float(x), 2) for x in cf["traj"]["bearing_temp"].mean(axis=1)],
            "vibration_base": [round(float(x), 2) for x in base["traj"]["vibration"].mean(axis=1)],
            "vibration_cf": [round(float(x), 2) for x in cf["traj"]["vibration"].mean(axis=1)],
        },
        "recommendation": {
            "best_moves": best_moves,
            "best_do": {k: round(v, 2) for k, v in best_do.items()},
            "explanation": explain(best_moves, float(base_risk), float(best["risk"]),
                                   ci=(best["ci_low"], best["ci_high"]), cost=float(best["cost"])),
            "table": [{**{k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                          for k, v in r.items() if k != "moves"},
                       "moves": r["moves"]} for r in top],
        },
        "sensitivity": sens,
        "cheapest_trap": {"moves": cheapest["moves"], "cost": cheapest["cost"],
                          "risk": round(float(cheapest["risk"]), 4)},
        "validation": {"benchmark": bench, "decoy": decoy},
        "cost_model": INTERVENTION_COST,
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)

    print(f"fault rate {res['meta']['base_fault_rate']:.3f} | graph F1 "
          f"{gmetrics['f1']:.2f} (P {gmetrics['precision']:.2f} / R {gmetrics['recall']:.2f})")
    print(f"incident t={t_star} ({res['incident']['hours_into_run']} h in) "
          f"twin risk {base['risk']:.3f} / true {base_true:.3f}")
    print("recommended:", res["recommendation"]["explanation"])
    print(f"delta-MAE twin {bench['delta_mae_twin']:.3f} vs association-only "
          f"{bench['delta_mae_naive']:.3f} | sign {bench['delta_sign_twin']:.2f} vs "
          f"{bench['delta_sign_naive']:.2f}")
    print(f"written -> {OUT}  ({res['meta']['runtime_sec']}s)")


if __name__ == "__main__":
    main()
