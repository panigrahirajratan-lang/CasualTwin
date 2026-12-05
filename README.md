**# CausalTwin

**A causal digital twin that tells you why a machine is failing — and what to change to stop it.**

Submission for **SNH-AI-01 (CausalTwin)**, SpectoV National Hackathon 2026, AI track.

Most predictive maintenance stops at *"failure probability 82%"*. An operator cannot act on a
probability. CausalTwin answers the next question: *"reduce parameter X by 7% and failure
probability drops by Y%"* — and it can show you the coefficient that says so.

---

## Quickstart

```bash
pip install -r requirements.txt
python run_demo.py          # ~15 s: telemetry -> graph -> twin -> recommendation -> validation
python build_dashboard.py   # renders dashboard.html from results.json
```

`run_demo.py` writes `results.json` and `data/telemetry.csv`. Everything in the dashboard and in
the submission document is read from that results file.

---

## What it does

| Stage | Module | What happens |
|---|---|---|
| Ingest | `causaltwin/simulator.py` | 11 sensor channels + fault events at 30 s resolution, 2 latent drivers hidden |
| Discover | `causaltwin/discovery.py` | PCMCI: lagged parent selection, MCI conditional-independence pruning, BIC pruning |
| Twin | `causaltwin/scm.py` | Per-node structural equations; logistic + temperature-calibrated fault head |
| Decide | `causaltwin/intervene.py` | `do(X=x)` rollouts over single/paired setpoint moves, cost model, bootstrap CIs |
| Explain | `build_dashboard.py` | Smallest effective intervention, predicted effect, confidence, causal path |
| Validate | `causaltwin/validate.py` | Scores every prediction against the simulator's true counterfactual |

---

## Results (seed 1, 6,000 samples)

| Measure | Value |
|---|---|
| Causal graph recovery | **91% F1** (P 88%, R 94%), 15/16 true edges |
| Counterfactual Δ-risk MAE | **0.033** vs **0.129** for an association-only model (3.9× better) |
| Correlation with true Δ | **0.95** vs 0.35 |
| Direction agreement | **0.96** vs 0.54 |
| Worst 30-min window | fault risk **22% → 5%** (simulator-verified) |
| Runtime | **< 15 s**, single CPU core |

### The point of the whole project, in one table

| Lever | corr. with fault | best move | true 30-min risk |
|---|---|---|---|
| Humidity | **+0.26** (highest of any controllable) | ±20% | 22% (no effect) |
| Spindle speed | +0.07 (almost none) | −20% | **8%** |

A feature-importance table ranks these two the wrong way round. CausalTwin ranks them correctly,
because it tests interventions rather than associations.

---

## How the causal part works

1. **Lagged parent selection.** Each variable is regressed on every variable's lags 1–2; significant
   coefficients become candidate parents. Autocorrelation is absorbed here instead of being
   mistaken for a contemporaneous cause.
2. **Momentary conditional independence.** Every candidate edge is retested while conditioning on
   the target's other candidate parents *and* on the cause's own parents, shifted by the same lag.
   This removes edges produced by a shared driver.
3. **BIC pruning.** A parent is dropped when removing it improves that node's BIC — this kills the
   redundant second-lag echo of a real first-lag edge.
4. **Orientation is free.** Every edge is time-ordered (cause at *t−l*, effect at *t*), so the graph
   is a DAG by construction. No orientation heuristic, no undirected edges.
5. **Interventions** follow Pearl's mutilation rule: delete the intervened node's equation, clamp it,
   roll the rest forward 60 steps. All candidates are scored on an identical residual draw, so
   comparisons are paired.

---

## Honest limitations

- **The data is simulated.** A 12-variable CNC cell was built specifically so that ground truth
  exists and the twin can be scored. Real plant data is the next step, not a completed claim.
- **Dynamics are linear in the parents.** Real thermal/mechanical response saturates.
- **The twin over-predicts at extreme states** (35% forecast vs 22% true at the reported incident).
  Cause: latent tool wear is absorbed into the coefficients of bearing temperature and vibration,
  making the fault head too sensitive at the tail. It over-alarms rather than under-alarms, and it is
  reported rather than hidden.
- **Latent confounding is documented, not solved.** A latent-variable SEM would be the principled fix.
- **Stationary regime assumed.** No regime-change detection yet.

---

## Disclosure

Python 3.12 + NumPy, pandas, SciPy. Causal discovery, the SEM fit, the counterfactual simulator, the
bootstrap and the intervention search are implemented from scratch here — no causal-inference
library. The dashboard is one self-contained HTML file with inline SVG, no charting library, no
external assets. The plant simulator is original code written for this submission, and its
ground-truth structure is deliberately visible in `causaltwin/simulator.py` so the validation can be
checked and criticised.

## Repository layout

```
causaltwin/
  simulator.py   ground-truth plant + true counterfactual rollouts
  discovery.py   PCMCI + BIC pruning -> lagged causal graph
  scm.py         structural equation model + do() rollout
  intervene.py   cost-constrained intervention search + bootstrap
  validate.py    structure recovery, counterfactual benchmark, decoy test
run_demo.py      end-to-end run -> results.json
build_dashboard.py  results.json -> dashboard.html
```
