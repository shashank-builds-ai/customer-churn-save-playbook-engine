# Customer Churn Save Playbook Engine

Which B2B SaaS accounts will churn, why, and which save play should a CSM
run on each — given finite CSM hours and a finite discount budget?
Implemented **from scratch in pure Python** — zero runtime dependencies,
Python ≥ 3.11, standard library only.

The forward-deployed-engineer framing: a churn score alone changes
nothing. What a customer-success org needs is a *priced, capacity-aware
action list* — these accounts, these plays, this many CSM hours, this
much discount — with commercial guardrails enforced in code (no discount
without a value plan) instead of in a wiki page nobody reads during a
quarter-end save scramble.

All data is **synthetic** (a seeded generator with labelled churn
outcomes; the hidden true model differs from the scoring model and
includes an unobserved fit/competitor term). The numbers below measure
this pipeline on simulated patterns — they are not a claim about any real
customer base.

## Measured results (synthetic holdout)

From an actual run of `churn-save evaluate --n 3000 --seed 1234`
(3,000 accounts, 26.3% churned; CSM capacity 3,600 hours, discount budget
1.2% of total ARR = $2.50M; all strategies under identical constraints):

| Metric | Result |
|---|---|
| Churn AUC | **0.830** |
| Precision in riskiest decile | **0.823** (vs 0.263 base rate) |
| Brier score | 0.134 |
| Calibration (predicted → observed, quintiles) | 0.036→0.045, 0.084→0.080, 0.162→0.162, 0.322→0.345, 0.671→0.682 |
| **Plan expected retained ARR** (859 assignments) | **$9,711,724** |
| Plan simulated realised net | **+$9,126,339** |
| Highest-ARR-first expected / realised | $7,582,217 / +$7,955,245 |
| Random-order expected / realised | $2,765,837 / +$3,065,850 |

Realised net is simulated on outcomes: a play only retains ARR if the
account actually churned in the label *and* the play's efficacy roll
succeeds, minus discount and CSM-hour costs. The optimised plan beats
highest-ARR-first (the usual heuristic) by ~28% on expected retained ARR
under the same hours and discount budget, and random assignment by ~3.5×
— because it spends scarce CSM time where churn probability × efficacy ×
ARR per hour is highest, not merely where ARR is largest.

87 tests, all passing (`pytest -q`).

## The business problem

CS teams drown in health-score dashboards and still lose accounts,
because the binding constraints are never modelled: a CSM team has fixed
hours this quarter, discount authority is capped, and the reflex save
play — a discount — is often the worst one (it trains procurement, burns
margin, and does nothing for the broken integration that actually caused
the churn risk). The fix is to join **explainable risk** (health drivers a
CSM can say out loud in a QBR), a **play catalog with real costs and
efficacies**, and **constrained selection** that maximises expected
retained ARR per scarce hour and discount dollar — with guardrails so
commercial plays cannot fire without a value plan.

## Features

- **Account health score (0–100)** — six weighted, explainable components
  (usage trend, adoption, support, billing, relationship, integration),
  banded healthy/watch/at-risk/critical, with the top risk drivers in
  plain language.
- **Churn probability** — from-scratch logistic scoring over usage
  decline, seat utilisation, weekly activity, support burden, CSAT,
  exec silence, sponsor change, integration health, billing delinquency,
  renewal proximity, and module breadth, with ranked log-odds drivers.
  Missing CSAT is neutral, never punished.
- **Save-play catalog (7 plays)** — training sprint, executive business
  review, integration fix, support escalation, sponsor re-engagement,
  success-plan workshop, and a guardrailed commercial discount; each
  with CSM hours, discount cost, and efficacy (relative churn reduction).
- **Guardrails in code** — no discount without a documented value plan,
  discounts capped at 15% of ARR, no discount while seriously delinquent,
  and plays only fire when the signal they address is actually present
  (no integration fix for a healthy integration).
- **Capacity/budget-constrained selection** — every eligible
  (account, play) option priced at expected retained ARR minus discount
  and loaded CSM cost; greedy knapsack by net value per unit of scarce
  resource, at most one play per account, never a negative-value play,
  low-risk accounts skipped outright.
- **Labelled synthetic evaluation** — AUC, precision@decile, Brier,
  calibration buckets, and expected + simulated-realised retained ARR
  vs. random and highest-ARR-first baselines.
- **CLI** — `demo` / `evaluate` / `plan --input file.json`, JSON on stdout.

## Architecture

```mermaid
flowchart LR
    A[Account signals<br/>usage · seats · support · billing] --> H[Health score<br/>6 explainable components]
    A --> C[Churn probability<br/>logistic + drivers]
    H --> G[Guardrails<br/>value plan · discount cap]
    C --> PRICE[Price every eligible play<br/>p × efficacy × ARR − costs]
    CAT[Play catalog<br/>hours · discount · efficacy] --> PRICE
    G --> PRICE
    PRICE --> SEL[Constrained selection<br/>CSM hours + discount budget]
    SEL --> PLAN[Save plan<br/>account → play + rationale]
    GEN[Synthetic generator<br/>labelled churn] --> EVAL[Evaluation vs<br/>random / highest-ARR]
    EVAL -.-> C
```

## Quickstart

```bash
git clone <this-repo> && cd customer-churn-save-playbook-engine
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

churn-save demo                              # riskiest accounts + save plan
churn-save evaluate --n 3000 --seed 1234
churn-save plan --input examples/sample_input.json
PYTHONPATH=src python3 examples/quickstart.py
.venv/bin/pytest -q                          # 87 tests
```

No install needed for a look: `PYTHONPATH=src python3 -m churn_save.cli demo`.

## Capacity & budget sensitivity

A single plan says what to do with the CSM hours and discount budget
you have; leadership asks what *more* would buy. `sensitivity_sweep`
re-runs the constrained planner over a capacity × budget multiplier
grid and reports, per scenario, assignments, expected retained ARR,
net value, which constraint is binding (≥98% utilised), and the
marginal net value of each extra CSM hour / discount dollar versus
the base (1.0×, 1.0×) scenario — plus the knee: the first capacity
multiplier whose marginal value per extra hour drops below a stated
threshold (default $500/h). On the synthetic demo book below the knee
is 1.25× capacity; past that, extra hours buy little because the
high-value plays are already funded. That number measures the
planner on seeded synthetic accounts, not a real book.

```bash
churn-save sensitivity --n 300 --seed 42            # JSON sweep
churn-save sensitivity --n 300 --seed 42 --format csv
```

```python
from churn_save import generate_accounts, sensitivity_sweep
accounts = [c.account for c in generate_accounts(n=300, seed=42)]
report = sensitivity_sweep(accounts, base_capacity_hours=360.0,
                           base_discount_budget_usd=50_000.0,
                           budget_multipliers=(0.5, 1.0, 2.0))
print(report.knee_capacity_multiplier)             # where returns flatten
print(report.to_csv())                              # spreadsheet-ready
```

## Design choices

- **Explainability is the product.** Every health score and churn
  probability decomposes into named drivers with the actual signal
  values, so a CSM can defend the play choice to their manager and the
  customer.
- **Guardrails as code, not policy docs.** `eligibility_reason()` returns
  the human-readable blocking reason, which surfaces in plans and tests —
  a discount blocked for "no value plan" is a prompt to go build one.
- **Optimise the scarce resources.** Selection ranks by net value per
  share of CSM capacity and discount budget consumed, so a 4-hour
  sponsor re-engagement on a mid-size at-risk account can correctly beat
  a 14-hour integration fix on a larger, safer one.
- **Honest evaluation.** The generator's true churn model has different
  weights plus an unobserved term; realised value is simulated from
  labels and per-account save rolls, and baselines get the same
  constraints and the same best-play pricing.
- **Fail loudly at the boundary.** Accounts validate at construction
  (seat counts, signal ranges, severe ≤ total tickets), so CRM data
  quality problems surface immediately.

## Layout

```
src/churn_save/
  models.py      validated domain dataclasses
  scoring.py     health score + logistic churn probability + drivers
  playbook.py    7-play catalog, eligibility, commercial guardrails
  planning.py    play pricing + capacity/budget-constrained selection
  synthetic.py   seeded labelled generator (hidden true model)
  evaluation.py  AUC / precision@k / calibration / retained ARR vs baselines
  sensitivity.py capacity/budget sensitivity sweep + marginal economics
  cli.py         demo | evaluate | plan | sensitivity (JSON/CSV)
examples/        sample_input.json, quickstart.py
tests/           87 tests
```

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Shashank Narayandas.
