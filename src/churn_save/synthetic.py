"""Seeded synthetic B2B SaaS accounts with labelled churn outcomes.

SYNTHETIC DATA ONLY. A latent account-health factor drives the observed
signals, and churn labels come from a *hidden* true model whose weights
differ from the scoring model (plus an unobserved fit/competitor term), so
evaluation measures signal recovery under misspecification — not real
churn performance. Each case carries a ``save_roll`` so evaluation can
simulate whether an applied play would actually have saved a churner.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .models import Account
from .scoring import sigmoid


@dataclass(frozen=True)
class LabelledAccount:
    account: Account
    churned: bool
    save_roll: float  # play saves a churner iff save_roll < play.efficacy


def _true_churn_probability(a: Account, unobserved: float) -> float:
    logit = (
        -3.95
        + 2.5 * max(-a.usage_trend_pct, 0.0)
        - 0.8 * max(a.usage_trend_pct, 0.0)
        + 1.7 * (1.0 - a.seat_utilisation)
        + 1.2 * (1.0 - a.weekly_active_ratio)
        + 0.8 * min(a.support_tickets_90d / 25.0, 1.0)
        + 0.7 * min(a.severe_tickets_90d / 4.0, 1.0)
        + (1.05 if a.sponsor_changed else 0.0)
        + 1.45 * (1.0 - a.integration_health)
        + 1.3 * min(a.billing_delinquency_days / 60.0, 1.0)
        + 0.9 * min(a.days_since_exec_contact / 240.0, 1.0)
        - 0.11 * min(a.modules_used, 5)
        + unobserved
    )
    return sigmoid(logit)


def generate_accounts(n: int = 1000, seed: int = 42) -> list[LabelledAccount]:
    if n <= 0:
        raise ValueError("n must be > 0")
    rng = random.Random(seed)
    cases: list[LabelledAccount] = []
    for i in range(n):
        health = rng.betavariate(3.4, 1.7)  # latent 0..1, higher is healthier
        seats_total = max(5, int(math.exp(rng.gauss(4.6, 1.0))))
        utilisation = min(max(health * rng.uniform(0.55, 1.15), 0.03), 1.0)
        tickets = max(0, int(rng.gauss((1 - health) * 22, 5)))
        account = Account(
            account_id=f"ACC-{i:05d}",
            arr_usd=round(math.exp(rng.gauss(10.6, 1.05)), 2),
            seats_total=seats_total,
            seats_active=max(0, round(seats_total * utilisation)),
            usage_trend_pct=round(min(max(rng.gauss((health - 0.52) * 0.85, 0.22), -0.95), 1.6), 4),
            weekly_active_ratio=round(min(max(health * rng.uniform(0.6, 1.1), 0.02), 1.0), 4),
            support_tickets_90d=tickets,
            severe_tickets_90d=min(tickets, max(0, int(rng.gauss((1 - health) * 3.2, 1.2)))),
            csat=None if rng.random() < 0.3 else round(min(max(rng.gauss(2.6 + health * 2.1, 0.55), 1.0), 5.0), 2),
            days_since_exec_contact=max(0, int(rng.gauss((1 - health) * 230, 55))),
            sponsor_changed=rng.random() < 0.16,
            integration_health=round(min(max(health * rng.uniform(0.55, 1.2), 0.02), 1.0), 4),
            billing_delinquency_days=0 if rng.random() < 0.72 else max(1, int(rng.expovariate(1 / 26.0))),
            contract_months_remaining=round(rng.uniform(0.5, 24.0), 1),
            modules_used=max(0, min(8, int(rng.gauss(1 + health * 4.5, 1.6)))),
            has_value_plan=rng.random() < 0.45,
        )
        true_p = _true_churn_probability(account, rng.gauss(0, 0.45))
        cases.append(
            LabelledAccount(
                account=account,
                churned=rng.random() < true_p,
                save_roll=rng.random(),
            )
        )
    return cases
