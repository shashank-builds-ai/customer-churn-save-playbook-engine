"""Account health score + explainable logistic churn probability.

Health is a weighted 0-100 composite a CSM can explain in a QBR; churn
probability is a hand-specified logistic model over the same signals with
per-driver log-odds contributions. Both are transparent by design: every
number decomposes into named drivers, and weights can be re-fit on a
customer's own renewal history without changing the interface.
"""

from __future__ import annotations

import math

from .models import Account, ChurnScore, Driver, HealthComponent, HealthScore


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return min(max(value, low), high)


def health_score(account: Account) -> HealthScore:
    usage = _clamp(62 + account.usage_trend_pct * 90)
    adoption = _clamp(100 * (0.65 * account.seat_utilisation + 0.35 * account.weekly_active_ratio))
    support = _clamp(
        100
        - min(account.support_tickets_90d, 30) * 1.6
        - account.severe_tickets_90d * 9
        - (0 if account.csat is None else max(4.2 - account.csat, 0) * 14)
    )
    billing = _clamp(100 - account.billing_delinquency_days * 2.2)
    relationship = _clamp(
        100
        - min(account.days_since_exec_contact, 270) * 0.22
        - (38 if account.sponsor_changed else 0)
    )
    integration = _clamp(100 * account.integration_health)
    components = (
        HealthComponent("usage_trend", round(usage, 2), 0.26,
                        f"usage trend {account.usage_trend_pct:+.0%} QoQ"),
        HealthComponent("adoption", round(adoption, 2), 0.22,
                        f"{account.seats_active}/{account.seats_total} seats active, "
                        f"weekly-active ratio {account.weekly_active_ratio:.2f}"),
        HealthComponent("support", round(support, 2), 0.16,
                        f"{account.support_tickets_90d} tickets/90d "
                        f"({account.severe_tickets_90d} severe), CSAT {account.csat}"),
        HealthComponent("billing", round(billing, 2), 0.12,
                        f"{account.billing_delinquency_days} days delinquent"),
        HealthComponent("relationship", round(relationship, 2), 0.12,
                        f"{account.days_since_exec_contact}d since exec contact"
                        + (", sponsor changed" if account.sponsor_changed else "")),
        HealthComponent("integration", round(integration, 2), 0.12,
                        f"integration health {account.integration_health:.2f}"),
    )
    score = sum(c.score * c.weight for c in components)
    if score >= 75:
        band = "healthy"
    elif score >= 58:
        band = "watch"
    elif score >= 40:
        band = "at_risk"
    else:
        band = "critical"
    weakest = sorted(components, key=lambda c: c.score)[:3]
    return HealthScore(
        account_id=account.account_id,
        score=round(score, 2),
        band=band,
        components=components,
        top_risk_drivers=tuple(f"{c.name}: {c.detail}" for c in weakest),
    )


_INTERCEPT = -3.80


def _features(account: Account) -> list[tuple[str, float, str]]:
    """(name, log-odds contribution, detail) — positive pushes toward churn."""
    csat_gap = 0.0 if account.csat is None else max(4.2 - account.csat, 0.0) / 3.2
    return [
        ("usage_decline", 2.1 * max(-account.usage_trend_pct, 0.0),
         f"usage trend {account.usage_trend_pct:+.0%}"),
        ("usage_growth_credit", -0.9 * max(account.usage_trend_pct, 0.0),
         "growing usage retains"),
        ("low_seat_utilisation", 1.5 * (1.0 - account.seat_utilisation),
         f"seat utilisation {account.seat_utilisation:.0%}"),
        ("low_weekly_activity", 1.1 * (1.0 - account.weekly_active_ratio),
         f"weekly-active ratio {account.weekly_active_ratio:.2f}"),
        ("support_burden", 0.9 * min(account.support_tickets_90d / 25.0, 1.0)
         + 0.55 * min(account.severe_tickets_90d / 4.0, 1.0),
         f"{account.support_tickets_90d} tickets, {account.severe_tickets_90d} severe"),
        ("low_csat", 0.9 * csat_gap, f"CSAT {account.csat}"),
        ("exec_silence", 0.85 * min(account.days_since_exec_contact / 240.0, 1.0),
         f"{account.days_since_exec_contact}d since exec contact"),
        ("sponsor_change", 0.95 if account.sponsor_changed else 0.0,
         "economic sponsor changed" if account.sponsor_changed else "sponsor stable"),
        ("integration_ill_health", 1.25 * (1.0 - account.integration_health),
         f"integration health {account.integration_health:.2f}"),
        ("billing_delinquency", 1.15 * min(account.billing_delinquency_days / 60.0, 1.0),
         f"{account.billing_delinquency_days} days delinquent"),
        ("renewal_proximity", 0.55 * max(1.0 - account.contract_months_remaining / 12.0, 0.0),
         f"{account.contract_months_remaining:.1f} months to renewal"),
        ("module_breadth_credit", -0.13 * min(account.modules_used, 5),
         f"{account.modules_used} modules in use"),
    ]


def risk_band(probability: float) -> str:
    if probability >= 0.55:
        return "critical"
    if probability >= 0.35:
        return "high"
    if probability >= 0.18:
        return "elevated"
    return "low"


def churn_score(account: Account) -> ChurnScore:
    features = _features(account)
    logit = _INTERCEPT + sum(contribution for _, contribution, _ in features)
    probability = sigmoid(logit)
    drivers = tuple(
        Driver(name, round(contribution, 4), detail)
        for name, contribution, detail in sorted(
            features, key=lambda f: f[1], reverse=True
        )
    )
    return ChurnScore(
        account_id=account.account_id,
        churn_probability=round(probability, 6),
        risk_band=risk_band(probability),
        drivers=drivers,
    )


def score_accounts(accounts: list[Account]) -> list[ChurnScore]:
    """Highest churn probability first."""
    return sorted(
        (churn_score(a) for a in accounts),
        key=lambda s: s.churn_probability,
        reverse=True,
    )
