import pytest

from churn_save import Account


def make_account(**overrides) -> Account:
    base = dict(
        account_id="ACC-T1", arr_usd=120000.0, seats_total=200, seats_active=120,
        usage_trend_pct=-0.15, weekly_active_ratio=0.55, support_tickets_90d=9,
        severe_tickets_90d=1, csat=3.9, days_since_exec_contact=80,
        sponsor_changed=False, integration_health=0.7,
        billing_delinquency_days=0, contract_months_remaining=6.0,
        modules_used=3, has_value_plan=True,
    )
    base.update(overrides)
    return Account(**base)


def healthy_account(**overrides) -> Account:
    base = dict(
        account_id="ACC-OK", seats_active=192, usage_trend_pct=0.18,
        weekly_active_ratio=0.88, support_tickets_90d=2, severe_tickets_90d=0,
        csat=4.8, days_since_exec_contact=15, integration_health=0.96,
        contract_months_remaining=14.0, modules_used=6,
    )
    base.update(overrides)
    return make_account(**base)


def critical_account(**overrides) -> Account:
    base = dict(
        account_id="ACC-BAD", seats_active=42, usage_trend_pct=-0.55,
        weekly_active_ratio=0.18, support_tickets_90d=26, severe_tickets_90d=5,
        csat=2.4, days_since_exec_contact=230, sponsor_changed=True,
        integration_health=0.25, billing_delinquency_days=38,
        contract_months_remaining=1.5, modules_used=1, has_value_plan=False,
    )
    base.update(overrides)
    return make_account(**base)


@pytest.fixture
def account() -> Account:
    return make_account()
