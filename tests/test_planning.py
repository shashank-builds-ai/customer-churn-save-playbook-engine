import pytest

from churn_save import build_save_plan, generate_accounts, get_play, price_play
from churn_save.playbook import CSM_HOURLY_COST_USD

from conftest import critical_account, healthy_account, make_account


def synthetic_accounts(n=200, seed=11):
    return [c.account for c in generate_accounts(n, seed=seed)]


def test_price_play_math(account):
    play = get_play("executive_business_review")
    priced = price_play(account, play)
    assert priced.expected_retained_arr_usd == pytest.approx(
        priced.churn_probability * play.efficacy * account.arr_usd, abs=0.01
    )
    assert priced.net_expected_value_usd == pytest.approx(
        priced.expected_retained_arr_usd - play.csm_hours * CSM_HOURLY_COST_USD,
        abs=0.01,
    )
    assert account.account_id not in priced.rationale  # rationale explains, not ids
    assert "churn p=" in priced.rationale


def test_plan_respects_capacity_and_budget():
    accounts = synthetic_accounts()
    plan = build_save_plan(accounts, csm_capacity_hours=120.0, discount_budget_usd=20000.0)
    assert plan.total_csm_hours <= 120.0
    assert plan.total_discount_usd <= 20000.0
    assert plan.assignments


def test_plan_one_play_per_account():
    plan = build_save_plan(synthetic_accounts(), 500.0, 500000.0)
    ids = [a.account_id for a in plan.assignments]
    assert len(ids) == len(set(ids))


def test_plan_never_negative_value():
    plan = build_save_plan(synthetic_accounts(), 500.0, 500000.0)
    assert all(a.net_expected_value_usd > 0 for a in plan.assignments)
    assert plan.net_expected_value_usd > 0


def test_plan_discounts_only_with_value_plan():
    accounts = synthetic_accounts(300, seed=4)
    by_id = {a.account_id: a for a in accounts}
    plan = build_save_plan(accounts, 1000.0, 2_000_000.0)
    for assignment in plan.assignments:
        if assignment.discount_cost_usd > 0:
            assert by_id[assignment.account_id].has_value_plan
            assert by_id[assignment.account_id].billing_delinquency_days <= 30


def test_healthy_accounts_skipped_as_low_risk():
    plan = build_save_plan([healthy_account()], 100.0, 100000.0)
    assert plan.assignments == ()
    assert plan.accounts_skipped_low_risk == 1


def test_critical_account_gets_a_play():
    plan = build_save_plan([critical_account(arr_usd=300000.0)], 40.0, 50000.0)
    assert len(plan.assignments) == 1
    assert plan.expected_retained_arr_usd > 0


def test_zero_capacity_and_budget_select_nothing():
    plan = build_save_plan([critical_account()], 0.0, 0.0)
    assert plan.assignments == ()
    assert plan.total_csm_hours == 0.0


def test_negative_constraints_rejected():
    with pytest.raises(ValueError):
        build_save_plan([make_account()], -1.0, 0.0)
    with pytest.raises(ValueError):
        build_save_plan([make_account()], 0.0, -1.0)


def test_more_capacity_never_hurts_expected_value():
    accounts = synthetic_accounts()
    small = build_save_plan(accounts, 60.0, 30000.0)
    large = build_save_plan(accounts, 600.0, 300000.0)
    assert large.expected_retained_arr_usd >= small.expected_retained_arr_usd


def test_plan_totals_consistent():
    plan = build_save_plan(synthetic_accounts(), 300.0, 100000.0)
    assert plan.total_csm_hours == pytest.approx(
        sum(a.csm_hours for a in plan.assignments), abs=0.01
    )
    assert plan.expected_retained_arr_usd == pytest.approx(
        sum(a.expected_retained_arr_usd for a in plan.assignments), abs=0.05
    )
