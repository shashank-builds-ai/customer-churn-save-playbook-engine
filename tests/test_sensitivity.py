"""Sensitivity sweep: marginal economics of capacity / budget changes."""
import csv
import io

import pytest

from churn_save import sensitivity_sweep
from churn_save.cli import main
from conftest import critical_account, healthy_account, make_account


def book(n=12):
    return [critical_account(account_id=f"ACC-{i}", arr_usd=80_000 + i * 20_000)
            for i in range(n)] + [healthy_account()]


def test_sweep_includes_base_and_is_sorted():
    report = sensitivity_sweep(book(), 40.0, 20_000.0,
                               capacity_multipliers=(2.0, 0.5))
    mults = [p.capacity_multiplier for p in report.points]
    assert mults == [0.5, 1.0, 2.0]  # base auto-added, sorted
    assert report.base_point.csm_capacity_hours == 40.0
    assert report.base_point.marginal_net_per_extra_hour is None


def test_more_capacity_never_reduces_net_value():
    report = sensitivity_sweep(book(), 30.0, 50_000.0)
    nets = [p.net_expected_value_usd for p in report.points]
    assert nets == sorted(nets)
    assert report.points[-1].assignments >= report.points[0].assignments


def test_marginal_value_matches_delta_over_extra_hours():
    report = sensitivity_sweep(book(), 30.0, 50_000.0,
                               capacity_multipliers=(1.0, 2.0))
    base, doubled = report.points
    expected = (doubled.net_expected_value_usd
                - base.net_expected_value_usd) / 30.0
    assert doubled.marginal_net_per_extra_hour == pytest.approx(expected)
    assert doubled.marginal_net_per_extra_discount_dollar is None


def test_budget_sweep_reports_marginal_per_discount_dollar():
    accounts = [make_account(account_id=f"A{i}", has_value_plan=True,
                             billing_delinquency_days=0,
                             usage_trend_pct=-0.4, seats_active=40)
                for i in range(8)]
    report = sensitivity_sweep(accounts, 500.0, 5_000.0,
                               capacity_multipliers=(1.0,),
                               budget_multipliers=(1.0, 4.0))
    bigger = report.points[-1]
    assert bigger.budget_multiplier == 4.0
    if bigger.net_expected_value_usd != report.base_point.net_expected_value_usd:
        assert bigger.marginal_net_per_extra_discount_dollar is not None
    assert bigger.total_discount_usd <= bigger.discount_budget_usd


def test_zero_capacity_yields_empty_plan_not_crash():
    report = sensitivity_sweep(book(), 0.0, 0.0,
                               capacity_multipliers=(0.0, 1.0, 3.0))
    assert all(p.assignments == 0 for p in report.points)
    assert all(p.capacity_utilisation == 0.0 for p in report.points)
    assert report.knee_capacity_multiplier is None


def test_knee_found_when_returns_flatten():
    # Tiny book + huge base capacity: extra hours buy nothing, so the
    # first above-base point is already below any positive threshold.
    report = sensitivity_sweep(book(3), 10_000.0, 1_000_000.0,
                               capacity_multipliers=(1.0, 1.5, 2.0),
                               marginal_threshold_usd_per_hour=100.0)
    assert report.knee_capacity_multiplier == 1.5
    above = [p for p in report.points if p.capacity_multiplier > 1.0]
    assert all(p.marginal_net_per_extra_hour == 0.0 for p in above)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        sensitivity_sweep(book(), -1.0, 0.0)
    with pytest.raises(ValueError):
        sensitivity_sweep(book(), 10.0, 0.0, capacity_multipliers=())
    with pytest.raises(ValueError):
        sensitivity_sweep(book(), 10.0, 0.0, budget_multipliers=(-0.5,))
    with pytest.raises(ValueError):
        sensitivity_sweep(book(), 10.0, 0.0,
                          marginal_threshold_usd_per_hour=-1.0)


def test_csv_export_and_cli(capsys):
    report = sensitivity_sweep(book(), 40.0, 20_000.0,
                               capacity_multipliers=(1.0, 2.0))
    rows = list(csv.DictReader(io.StringIO(report.to_csv())))
    assert len(rows) == 2
    assert rows[0]["capacity_multiplier"] == "1.0"
    assert float(rows[1]["net_expected_value_usd"]) >= float(
        rows[0]["net_expected_value_usd"])
    assert main(["sensitivity", "--n", "30", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert '"knee_capacity_multiplier"' in out
    assert "synthetic" in out
