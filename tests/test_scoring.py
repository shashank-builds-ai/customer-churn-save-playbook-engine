import pytest

from churn_save import churn_score, health_score, risk_band, score_accounts, sigmoid

from conftest import critical_account, healthy_account, make_account


def test_health_score_range_and_bands():
    assert health_score(healthy_account()).band == "healthy"
    assert health_score(healthy_account()).score >= 75
    assert health_score(critical_account()).band == "critical"
    assert health_score(critical_account()).score < 40
    assert 0 <= health_score(make_account()).score <= 100


def test_health_components_weighted_sum(account):
    health = health_score(account)
    assert sum(c.weight for c in health.components) == pytest.approx(1.0)
    assert health.score == pytest.approx(
        sum(c.score * c.weight for c in health.components), abs=0.05
    )
    assert len(health.components) == 6
    assert len(health.top_risk_drivers) == 3


def test_health_top_drivers_are_weakest_components():
    health = health_score(critical_account())
    weakest = min(health.components, key=lambda c: c.score)
    assert health.top_risk_drivers[0].startswith(weakest.name)


@pytest.mark.parametrize(
    "overrides",
    [
        {"usage_trend_pct": -0.6},
        {"seats_active": 30},
        {"weekly_active_ratio": 0.1},
        {"support_tickets_90d": 28, "severe_tickets_90d": 5},
        {"csat": 2.0},
        {"days_since_exec_contact": 260},
        {"sponsor_changed": True},
        {"integration_health": 0.15},
        {"billing_delinquency_days": 45},
    ],
)
def test_worse_signal_lowers_health_and_raises_churn(account, overrides):
    worse = make_account(**overrides)
    assert health_score(worse).score < health_score(account).score
    assert churn_score(worse).churn_probability > churn_score(account).churn_probability


def test_churn_probability_ordering():
    assert churn_score(critical_account()).churn_probability > 0.7
    assert churn_score(healthy_account()).churn_probability < 0.08
    assert churn_score(critical_account()).risk_band == "critical"
    assert churn_score(healthy_account()).risk_band == "low"


def test_churn_drivers_sorted_and_explainable():
    score = churn_score(critical_account())
    contributions = [d.contribution for d in score.drivers]
    assert contributions == sorted(contributions, reverse=True)
    names = {d.name for d in score.drivers}
    assert {"usage_decline", "sponsor_change", "integration_ill_health"} <= names
    assert all(d.detail for d in score.drivers)


def test_missing_csat_is_neutral_not_punished(account):
    no_survey = make_account(csat=None)
    good_survey = make_account(csat=4.9)
    assert churn_score(no_survey).churn_probability == pytest.approx(
        churn_score(good_survey).churn_probability
    )


def test_module_breadth_retains(account):
    narrow = make_account(modules_used=0)
    broad = make_account(modules_used=6)
    assert churn_score(broad).churn_probability < churn_score(narrow).churn_probability


@pytest.mark.parametrize(
    "probability,band",
    [(0.8, "critical"), (0.55, "critical"), (0.4, "high"), (0.35, "high"),
     (0.2, "elevated"), (0.18, "elevated"), (0.05, "low")],
)
def test_risk_bands(probability, band):
    assert risk_band(probability) == band


def test_sigmoid_properties():
    assert sigmoid(0) == pytest.approx(0.5)
    assert sigmoid(20) > 0.999999
    assert sigmoid(-20) < 0.000001


def test_batch_scoring_sorted():
    accounts = [healthy_account(), critical_account(), make_account()]
    scores = score_accounts(accounts)
    assert scores[0].account_id == "ACC-BAD"
    probs = [s.churn_probability for s in scores]
    assert probs == sorted(probs, reverse=True)


@pytest.mark.parametrize(
    "overrides",
    [
        {"arr_usd": 0},
        {"seats_total": 0},
        {"seats_active": 201},
        {"usage_trend_pct": -1.5},
        {"weekly_active_ratio": 1.4},
        {"severe_tickets_90d": 99},
        {"csat": 6.0},
        {"integration_health": -0.2},
        {"account_id": ""},
    ],
)
def test_account_validation(overrides):
    with pytest.raises(ValueError):
        make_account(**overrides)


def test_seat_utilisation(account):
    assert account.seat_utilisation == pytest.approx(0.6)
