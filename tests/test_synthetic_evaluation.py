import pytest

from churn_save import (
    auc,
    calibration_buckets,
    evaluate_cases,
    generate_accounts,
    precision_at_k,
    run_evaluation,
)


def test_synthetic_deterministic():
    first = generate_accounts(60, seed=9)
    second = generate_accounts(60, seed=9)
    assert [c.churned for c in first] == [c.churned for c in second]
    assert first[0].account == second[0].account


def test_synthetic_different_seed_differs():
    a = generate_accounts(60, seed=9)
    b = generate_accounts(60, seed=10)
    assert [c.churned for c in a] != [c.churned for c in b]


def test_synthetic_churn_rate_plausible():
    cases = generate_accounts(2000, seed=42)
    rate = sum(c.churned for c in cases) / len(cases)
    assert 0.12 < rate < 0.40


def test_synthetic_save_rolls_in_unit_interval():
    assert all(0.0 <= c.save_roll < 1.0 for c in generate_accounts(200, seed=2))


def test_synthetic_rejects_non_positive_n():
    with pytest.raises(ValueError):
        generate_accounts(0)


def test_auc_perfect_and_reversed():
    assert auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == pytest.approx(1.0)
    assert auc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == pytest.approx(0.0)
    assert auc([0.5, 0.5], [True, False]) == pytest.approx(0.5)


def test_auc_requires_both_classes():
    with pytest.raises(ValueError):
        auc([0.5, 0.6], [False, False])


def test_precision_at_k():
    assert precision_at_k([0.9, 0.8, 0.1], [True, False, True], 2) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        precision_at_k([0.9], [True], 0)


def test_calibration_buckets_shape_and_order():
    cases = generate_accounts(1000, seed=42)
    from churn_save import churn_score

    scores = [churn_score(c.account).churn_probability for c in cases]
    buckets = calibration_buckets(scores, [c.churned for c in cases])
    assert len(buckets) == 5
    assert sum(b["accounts"] for b in buckets) == 1000
    predicted = [b["mean_predicted"] for b in buckets]
    assert predicted == sorted(predicted)
    assert buckets[-1]["observed_churn_rate"] > buckets[0]["observed_churn_rate"]


def test_calibration_rejects_too_few_scores():
    with pytest.raises(ValueError):
        calibration_buckets([0.1, 0.2], [True, False], buckets=5)


def test_evaluation_plan_beats_baselines():
    report = run_evaluation(n=1500, seed=42)
    assert report.churn_auc > 0.75
    assert report.precision_at_top_decile > report.churn_rate * 2
    assert report.plan_expected_retained_arr_usd > \
        report.random_expected_retained_arr_usd
    assert report.plan_expected_retained_arr_usd > \
        report.highest_arr_expected_retained_arr_usd
    assert report.plan_realised_net_usd > report.random_realised_net_usd


def test_evaluation_report_dict():
    report = evaluate_cases(generate_accounts(500, seed=1), seed=1)
    data = report.to_dict()
    assert data["n"] == 500
    assert len(data["calibration"]) == 5
    assert data["plan_assignments"] > 0


def test_evaluation_rejects_empty():
    with pytest.raises(ValueError):
        evaluate_cases([])
