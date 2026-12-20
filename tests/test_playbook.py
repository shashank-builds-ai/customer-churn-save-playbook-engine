import pytest

from churn_save import CATALOG, SavePlay, eligible_plays, eligibility_reason, get_play
from churn_save.playbook import MAX_DISCOUNT_PCT

from conftest import critical_account, healthy_account, make_account


def test_catalog_has_seven_plays_with_unique_ids():
    assert len(CATALOG) == 7
    assert len({p.play_id for p in CATALOG}) == 7
    assert {p.play_id for p in CATALOG} >= {
        "training_enablement", "executive_business_review", "integration_fix",
        "commercial_discount",
    }


def test_only_discount_play_costs_discount_budget():
    for play in CATALOG:
        if play.play_id == "commercial_discount":
            assert 0 < play.discount_pct_of_arr <= MAX_DISCOUNT_PCT
            assert play.requires_value_plan
        else:
            assert play.discount_pct_of_arr == 0.0


def test_no_discount_without_value_plan():
    account = make_account(has_value_plan=False)
    reason = eligibility_reason(get_play("commercial_discount"), account)
    assert reason is not None and "value plan" in reason
    assert "commercial_discount" not in {p.play_id for p in eligible_plays(account)}


def test_discount_allowed_with_value_plan():
    account = make_account(has_value_plan=True, billing_delinquency_days=0)
    assert eligibility_reason(get_play("commercial_discount"), account) is None


def test_no_discount_while_seriously_delinquent():
    account = make_account(has_value_plan=True, billing_delinquency_days=45)
    reason = eligibility_reason(get_play("commercial_discount"), account)
    assert reason is not None and "delinquent" in reason


def test_discount_cap_enforced_for_custom_play():
    greedy = SavePlay(
        play_id="mega_discount", name="Mega", csm_hours=2.0,
        discount_pct_of_arr=0.40, efficacy=0.5, requires_value_plan=False,
        description="over the cap",
    )
    reason = eligibility_reason(greedy, make_account(has_value_plan=True))
    assert reason is not None and "cap" in reason


def test_integration_fix_only_when_unhealthy():
    assert eligibility_reason(get_play("integration_fix"), healthy_account()) is not None
    assert eligibility_reason(get_play("integration_fix"), critical_account()) is None


def test_support_escalation_only_with_burden():
    assert eligibility_reason(get_play("support_escalation"), healthy_account()) is not None
    assert eligibility_reason(get_play("support_escalation"), critical_account()) is None


def test_sponsor_reengagement_only_after_change_or_silence():
    assert eligibility_reason(get_play("sponsor_reengagement"), healthy_account()) is not None
    assert eligibility_reason(get_play("sponsor_reengagement"), critical_account()) is None


def test_training_skipped_when_adoption_strong():
    assert eligibility_reason(get_play("training_enablement"), healthy_account()) is not None


def test_unknown_play_rejected():
    with pytest.raises(ValueError):
        get_play("free_stuff")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"play_id": "", "name": "x", "csm_hours": 1, "discount_pct_of_arr": 0,
         "efficacy": 0.2, "requires_value_plan": False, "description": ""},
        {"play_id": "x", "name": "x", "csm_hours": 0, "discount_pct_of_arr": 0,
         "efficacy": 0.2, "requires_value_plan": False, "description": ""},
        {"play_id": "x", "name": "x", "csm_hours": 1, "discount_pct_of_arr": 1.5,
         "efficacy": 0.2, "requires_value_plan": False, "description": ""},
        {"play_id": "x", "name": "x", "csm_hours": 1, "discount_pct_of_arr": 0,
         "efficacy": 1.0, "requires_value_plan": False, "description": ""},
    ],
)
def test_play_validation(kwargs):
    with pytest.raises(ValueError):
        SavePlay(**kwargs)


def test_discount_cost_scales_with_arr(account):
    play = get_play("commercial_discount")
    assert play.discount_cost_usd(account) == pytest.approx(0.12 * account.arr_usd)
