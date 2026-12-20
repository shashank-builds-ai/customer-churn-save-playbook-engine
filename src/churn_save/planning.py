"""Capacity- and budget-constrained save-plan selection.

For each at-risk account every eligible play is priced:
``expected retained ARR = churn_probability x play_efficacy x ARR`` and
``net value = retained - discount cost - CSM hours x loaded hourly cost``.
Selection is a greedy knapsack over (account, play) options — at most one
play per account — ranked by net value per unit of scarce resource
(CSM capacity share + discount budget share), so a plan never exceeds
either constraint and never picks a negative-value play.
"""

from __future__ import annotations

from .models import Account, PlayAssignment, SavePlan, SavePlay
from .playbook import CSM_HOURLY_COST_USD, eligible_plays
from .scoring import churn_score, health_score

MIN_CHURN_PROBABILITY = 0.08


def price_play(account: Account, play: SavePlay) -> PlayAssignment:
    """Expected-value pricing of one play on one account."""
    score = churn_score(account)
    health = health_score(account)
    retained = score.churn_probability * play.efficacy * account.arr_usd
    discount = play.discount_cost_usd(account)
    net = retained - discount - play.csm_hours * CSM_HOURLY_COST_USD
    top_driver = score.drivers[0].name if score.drivers else "n/a"
    return PlayAssignment(
        account_id=account.account_id,
        play_id=play.play_id,
        arr_usd=account.arr_usd,
        churn_probability=score.churn_probability,
        health_score=health.score,
        csm_hours=play.csm_hours,
        discount_cost_usd=round(discount, 2),
        expected_retained_arr_usd=round(retained, 2),
        net_expected_value_usd=round(net, 2),
        rationale=(
            f"{play.name}: churn p={score.churn_probability:.2f} (top driver "
            f"{top_driver}), health {health.score:.0f}/{health.band}; expected "
            f"retained ${retained:,.0f} vs discount ${discount:,.0f} + "
            f"{play.csm_hours:.0f} CSM hours"
        ),
    )


def _options(accounts: list[Account]) -> tuple[list[PlayAssignment], int]:
    options: list[PlayAssignment] = []
    skipped_low_risk = 0
    for account in accounts:
        if churn_score(account).churn_probability < MIN_CHURN_PROBABILITY:
            skipped_low_risk += 1
            continue
        for play in eligible_plays(account):
            priced = price_play(account, play)
            if priced.net_expected_value_usd > 0:
                options.append(priced)
    return options, skipped_low_risk


def build_save_plan(
    accounts: list[Account],
    csm_capacity_hours: float,
    discount_budget_usd: float,
) -> SavePlan:
    if csm_capacity_hours < 0 or discount_budget_usd < 0:
        raise ValueError("capacity and budget must be >= 0")
    options, skipped = _options(accounts)

    def efficiency(option: PlayAssignment) -> float:
        resource = option.csm_hours / max(csm_capacity_hours, 1.0) + (
            option.discount_cost_usd / max(discount_budget_usd, 1.0)
            if option.discount_cost_usd > 0
            else 0.0
        )
        return option.net_expected_value_usd / max(resource, 1e-9)

    options.sort(key=efficiency, reverse=True)
    chosen: list[PlayAssignment] = []
    used_accounts: set[str] = set()
    hours_used = 0.0
    discount_used = 0.0
    for option in options:
        if option.account_id in used_accounts:
            continue
        if hours_used + option.csm_hours > csm_capacity_hours:
            continue
        if discount_used + option.discount_cost_usd > discount_budget_usd:
            continue
        chosen.append(option)
        used_accounts.add(option.account_id)
        hours_used += option.csm_hours
        discount_used += option.discount_cost_usd
    chosen.sort(key=lambda a: a.net_expected_value_usd, reverse=True)
    return SavePlan(
        assignments=tuple(chosen),
        csm_capacity_hours=csm_capacity_hours,
        discount_budget_usd=discount_budget_usd,
        total_csm_hours=round(hours_used, 2),
        total_discount_usd=round(discount_used, 2),
        expected_retained_arr_usd=round(
            sum(a.expected_retained_arr_usd for a in chosen), 2
        ),
        net_expected_value_usd=round(sum(a.net_expected_value_usd for a in chosen), 2),
        accounts_considered=len(accounts),
        accounts_skipped_low_risk=skipped,
    )
