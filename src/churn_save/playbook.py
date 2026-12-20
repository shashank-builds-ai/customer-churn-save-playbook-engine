"""Save-play catalog, eligibility, and commercial guardrails.

Guardrails are enforced in code, not in a wiki page:
- No discount play without a documented value plan on the account.
- Discounts are capped (``MAX_DISCOUNT_PCT``) and never offered to accounts
  that are seriously delinquent — fix collections first, don't reward it.
- Plays only fire when the signal they address is actually present
  (an integration fix for a healthy integration wastes CSM hours).
"""

from __future__ import annotations

from .models import Account, SavePlay

MAX_DISCOUNT_PCT = 0.15
MAX_DELINQUENCY_FOR_DISCOUNT_DAYS = 30
CSM_HOURLY_COST_USD = 95.0

CATALOG: tuple[SavePlay, ...] = (
    SavePlay(
        play_id="training_enablement",
        name="Training & enablement sprint",
        csm_hours=6.0,
        discount_pct_of_arr=0.0,
        efficacy=0.22,
        requires_value_plan=False,
        description="Role-based training + office hours to lift seat utilisation.",
    ),
    SavePlay(
        play_id="executive_business_review",
        name="Executive business review",
        csm_hours=8.0,
        discount_pct_of_arr=0.0,
        efficacy=0.26,
        requires_value_plan=False,
        description="Exec-level value review with ROI readout and joint success plan.",
    ),
    SavePlay(
        play_id="integration_fix",
        name="Integration fix engagement",
        csm_hours=14.0,
        discount_pct_of_arr=0.0,
        efficacy=0.34,
        requires_value_plan=False,
        description="Solutions-engineer time to repair broken integrations/data syncs.",
    ),
    SavePlay(
        play_id="support_escalation",
        name="Support escalation & reliability review",
        csm_hours=5.0,
        discount_pct_of_arr=0.0,
        efficacy=0.20,
        requires_value_plan=False,
        description="Named support owner, Sev review, and a reliability action plan.",
    ),
    SavePlay(
        play_id="sponsor_reengagement",
        name="Sponsor re-engagement",
        csm_hours=4.0,
        discount_pct_of_arr=0.0,
        efficacy=0.24,
        requires_value_plan=False,
        description="Map and multi-thread the new economic sponsor after a change.",
    ),
    SavePlay(
        play_id="success_plan_workshop",
        name="Success-plan workshop",
        csm_hours=7.0,
        discount_pct_of_arr=0.0,
        efficacy=0.25,
        requires_value_plan=False,
        description="Co-build a measurable value/success plan with the account team.",
    ),
    SavePlay(
        play_id="commercial_discount",
        name="Commercial discount (guardrailed)",
        csm_hours=3.0,
        discount_pct_of_arr=0.12,
        efficacy=0.30,
        requires_value_plan=True,
        description="12% renewal discount — only with a value plan, capped at 15%.",
    ),
)

_PLAYS_BY_ID = {play.play_id: play for play in CATALOG}


def get_play(play_id: str) -> SavePlay:
    try:
        return _PLAYS_BY_ID[play_id]
    except KeyError:
        raise ValueError(f"unknown play_id {play_id!r}") from None


def eligibility_reason(play: SavePlay, account: Account) -> str | None:
    """``None`` if eligible, otherwise the human-readable blocking reason."""
    if play.discount_pct_of_arr > MAX_DISCOUNT_PCT:
        return f"discount {play.discount_pct_of_arr:.0%} exceeds cap {MAX_DISCOUNT_PCT:.0%}"
    if play.requires_value_plan and not account.has_value_plan:
        return "no discount without a documented value plan"
    if (
        play.discount_pct_of_arr > 0
        and account.billing_delinquency_days > MAX_DELINQUENCY_FOR_DISCOUNT_DAYS
    ):
        return "no discount while seriously delinquent; resolve billing first"
    if play.play_id == "integration_fix" and account.integration_health >= 0.75:
        return "integration already healthy"
    if play.play_id == "support_escalation" and account.support_tickets_90d < 6 \
            and account.severe_tickets_90d == 0:
        return "support burden too low to escalate"
    if play.play_id == "sponsor_reengagement" and not account.sponsor_changed \
            and account.days_since_exec_contact < 90:
        return "sponsor stable and exec contact recent"
    if play.play_id == "training_enablement" and account.seat_utilisation >= 0.85 \
            and account.weekly_active_ratio >= 0.8:
        return "adoption already strong"
    if play.play_id == "executive_business_review" and account.days_since_exec_contact < 45 \
            and not account.sponsor_changed:
        return "exec contact already recent"
    return None


def eligible_plays(account: Account) -> list[SavePlay]:
    return [play for play in CATALOG if eligibility_reason(play, account) is None]
