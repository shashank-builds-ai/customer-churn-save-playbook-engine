"""Domain models for B2B SaaS churn risk and save plays."""

from __future__ import annotations

from dataclasses import dataclass, field


def _check_unit(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


def _check_non_negative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


@dataclass(frozen=True)
class Account:
    """One B2B SaaS account with the signals a CSM team actually sees."""

    account_id: str
    arr_usd: float
    seats_total: int
    seats_active: int
    usage_trend_pct: float  # e.g. -0.35 = usage down 35% quarter over quarter
    weekly_active_ratio: float
    support_tickets_90d: int
    severe_tickets_90d: int
    csat: float | None  # 1..5, None if no survey response
    days_since_exec_contact: int
    sponsor_changed: bool
    integration_health: float  # 0 broken .. 1 healthy
    billing_delinquency_days: int
    contract_months_remaining: float
    modules_used: int
    has_value_plan: bool = False

    def __post_init__(self) -> None:
        if not self.account_id:
            raise ValueError("account_id must be non-empty")
        if self.arr_usd <= 0:
            raise ValueError("arr_usd must be > 0")
        if self.seats_total <= 0:
            raise ValueError("seats_total must be > 0")
        if not 0 <= self.seats_active <= self.seats_total:
            raise ValueError("seats_active must be in [0, seats_total]")
        if not -1.0 <= self.usage_trend_pct <= 3.0:
            raise ValueError("usage_trend_pct must be in [-1, 3]")
        _check_unit("weekly_active_ratio", self.weekly_active_ratio)
        _check_non_negative("support_tickets_90d", self.support_tickets_90d)
        _check_non_negative("severe_tickets_90d", self.severe_tickets_90d)
        if self.severe_tickets_90d > self.support_tickets_90d:
            raise ValueError("severe_tickets_90d cannot exceed support_tickets_90d")
        if self.csat is not None and not 1.0 <= self.csat <= 5.0:
            raise ValueError("csat must be in [1, 5] or None")
        _check_non_negative("days_since_exec_contact", self.days_since_exec_contact)
        _check_unit("integration_health", self.integration_health)
        _check_non_negative("billing_delinquency_days", self.billing_delinquency_days)
        _check_non_negative("contract_months_remaining", self.contract_months_remaining)
        if self.modules_used < 0:
            raise ValueError("modules_used must be >= 0")

    @property
    def seat_utilisation(self) -> float:
        return self.seats_active / self.seats_total


@dataclass(frozen=True)
class HealthComponent:
    name: str
    score: float  # 0..100
    weight: float
    detail: str


@dataclass(frozen=True)
class HealthScore:
    account_id: str
    score: float  # 0..100, higher is healthier
    band: str  # healthy | watch | at_risk | critical
    components: tuple[HealthComponent, ...]
    top_risk_drivers: tuple[str, ...]


@dataclass(frozen=True)
class Driver:
    name: str
    contribution: float  # log-odds units
    detail: str


@dataclass(frozen=True)
class ChurnScore:
    account_id: str
    churn_probability: float
    risk_band: str
    drivers: tuple[Driver, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SavePlay:
    """One intervention in the save-playbook catalog."""

    play_id: str
    name: str
    csm_hours: float
    discount_pct_of_arr: float  # 0 for non-commercial plays
    efficacy: float  # relative reduction in churn probability if applied
    requires_value_plan: bool
    description: str

    def __post_init__(self) -> None:
        if not self.play_id or not self.name:
            raise ValueError("play_id and name must be non-empty")
        if self.csm_hours <= 0:
            raise ValueError("csm_hours must be > 0")
        if not 0.0 <= self.discount_pct_of_arr <= 1.0:
            raise ValueError("discount_pct_of_arr must be in [0, 1]")
        if not 0.0 < self.efficacy < 1.0:
            raise ValueError("efficacy must be in (0, 1)")

    def discount_cost_usd(self, account: Account) -> float:
        return self.discount_pct_of_arr * account.arr_usd


@dataclass(frozen=True)
class PlayAssignment:
    account_id: str
    play_id: str
    arr_usd: float
    churn_probability: float
    health_score: float
    csm_hours: float
    discount_cost_usd: float
    expected_retained_arr_usd: float
    net_expected_value_usd: float
    rationale: str


@dataclass(frozen=True)
class SavePlan:
    assignments: tuple[PlayAssignment, ...]
    csm_capacity_hours: float
    discount_budget_usd: float
    total_csm_hours: float
    total_discount_usd: float
    expected_retained_arr_usd: float
    net_expected_value_usd: float
    accounts_considered: int
    accounts_skipped_low_risk: int
