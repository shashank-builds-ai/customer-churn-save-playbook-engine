"""Capacity / discount-budget sensitivity analysis for save plans.

A single save plan answers "what do we do with the hours and discount
budget we have?".  Leadership usually asks the follow-up: "what would
ten more CSM hours -- or a bigger discount pool -- actually buy, and
where do the returns flatten?"  This module re-runs the constrained
planner over a grid of capacity/budget multipliers and reports, per
scenario, the plan value plus the *marginal* net value of each extra
CSM hour and discount dollar versus the base scenario, which
constraint is binding, and the knee point where extra capacity stops
paying for itself at a stated threshold.

Everything is deterministic and offline: the same planner, the same
accounts, only the two constraints move.  Synthetic/demo accounts stay
synthetic -- a sweep over them measures the planner, not a real book.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

from .models import Account
from .planning import build_save_plan

DEFAULT_MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


@dataclass(frozen=True)
class SensitivityPoint:
    """One (capacity, budget) scenario and its marginal economics."""

    capacity_multiplier: float
    budget_multiplier: float
    csm_capacity_hours: float
    discount_budget_usd: float
    assignments: int
    total_csm_hours: float
    total_discount_usd: float
    expected_retained_arr_usd: float
    net_expected_value_usd: float
    capacity_utilisation: float  # hours used / capacity (0 when capacity 0)
    budget_utilisation: float
    binding_constraint: str  # "capacity" | "budget" | "both" | "neither"
    marginal_net_per_extra_hour: float | None  # vs base; None at/below base
    marginal_net_per_extra_discount_dollar: float | None

    def to_dict(self) -> dict:
        return {
            "capacity_multiplier": self.capacity_multiplier,
            "budget_multiplier": self.budget_multiplier,
            "csm_capacity_hours": round(self.csm_capacity_hours, 2),
            "discount_budget_usd": round(self.discount_budget_usd, 2),
            "assignments": self.assignments,
            "total_csm_hours": self.total_csm_hours,
            "total_discount_usd": self.total_discount_usd,
            "expected_retained_arr_usd": self.expected_retained_arr_usd,
            "net_expected_value_usd": self.net_expected_value_usd,
            "capacity_utilisation": round(self.capacity_utilisation, 4),
            "budget_utilisation": round(self.budget_utilisation, 4),
            "binding_constraint": self.binding_constraint,
            "marginal_net_per_extra_hour": (
                None if self.marginal_net_per_extra_hour is None
                else round(self.marginal_net_per_extra_hour, 2)),
            "marginal_net_per_extra_discount_dollar": (
                None if self.marginal_net_per_extra_discount_dollar is None
                else round(self.marginal_net_per_extra_discount_dollar, 4)),
        }


@dataclass(frozen=True)
class SensitivityReport:
    base_capacity_hours: float
    base_discount_budget_usd: float
    points: tuple[SensitivityPoint, ...]
    knee_capacity_multiplier: float | None
    marginal_threshold_usd_per_hour: float

    @property
    def base_point(self) -> SensitivityPoint:
        for point in self.points:
            if point.capacity_multiplier == 1.0 and point.budget_multiplier == 1.0:
                return point
        raise ValueError("report has no base (1.0x, 1.0x) point")

    def to_dict(self) -> dict:
        return {
            "base_capacity_hours": self.base_capacity_hours,
            "base_discount_budget_usd": self.base_discount_budget_usd,
            "marginal_threshold_usd_per_hour": self.marginal_threshold_usd_per_hour,
            "knee_capacity_multiplier": self.knee_capacity_multiplier,
            "points": [p.to_dict() for p in self.points],
        }

    def to_csv(self) -> str:
        """Flat CSV of the sweep, ready for a spreadsheet / BI import."""
        buffer = io.StringIO()
        rows = [p.to_dict() for p in self.points]
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]) if rows else
                                list(SensitivityPoint.to_dict(
                                    _empty_point())))
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue()


def _empty_point() -> SensitivityPoint:
    return SensitivityPoint(1.0, 1.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, "neither", None, None)


def _binding(capacity_util: float, budget_util: float) -> str:
    cap = capacity_util >= 0.98
    bud = budget_util >= 0.98
    if cap and bud:
        return "both"
    if cap:
        return "capacity"
    if bud:
        return "budget"
    return "neither"


def sensitivity_sweep(
    accounts: list[Account],
    base_capacity_hours: float,
    base_discount_budget_usd: float,
    capacity_multipliers: tuple[float, ...] = DEFAULT_MULTIPLIERS,
    budget_multipliers: tuple[float, ...] = (1.0,),
    marginal_threshold_usd_per_hour: float = 500.0,
) -> SensitivityReport:
    """Re-plan over a capacity x budget multiplier grid.

    The (1.0, 1.0) base scenario is always included (added if the caller
    omitted it) because every marginal figure is measured against it.
    ``knee_capacity_multiplier`` is the smallest capacity multiplier
    above base (at base budget) whose marginal net value per extra CSM
    hour falls below ``marginal_threshold_usd_per_hour`` -- the point
    where buying more hours stops clearing the bar.  ``None`` when the
    sweep never flattens that far (or has no above-base capacity point).
    """
    if base_capacity_hours < 0 or base_discount_budget_usd < 0:
        raise ValueError("base capacity and budget must be >= 0")
    if marginal_threshold_usd_per_hour < 0:
        raise ValueError("marginal threshold must be >= 0")
    for name, mults in (("capacity", capacity_multipliers),
                        ("budget", budget_multipliers)):
        if not mults:
            raise ValueError(f"{name}_multipliers must be non-empty")
        if any(m < 0 for m in mults):
            raise ValueError(f"{name} multipliers must be >= 0")
    cap_mults = tuple(sorted({*capacity_multipliers, 1.0}))
    bud_mults = tuple(sorted({*budget_multipliers, 1.0}))

    raw: dict[tuple[float, float], SensitivityPoint] = {}
    for cap_mult in cap_mults:
        for bud_mult in bud_mults:
            capacity = base_capacity_hours * cap_mult
            budget = base_discount_budget_usd * bud_mult
            plan = build_save_plan(accounts, capacity, budget)
            cap_util = plan.total_csm_hours / capacity if capacity else 0.0
            bud_util = plan.total_discount_usd / budget if budget else 0.0
            raw[(cap_mult, bud_mult)] = SensitivityPoint(
                capacity_multiplier=cap_mult,
                budget_multiplier=bud_mult,
                csm_capacity_hours=capacity,
                discount_budget_usd=budget,
                assignments=len(plan.assignments),
                total_csm_hours=plan.total_csm_hours,
                total_discount_usd=plan.total_discount_usd,
                expected_retained_arr_usd=plan.expected_retained_arr_usd,
                net_expected_value_usd=plan.net_expected_value_usd,
                capacity_utilisation=cap_util,
                budget_utilisation=bud_util,
                binding_constraint=_binding(cap_util, bud_util),
                marginal_net_per_extra_hour=None,
                marginal_net_per_extra_discount_dollar=None,
            )

    base = raw[(1.0, 1.0)]
    points: list[SensitivityPoint] = []
    for point in raw.values():
        extra_hours = point.csm_capacity_hours - base.csm_capacity_hours
        extra_budget = point.discount_budget_usd - base.discount_budget_usd
        delta_net = point.net_expected_value_usd - base.net_expected_value_usd
        points.append(SensitivityPoint(
            **{**point.__dict__,
               "marginal_net_per_extra_hour": (
                   delta_net / extra_hours if extra_hours > 0 else None),
               "marginal_net_per_extra_discount_dollar": (
                   delta_net / extra_budget if extra_budget > 0 else None)}))
    points.sort(key=lambda p: (p.capacity_multiplier, p.budget_multiplier))

    knee: float | None = None
    for point in points:
        if (point.budget_multiplier == 1.0
                and point.capacity_multiplier > 1.0
                and point.marginal_net_per_extra_hour is not None
                and point.marginal_net_per_extra_hour
                < marginal_threshold_usd_per_hour):
            knee = point.capacity_multiplier
            break
    return SensitivityReport(
        base_capacity_hours=base_capacity_hours,
        base_discount_budget_usd=base_discount_budget_usd,
        points=tuple(points),
        knee_capacity_multiplier=knee,
        marginal_threshold_usd_per_hour=marginal_threshold_usd_per_hour,
    )
