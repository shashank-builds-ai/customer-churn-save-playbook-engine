"""Evaluation on labelled synthetic accounts.

Ranking quality (AUC, precision@k), calibration buckets, and the economic
test: expected + simulated-realised retained ARR of the optimised save
plan versus random-order and highest-ARR-first baselines under identical
CSM-capacity and discount-budget constraints.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .models import Account, PlayAssignment
from .planning import MIN_CHURN_PROBABILITY, build_save_plan, price_play
from .playbook import CSM_HOURLY_COST_USD, eligible_plays, get_play
from .scoring import churn_score
from .synthetic import LabelledAccount, generate_accounts


def auc(scores: list[float], labels: list[bool]) -> float:
    if len(scores) != len(labels) or not scores:
        raise ValueError("scores and labels must be non-empty and equal length")
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUC needs both classes present")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    rank_sum_pos = sum(r for r, label in zip(ranks, labels) if label)
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def precision_at_k(scores: list[float], labels: list[bool], k: int) -> float:
    if k <= 0 or k > len(scores):
        raise ValueError("k must be in [1, len(scores)]")
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return sum(1 for i in top if labels[i]) / k


def calibration_buckets(
    scores: list[float], labels: list[bool], buckets: int = 5
) -> list[dict]:
    """Quantile buckets: mean predicted vs observed churn rate."""
    if buckets <= 0 or len(scores) < buckets:
        raise ValueError("need at least as many scores as buckets")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    result = []
    for b in range(buckets):
        chunk = order[b * len(order) // buckets:(b + 1) * len(order) // buckets]
        result.append(
            {
                "bucket": b + 1,
                "accounts": len(chunk),
                "mean_predicted": round(sum(scores[i] for i in chunk) / len(chunk), 6),
                "observed_churn_rate": round(
                    sum(1 for i in chunk if labels[i]) / len(chunk), 6
                ),
            }
        )
    return result


def _baseline_assignments(
    accounts: list[Account],
    ordered_ids: list[str],
    capacity_hours: float,
    discount_budget: float,
) -> list[PlayAssignment]:
    """Walk accounts in the given order; give each its best-net eligible play."""
    by_id = {a.account_id: a for a in accounts}
    chosen: list[PlayAssignment] = []
    hours = discount = 0.0
    for account_id in ordered_ids:
        account = by_id[account_id]
        if churn_score(account).churn_probability < MIN_CHURN_PROBABILITY:
            continue
        options = [
            price_play(account, play)
            for play in eligible_plays(account)
            if hours + play.csm_hours <= capacity_hours
            and discount + play.discount_cost_usd(account) <= discount_budget
        ]
        options = [o for o in options if o.net_expected_value_usd > 0]
        if not options:
            continue
        best = max(options, key=lambda o: o.net_expected_value_usd)
        chosen.append(best)
        hours += best.csm_hours
        discount += best.discount_cost_usd
    return chosen


def _realised_net(
    assignments: list[PlayAssignment], cases_by_id: dict[str, LabelledAccount]
) -> float:
    total = 0.0
    for assignment in assignments:
        case = cases_by_id[assignment.account_id]
        saved = case.churned and case.save_roll < get_play(assignment.play_id).efficacy
        retained = assignment.arr_usd if saved else 0.0
        total += (
            retained
            - assignment.discount_cost_usd
            - assignment.csm_hours * CSM_HOURLY_COST_USD
        )
    return round(total, 2)


@dataclass(frozen=True)
class EvaluationReport:
    n: int
    seed: int
    churn_rate: float
    churn_auc: float
    precision_at_top_decile: float
    brier: float
    calibration: tuple[dict, ...]
    csm_capacity_hours: float
    discount_budget_usd: float
    plan_assignments: int
    plan_expected_retained_arr_usd: float
    plan_realised_net_usd: float
    random_expected_retained_arr_usd: float
    random_realised_net_usd: float
    highest_arr_expected_retained_arr_usd: float
    highest_arr_realised_net_usd: float

    def to_dict(self) -> dict:
        data = asdict(self)
        data["calibration"] = list(self.calibration)
        return data


def evaluate_cases(
    cases: list[LabelledAccount],
    seed: int = 42,
    capacity_hours_per_account: float = 1.2,
    discount_budget_fraction_of_arr: float = 0.012,
) -> EvaluationReport:
    if not cases:
        raise ValueError("cases must be non-empty")
    accounts = [c.account for c in cases]
    scores = [churn_score(a).churn_probability for a in accounts]
    labels = [c.churned for c in cases]
    k = max(1, round(0.10 * len(cases)))
    capacity = capacity_hours_per_account * len(cases)
    discount_budget = discount_budget_fraction_of_arr * sum(a.arr_usd for a in accounts)
    plan = build_save_plan(accounts, capacity, discount_budget)

    rng = random.Random(seed + 999)
    random_ids = [a.account_id for a in accounts]
    rng.shuffle(random_ids)
    random_assignments = _baseline_assignments(accounts, random_ids, capacity, discount_budget)
    highest_ids = [
        a.account_id for a in sorted(accounts, key=lambda a: a.arr_usd, reverse=True)
    ]
    highest_assignments = _baseline_assignments(accounts, highest_ids, capacity, discount_budget)
    cases_by_id = {c.account.account_id: c for c in cases}

    def expected(assignments: list[PlayAssignment]) -> float:
        return round(sum(a.expected_retained_arr_usd for a in assignments), 2)

    return EvaluationReport(
        n=len(cases),
        seed=seed,
        churn_rate=round(sum(labels) / len(cases), 6),
        churn_auc=round(auc(scores, labels), 6),
        precision_at_top_decile=round(precision_at_k(scores, labels, k), 6),
        brier=round(sum((s - float(y)) ** 2 for s, y in zip(scores, labels)) / len(cases), 6),
        calibration=tuple(calibration_buckets(scores, labels)),
        csm_capacity_hours=round(capacity, 2),
        discount_budget_usd=round(discount_budget, 2),
        plan_assignments=len(plan.assignments),
        plan_expected_retained_arr_usd=plan.expected_retained_arr_usd,
        plan_realised_net_usd=_realised_net(list(plan.assignments), cases_by_id),
        random_expected_retained_arr_usd=expected(random_assignments),
        random_realised_net_usd=_realised_net(random_assignments, cases_by_id),
        highest_arr_expected_retained_arr_usd=expected(highest_assignments),
        highest_arr_realised_net_usd=_realised_net(highest_assignments, cases_by_id),
    )


def run_evaluation(n: int = 1000, seed: int = 42) -> EvaluationReport:
    return evaluate_cases(generate_accounts(n=n, seed=seed), seed=seed)
