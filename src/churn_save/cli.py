"""CLI: ``churn-save demo|evaluate|plan|sensitivity`` — JSON on stdout."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .evaluation import run_evaluation
from .models import Account
from .planning import build_save_plan
from .playbook import CATALOG
from .scoring import churn_score, health_score
from .sensitivity import sensitivity_sweep
from .synthetic import generate_accounts


def _demo(n: int, seed: int) -> dict:
    accounts = [c.account for c in generate_accounts(n=n, seed=seed)]
    capacity = 1.2 * n
    discount_budget = 0.012 * sum(a.arr_usd for a in accounts)
    plan = build_save_plan(accounts, capacity, discount_budget)
    riskiest = sorted(accounts, key=lambda a: churn_score(a).churn_probability, reverse=True)[:5]
    return {
        "note": "synthetic demo data (seeded generator), not real accounts",
        "accounts": n,
        "seed": seed,
        "playbook_catalog": [asdict(play) for play in CATALOG],
        "riskiest_accounts": [
            {
                "account_id": a.account_id,
                "arr_usd": a.arr_usd,
                "health": asdict(health_score(a)),
                "churn": asdict(churn_score(a)),
            }
            for a in riskiest
        ],
        "plan": {
            "csm_capacity_hours": round(capacity, 2),
            "discount_budget_usd": round(discount_budget, 2),
            "assignments": len(plan.assignments),
            "total_csm_hours": plan.total_csm_hours,
            "total_discount_usd": plan.total_discount_usd,
            "expected_retained_arr_usd": plan.expected_retained_arr_usd,
            "net_expected_value_usd": plan.net_expected_value_usd,
            "top_assignments": [asdict(a) for a in plan.assignments[:8]],
        },
    }


def _plan_from_file(path: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    accounts = [Account(**row) for row in payload["accounts"]]
    plan = build_save_plan(
        accounts,
        float(payload.get("csm_capacity_hours", 0.0)),
        float(payload.get("discount_budget_usd", 0.0)),
    )
    return {
        "accounts_considered": plan.accounts_considered,
        "accounts_skipped_low_risk": plan.accounts_skipped_low_risk,
        "assignments": [asdict(a) for a in plan.assignments],
        "total_csm_hours": plan.total_csm_hours,
        "csm_capacity_hours": plan.csm_capacity_hours,
        "total_discount_usd": plan.total_discount_usd,
        "discount_budget_usd": plan.discount_budget_usd,
        "expected_retained_arr_usd": plan.expected_retained_arr_usd,
        "net_expected_value_usd": plan.net_expected_value_usd,
        "account_scores": [
            {
                "account_id": a.account_id,
                "health_score": health_score(a).score,
                "health_band": health_score(a).band,
                "churn_probability": churn_score(a).churn_probability,
                "top_risk_drivers": list(health_score(a).top_risk_drivers),
            }
            for a in accounts
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churn-save")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="synthetic demo: riskiest accounts + save plan")
    demo.add_argument("--n", type=int, default=120)
    demo.add_argument("--seed", type=int, default=42)
    evaluate = sub.add_parser("evaluate", help="labelled synthetic evaluation vs baselines")
    evaluate.add_argument("--n", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=42)
    plan = sub.add_parser("plan", help="save plan from a JSON input file")
    plan.add_argument("--input", required=True)
    sens = sub.add_parser(
        "sensitivity",
        help="capacity/budget sensitivity sweep over synthetic accounts")
    sens.add_argument("--n", type=int, default=300)
    sens.add_argument("--seed", type=int, default=42)
    sens.add_argument("--capacity-hours", type=float, default=None,
                      help="base CSM hours (default: 1.2 per account)")
    sens.add_argument("--discount-budget", type=float, default=None,
                      help="base discount budget USD (default: 1.2%% of ARR)")
    sens.add_argument("--format", choices=("json", "csv"), default="json")
    args = parser.parse_args(argv)

    if args.command == "demo":
        output = _demo(args.n, args.seed)
    elif args.command == "evaluate":
        output = run_evaluation(args.n, args.seed).to_dict()
        output["note"] = "synthetic labelled data; not real-world performance"
    elif args.command == "sensitivity":
        accounts = [c.account for c in generate_accounts(n=args.n, seed=args.seed)]
        capacity = args.capacity_hours if args.capacity_hours is not None else 1.2 * args.n
        budget = (args.discount_budget if args.discount_budget is not None
                  else 0.012 * sum(a.arr_usd for a in accounts))
        report = sensitivity_sweep(
            accounts, capacity, budget,
            budget_multipliers=(0.5, 1.0, 2.0))
        if args.format == "csv":
            sys.stdout.write(report.to_csv())
            return 0
        output = {"note": "synthetic accounts (seeded generator); marginal "
                          "values measure the planner, not a real book",
                  "accounts": args.n, "seed": args.seed,
                  "sensitivity": report.to_dict()}
    else:
        output = _plan_from_file(args.input)
    try:
        json.dump(output, sys.stdout, indent=2)
        sys.stdout.write("\n")
    except BrokenPipeError:  # e.g. piped into `head`
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
