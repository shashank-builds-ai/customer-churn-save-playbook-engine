"""Quickstart: health + churn scoring and a guardrailed save plan.

Run from the repo root:  PYTHONPATH=src python3 examples/quickstart.py
"""

from churn_save import Account, build_save_plan, churn_score, health_score

accounts = [
    Account(
        account_id="ACC-1", arr_usd=185000, seats_total=420, seats_active=151,
        usage_trend_pct=-0.38, weekly_active_ratio=0.34, support_tickets_90d=19,
        severe_tickets_90d=3, csat=3.1, days_since_exec_contact=168,
        sponsor_changed=True, integration_health=0.42, billing_delinquency_days=0,
        contract_months_remaining=3.5, modules_used=2, has_value_plan=True,
    ),
    Account(
        account_id="ACC-2", arr_usd=92000, seats_total=180, seats_active=163,
        usage_trend_pct=0.14, weekly_active_ratio=0.81, support_tickets_90d=3,
        severe_tickets_90d=0, csat=4.7, days_since_exec_contact=24,
        sponsor_changed=False, integration_health=0.94, billing_delinquency_days=0,
        contract_months_remaining=11, modules_used=5, has_value_plan=True,
    ),
]

for account in accounts:
    health = health_score(account)
    churn = churn_score(account)
    print(account.account_id, f"health {health.score:.0f} ({health.band})",
          f"churn p={churn.churn_probability:.2f} ({churn.risk_band})")
    print("  top risk drivers:", list(health.top_risk_drivers))

plan = build_save_plan(accounts, csm_capacity_hours=40, discount_budget_usd=30000)
for assignment in plan.assignments:
    print(assignment.account_id, "->", assignment.play_id, assignment.rationale)
print(f"expected retained ARR ${plan.expected_retained_arr_usd:,.0f}, "
      f"CSM hours {plan.total_csm_hours:.0f}/{plan.csm_capacity_hours:.0f}, "
      f"discounts ${plan.total_discount_usd:,.0f}")
