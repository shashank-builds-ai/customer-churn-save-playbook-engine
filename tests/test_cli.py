import json
from pathlib import Path

from churn_save.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def run_cli(capsys, argv):
    assert main(argv) == 0
    return json.loads(capsys.readouterr().out)


def test_cli_demo(capsys):
    output = run_cli(capsys, ["demo", "--n", "60", "--seed", "3"])
    assert output["accounts"] == 60
    assert len(output["playbook_catalog"]) == 7
    assert len(output["riskiest_accounts"]) == 5
    assert output["plan"]["total_csm_hours"] <= output["plan"]["csm_capacity_hours"]


def test_cli_evaluate(capsys):
    output = run_cli(capsys, ["evaluate", "--n", "500", "--seed", "3"])
    assert output["n"] == 500
    assert 0.5 < output["churn_auc"] <= 1.0
    assert len(output["calibration"]) == 5
    assert "synthetic" in output["note"]


def test_cli_plan_from_sample_input(capsys):
    output = run_cli(capsys, ["plan", "--input", str(EXAMPLES / "sample_input.json")])
    assert output["accounts_considered"] == 4
    assert output["total_csm_hours"] <= output["csm_capacity_hours"]
    assert output["total_discount_usd"] <= output["discount_budget_usd"]
    scores = {s["account_id"]: s for s in output["account_scores"]}
    assert scores["ACC-DEMO-2"]["health_band"] == "healthy"
    assert scores["ACC-DEMO-4"]["churn_probability"] > scores["ACC-DEMO-2"]["churn_probability"]
    # ACC-DEMO-3 is delinquent with no value plan: never a discount.
    for assignment in output["assignments"]:
        if assignment["account_id"] in {"ACC-DEMO-3", "ACC-DEMO-4"}:
            assert assignment["discount_cost_usd"] == 0


def test_sample_input_is_valid_json():
    payload = json.loads((EXAMPLES / "sample_input.json").read_text())
    assert len(payload["accounts"]) == 4
