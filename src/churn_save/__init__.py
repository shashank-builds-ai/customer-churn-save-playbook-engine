"""B2B SaaS churn-risk and save-playbook engine (stdlib only)."""

from .evaluation import (
    EvaluationReport,
    auc,
    calibration_buckets,
    evaluate_cases,
    precision_at_k,
    run_evaluation,
)
from .models import (
    Account,
    ChurnScore,
    HealthScore,
    PlayAssignment,
    SavePlan,
    SavePlay,
)
from .planning import build_save_plan, price_play
from .playbook import CATALOG, eligible_plays, eligibility_reason, get_play
from .scoring import churn_score, health_score, risk_band, score_accounts, sigmoid
from .sensitivity import SensitivityPoint, SensitivityReport, sensitivity_sweep
from .synthetic import LabelledAccount, generate_accounts

__version__ = "0.1.0"

__all__ = [
    "CATALOG",
    "Account",
    "ChurnScore",
    "EvaluationReport",
    "HealthScore",
    "LabelledAccount",
    "PlayAssignment",
    "SavePlan",
    "SavePlay",
    "SensitivityPoint",
    "SensitivityReport",
    "__version__",
    "auc",
    "build_save_plan",
    "calibration_buckets",
    "churn_score",
    "eligible_plays",
    "eligibility_reason",
    "evaluate_cases",
    "generate_accounts",
    "get_play",
    "health_score",
    "precision_at_k",
    "price_play",
    "risk_band",
    "run_evaluation",
    "score_accounts",
    "sensitivity_sweep",
    "sigmoid",
]
