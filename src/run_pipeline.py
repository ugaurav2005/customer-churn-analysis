"""Run the complete churn analysis end to end.

    python -m src.run_pipeline
"""
from __future__ import annotations

import json
import time

from src.business_impact import run_business_impact
from src.config import ARTIFACTS
from src.data_prep import prepare_data
from src.eda import run_eda
from src.explainability import run_explainability
from src.modeling import run_modeling
from src.segmentation import run_segmentation


def main() -> dict:
    started = time.time()
    prepared = prepare_data()
    print(f"[1/6] cleaned + split: {prepared['log']['train_rows']:,} train / {prepared['log']['test_rows']:,} test")

    eda = run_eda(prepared["clean"])
    print(f"[2/6] EDA: churn rate {eda['churn_rate']:.1%}, 12 charts")

    segmentation = run_segmentation(prepared["clean"])
    print(f"[3/6] segmentation: k={segmentation['chosen_k']}, silhouette={segmentation['silhouette_chosen']:.3f}")

    metrics = run_modeling(prepared, prepared["clean"])
    print(f"[4/6] models: best = {metrics['best_model']}, ROC-AUC = {metrics['models'][metrics['best_model']]['test_roc_auc']:.3f}")

    explainability = run_explainability(prepared, metrics)
    print(f"[5/6] explainability: {explainability['method']}, top driver = {explainability['top_global_drivers'][0]['feature']}")

    impact = run_business_impact(prepared, metrics, segmentation)
    print(
        f"[6/6] business case: net benefit Rs. {impact['full_base_planning']['net_benefit']:,.0f} "
        f"on {impact['full_base_planning']['targeted_customers']:,} targeted customers"
    )

    summary = {
        "runtime_seconds": round(time.time() - started, 1),
        "cleaning": prepared["log"],
        "eda": {"churn_rate": eda["churn_rate"], "drivers": eda["driver_lift"]},
        "segmentation": {
            "chosen_k": segmentation["chosen_k"],
            "silhouette": segmentation["silhouette_chosen"],
            "segments": segmentation["segments"],
        },
        "modelling": metrics,
        "explainability": explainability,
        "business": impact,
    }
    (ARTIFACTS / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("artifacts written to artifacts/ and reports/figures/")
    return summary


if __name__ == "__main__":
    main()
