
import argparse
import json
import numpy as np
import pandas as pd

from pathlib import Path
from inference import FrozenNIDS

from sklearn.metrics import (
    f1_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_fscore_support
)

ATTACK_CATEGORIES = [
    "Bot",
    "Brute Force -Web",
    "Brute Force -XSS",
    "DDOS attack-HOIC",
    "DDOS attack-LOIC-UDP",
    "DDoS attacks-LOIC-HTTP",
    "DoS attacks-GoldenEye",
    "DoS attacks-Hulk",
    "DoS attacks-SlowHTTPTest",
    "DoS attacks-Slowloris",
    "FTP-BruteForce",
    "Infilteration",
    "SSH-Bruteforce"
]

ALERT_FRACTION = 0.125


def evaluate(holdout_path, output_dir):

    package_dir = Path(__file__).resolve().parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = FrozenNIDS(package_dir)

    # Load numerical input features only.
    raw = pd.read_csv(
        holdout_path,
        usecols=model.config["raw_feature_columns"]
    )

    if len(raw) != 20000:
        raise ValueError(
            "Expected the original 20,000-record holdout."
        )

    # Actual frozen model inference.
    probabilities = model.predict_proba(raw)

    predictions = model.classes_[
        probabilities.argmax(axis=1)
    ]

    benign_index = list(model.classes_).index("Benign")

    attack_scores = (
        1.0 - probabilities[:, benign_index]
    )

    # Load ground truth only after inference.
    labels = pd.read_csv(
        holdout_path,
        usecols=["Label", "Attack"]
    )

    y_binary = pd.to_numeric(
        labels["Label"], errors="raise"
    ).to_numpy(dtype=int)

    y_categories = np.where(
        y_binary == 0,
        "Benign",
        labels["Attack"]
        .fillna("Unknown_Attack")
        .astype(str)
        .str.strip()
        .to_numpy()
    )

    attack_mask = y_binary == 1

    alert_budget = int(
        np.ceil(len(raw) * ALERT_FRACTION)
    )

    ranked = np.argsort(
        -attack_scores,
        kind="stable"
    )[:alert_budget]

    attacks_found = int(y_binary[ranked].sum())

    correct_types = int(
        (
            predictions[attack_mask]
            == y_categories[attack_mask]
        ).sum()
    )

    metrics = {
        "Holdout_Records": int(len(raw)),
        "Attack_Records": int(y_binary.sum()),

        "Multiclass_Macro_F1": float(
            f1_score(
                y_categories,
                predictions,
                labels=ATTACK_CATEGORIES,
                average="macro",
                zero_division=0
            )
        ),

        "Binary_PR_AUC": float(
            average_precision_score(
                y_binary, attack_scores
            )
        ),

        "Binary_ROC_AUC": float(
            roc_auc_score(
                y_binary, attack_scores
            )
        ),

        "Exact_Attack_Type_Accuracy":
            correct_types / int(attack_mask.sum()),

        "Correct_Attack_Type_Predictions":
            correct_types,

        "Alert_Budget_Records": alert_budget,

        "Attacks_Found_At_Budget": attacks_found,

        "Precision_At_Budget":
            attacks_found / alert_budget,

        "Recall_At_Budget":
            attacks_found / int(y_binary.sum())
    }

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_categories,
            predictions,
            labels=ATTACK_CATEGORIES,
            zero_division=0
        )
    )

    category_results = pd.DataFrame({
        "Attack_Category": ATTACK_CATEGORIES,
        "Test_Records": support,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Supported_By_Frozen_Model": [
            category in model.classes_
            for category in ATTACK_CATEGORIES
        ]
    })

    prediction_results = pd.DataFrame({
        "Record_Index": np.arange(len(raw)),
        "True_Binary_Label": y_binary,
        "True_Attack_Category": y_categories,
        "Predicted_Category": predictions,
        "Attack_Score": attack_scores
    })

    category_results.to_csv(
        output_dir / "category_results.csv",
        index=False
    )

    prediction_results.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    with open(
        output_dir / "holdout_metrics.json", "w"
    ) as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))

    print("Frozen inference completed.")
    print("Model retraining: NO")
    print("Preprocessing refitting: NO")

    return metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Frozen NIDS holdout evaluation"
    )

    parser.add_argument(
        "--holdout",
        required=True,
        help="Path to original frozen CIC holdout CSV"
    )

    parser.add_argument(
        "--output",
        default="evaluation_results"
    )

    args = parser.parse_args()

    evaluate(args.holdout, args.output)
