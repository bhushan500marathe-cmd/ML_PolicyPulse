"""Score customer records with the trained insurance response model.

Example: python predict_response.py new_customers.csv --output scored_customers.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd


REQUIRED_FEATURES = {
    "Gender", "Age", "Driving_License", "Region_Code", "Previously_Insured",
    "Vehicle_Age", "Vehicle_Damage", "Annual_Premium", "Policy_Sales_Channel", "Vintage",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV of customers to score")
    parser.add_argument("--model", type=Path, default=Path("outputs/best_model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("outputs/scored_customers.csv"))
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability cutoff for predicted response (default: 0.5)")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    customers = pd.read_csv(args.input)
    missing = REQUIRED_FEATURES - set(customers.columns)
    if missing:
        parser.error(f"Input is missing required customer fields: {', '.join(sorted(missing))}")
    features = customers.drop(columns=["Response", "id"], errors="ignore").copy()
    features["Licensed_and_previously_insured"] = (
        features["Driving_License"].astype(str) + "_" + features["Previously_Insured"].astype(str)
    )

    model = joblib.load(args.model)
    probabilities = model.predict_proba(features)[:, 1]
    scored = customers.copy()
    scored["response_probability"] = probabilities
    scored["predicted_response"] = (probabilities >= args.threshold).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored):,} customers; saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
