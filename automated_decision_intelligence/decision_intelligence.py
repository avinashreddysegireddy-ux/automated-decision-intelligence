"""
Automated Decision Intelligence - simple base project
-----------------------------------------------------
Pipeline:
  1. Data      -> load a CSV or generate synthetic loan data
  2. Model     -> train a classifier to predict repayment probability
  3. Rules     -> hard business rules that can override the model
  4. Decision  -> APPROVE / REVIEW / REJECT, with reasons
  5. Report    -> save decisions to a CSV

Run:
    pip install pandas numpy scikit-learn
    python decision_intelligence.py                 # uses synthetic data
    python decision_intelligence.py --csv my.csv    # uses your own data
"""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["age", "income", "credit_score", "loan_amount", "existing_debt"]
TARGET = "repaid"  # 1 = repaid, 0 = defaulted

# Thresholds (tune these to your business)
APPROVE_THRESHOLD = 0.75
REJECT_THRESHOLD = 0.40


# ---------------------------------------------------------------- 1. DATA
def generate_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 70, n),
        "income": rng.normal(55000, 20000, n).clip(8000, None).round(0),
        "credit_score": rng.normal(660, 70, n).clip(300, 850).round(0),
        "loan_amount": rng.normal(15000, 8000, n).clip(1000, None).round(0),
        "existing_debt": rng.normal(8000, 6000, n).clip(0, None).round(0),
    })
    # Hidden "true" relationship used to simulate outcomes
    score = (
        0.012 * (df.credit_score - 650)
        + 0.00003 * (df.income - 50000)
        - 0.00008 * df.loan_amount
        - 0.00006 * df.existing_debt
        + rng.normal(0, 0.6, n)
        + 0.8
    )
    df[TARGET] = (1 / (1 + np.exp(-score)) > rng.random(n)).astype(int)
    return df


def load_data(path: str | None) -> pd.DataFrame:
    if path:
        df = pd.read_csv(path)
        missing = set(FEATURES + [TARGET]) - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")
        return df.dropna(subset=FEATURES + [TARGET])
    return generate_data()


# --------------------------------------------------------------- 2. MODEL
def train_model(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    print(f"Model accuracy : {accuracy_score(y_test, proba > 0.5):.3f}")
    print(f"Model ROC-AUC  : {roc_auc_score(y_test, proba):.3f}\n")
    return model


# ---------------------------------------------------------------- 3. RULES
def apply_rules(row: pd.Series) -> list[str]:
    """Return a list of hard-rule violations (empty list = none)."""
    violations = []
    if row["age"] < 18:
        violations.append("Applicant is under 18")
    if row["credit_score"] < 400:
        violations.append("Credit score below minimum (400)")
    if row["loan_amount"] > row["income"] * 1.0:
        violations.append("Loan amount exceeds annual income")
    dti = (row["existing_debt"] + row["loan_amount"]) / max(row["income"], 1)
    if dti > 1.2:
        violations.append(f"Debt-to-income ratio too high ({dti:.2f})")
    return violations


# ------------------------------------------------------------ 4. DECISION
@dataclass
class Decision:
    outcome: str
    probability: float
    reasons: list[str]


def explain(model, row: pd.Series, background: pd.Series) -> list[str]:
    """Simple explanation: how much does swapping each feature with the
    population average change the predicted probability?"""
    base = model.predict_proba(row[FEATURES].to_frame().T)[0, 1]
    impacts = {}
    for f in FEATURES:
        altered = row[FEATURES].astype(float).copy()
        altered[f] = background[f]
        p = model.predict_proba(altered.to_frame().T)[0, 1]
        impacts[f] = base - p  # positive = this feature helps the applicant
    top = sorted(impacts.items(), key=lambda kv: abs(kv[1]), reverse=True)[:2]
    return [
        f"{f} {'raised' if d > 0 else 'lowered'} approval chance by {abs(d) * 100:.1f} pts"
        for f, d in top
    ]


def decide(model, row: pd.Series, background: pd.Series) -> Decision:
    violations = apply_rules(row)
    prob = float(model.predict_proba(row[FEATURES].to_frame().T)[0, 1])

    if violations:  # rules always win
        return Decision("REJECT", prob, violations)

    reasons = explain(model, row, background)
    if prob >= APPROVE_THRESHOLD:
        return Decision("APPROVE", prob, reasons)
    if prob < REJECT_THRESHOLD:
        return Decision("REJECT", prob, reasons)
    return Decision("REVIEW", prob, ["Borderline score - needs human review"] + reasons)


# ---------------------------------------------------------------- 5. MAIN
def main():
    parser = argparse.ArgumentParser(description="Automated Decision Intelligence")
    parser.add_argument("--csv", help="Path to training CSV", default=None)
    parser.add_argument("--out", help="Output CSV", default="decisions.csv")
    args = parser.parse_args()

    df = load_data(args.csv)
    print(f"Loaded {len(df)} records\n")

    model = train_model(df)
    background = df[FEATURES].mean()

    # New applicants to decide on
    applicants = pd.DataFrame([
        {"age": 35, "income": 90000, "credit_score": 760, "loan_amount": 20000, "existing_debt": 5000},
        {"age": 28, "income": 40000, "credit_score": 610, "loan_amount": 18000, "existing_debt": 9000},
        {"age": 45, "income": 30000, "credit_score": 520, "loan_amount": 35000, "existing_debt": 15000},
        {"age": 52, "income": 70000, "credit_score": 690, "loan_amount": 25000, "existing_debt": 12000},
    ])

    results = []
    for i, row in applicants.iterrows():
        d = decide(model, row, background)
        print(f"Applicant {i + 1}: {d.outcome} (repay probability {d.probability:.0%})")
        for r in d.reasons:
            print(f"   - {r}")
        results.append({**row.to_dict(), "outcome": d.outcome,
                        "probability": round(d.probability, 3),
                        "reasons": " | ".join(d.reasons)})

    pd.DataFrame(results).to_csv(args.out, index=False)
    print(f"\nSaved decisions to {args.out}")


if __name__ == "__main__":
    main()
