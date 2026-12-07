# Automated Decision Intelligence

A simple base project that combines business rules and a machine learning model
to make automated APPROVE / REVIEW / REJECT decisions, with explanations.

## Setup
    pip install -r requirements.txt

## Run
    python decision_intelligence.py                 # synthetic data
    python decision_intelligence.py --csv data.csv  # your own data

Your CSV needs the columns: age, income, credit_score, loan_amount,
existing_debt, repaid (1 = repaid, 0 = defaulted).

## Output
Decisions are printed and saved to decisions.csv.

## Customise
- Thresholds: APPROVE_THRESHOLD / REJECT_THRESHOLD
- Business rules: apply_rules()
- Features and target: FEATURES / TARGET
