"""Generate a reproducible synthetic customer fraud dataset for the assignment.

This is NOT a real bank/customer dataset. It is created only for educational practice.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N = 15000
AS_OF_DATE = pd.Timestamp("2026-12-23")
rng = np.random.default_rng(SEED)

age = np.clip(rng.normal(39, 13, N), 18, 85).round().astype(int)
annual_income = np.clip(rng.lognormal(np.log(58000), 0.62, N), 12000, 350000)
account_balance = np.clip(rng.lognormal(np.log(8200), 1.0, N), 0, 180000)
avg_transaction_amount = np.clip(rng.lognormal(np.log(145), 0.85, N), 2, 5000)
transactions_30d = np.clip(rng.poisson(13, N), 0, 120)
failed_login_attempts = np.clip(rng.poisson(0.55, N), 0, 12)
chargeback_count = np.clip(rng.poisson(0.08, N), 0, 5)
device_risk_score = np.clip(rng.beta(2.0, 5.0, N) * 100, 0, 100)
location_mismatch = rng.binomial(1, 0.075, N)
email_verified = rng.binomial(1, 0.88, N)
phone_verified = rng.binomial(1, 0.84, N)
account_type = rng.choice(["basic", "premium", "business"], N, p=[0.66, 0.25, 0.09])
payment_method = rng.choice(["card", "bank_transfer", "wallet", "crypto"], N, p=[0.53, 0.25, 0.18, 0.04])
country_risk = rng.choice(["low", "medium", "high"], N, p=[0.76, 0.19, 0.05])
device_type = rng.choice(["mobile", "desktop", "tablet"], N, p=[0.68, 0.27, 0.05])

# Customer tenure: older accounts are generally less risky, but fraud is still possible.
days_ago = rng.integers(5, 3650, N)
customer_since = (AS_OF_DATE - pd.to_timedelta(days_ago, unit="D")).strftime("%Y-%m-%d")

# Latent fraud risk with overlapping distributions, interactions, and imperfect labels.
# Signals are intentionally learnable for an educational classification exercise.
tenure_days_for_risk = days_ago
risk_score = (
    2.4 * (device_risk_score >= 72)
    + 2.0 * location_mismatch
    + 2.1 * (country_risk == "high")
    + 1.1 * (country_risk == "medium")
    + 1.8 * (payment_method == "crypto")
    + 0.8 * (payment_method == "wallet")
    + 0.65 * np.minimum(failed_login_attempts, 5)
    + 1.8 * np.minimum(chargeback_count, 2)
    + 1.1 * (email_verified == 0)
    + 0.9 * (phone_verified == 0)
    + 1.1 * (tenure_days_for_risk < 120)
    + 0.8 * (transactions_30d > 40)
    + 0.8 * (avg_transaction_amount > 650)
    + 0.35 * ((device_risk_score - 40) / 15)
    + 0.45 * ((location_mismatch == 1) & (device_risk_score > 65))
    + rng.normal(0, 0.85, N)
)

def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))

# Calibrate the intercept to keep fraud prevalence close to 5.5% while retaining
# a genuine stochastic/noisy classification problem.
lo, hi = -15.0, 0.0
for _ in range(70):
    mid = (lo + hi) / 2
    if sigmoid(risk_score + mid).mean() > 0.055:
        hi = mid
    else:
        lo = mid
probabilities = sigmoid(risk_score + (lo + hi) / 2)
is_fraudulent = rng.binomial(1, probabilities, N)

# Add a few extreme numeric observations to make outlier detection meaningful.
outlier_idx = rng.choice(N, size=75, replace=False)
annual_income[outlier_idx[:25]] *= rng.uniform(4, 7, 25)
avg_transaction_amount[outlier_idx[25:50]] *= rng.uniform(5, 10, 25)
account_balance[outlier_idx[50:]] *= rng.uniform(5, 9, 25)

frame = pd.DataFrame({
    "customer_id": [f"CUST-{i:06d}" for i in range(1, N + 1)],
    "age": age,
    "annual_income": annual_income.round(2),
    "account_balance": account_balance.round(2),
    "avg_transaction_amount": avg_transaction_amount.round(2),
    "transactions_30d": transactions_30d,
    "failed_login_attempts": failed_login_attempts,
    "chargeback_count": chargeback_count,
    "device_risk_score": device_risk_score.round(2),
    "location_mismatch": location_mismatch,
    "email_verified": email_verified,
    "phone_verified": phone_verified,
    "account_type": account_type,
    "payment_method": payment_method,
    "country_risk": country_risk,
    "device_type": device_type,
    "customer_since": customer_since,
    "is_fraudulent": is_fraudulent,
})

# Inject small amounts of missing data, including a few unparseable dates.
for col, rate in {
    "annual_income": 0.012,
    "account_balance": 0.010,
    "avg_transaction_amount": 0.008,
    "device_risk_score": 0.006,
    "account_type": 0.008,
    "payment_method": 0.006,
    "country_risk": 0.005,
    "customer_since": 0.010,
}.items():
    mask = rng.random(N) < rate
    frame.loc[mask, col] = np.nan

# Add 12 exact duplicate rows to demonstrate duplicate detection/removal.
frame = pd.concat([frame, frame.sample(12, random_state=SEED)], ignore_index=True)

out = Path(__file__).resolve().parent / "data" / "customer_fraud_synthetic.csv"
out.parent.mkdir(parents=True, exist_ok=True)
frame.to_csv(out, index=False)
print(f"Saved {out} | rows={len(frame):,} | fraud rate={frame['is_fraudulent'].mean():.3%}")
