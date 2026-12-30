import sqlite3
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score, roc_curve, f1_score
)
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Keep resolved 36-month loans and use charge-off as the positive class
df = pd.read_csv(Path(__file__).parent / "LC_Loan_sample_2014.csv")
condition = df["loan_status"].isin(["Fully Paid", "Charged Off"])
df = df[condition].copy()
df = df[df["term"].str.strip() == "36 months"].copy()
df["default"] = df["loan_status"].map({
    "Fully Paid": 0,
    "Charged Off": 1
})
# Select relevant variables
columns = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "fico_range_high",
    "revol_util",
    "delinq_2yrs",
    "open_acc",
    "inq_last_6mths",
    "default"
]

# Check column availability
df = df[columns].copy()

if df.isna().any().any():
    raise ValueError("Review missing values before fitting the models.")
print("Eligible loans", len(df), "Charge-offs", df["default"].sum())

# Estimate origination FICO from the reported range
df["fico_score"] = (
    df["fico_range_low"] + df["fico_range_high"]
) / 2
df = df.drop(columns=["fico_range_low", "fico_range_high"])
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["default"]
)

print(train_df.shape)
print(test_df.shape)
print(train_df["default"].mean())
print(test_df["default"].mean())

# Explore charge-off rates using only the training sample
bins = [650, 670, 680, 690, 700, 720, 750, 851]

train_df["fico_group"] = pd.cut(
    train_df["fico_score"],
    bins=bins,
    right=False
)

print(train_df["fico_group"].value_counts().sort_index())

fico_summary = train_df.groupby("fico_group", observed=True)["default"].agg(
    ["count", "sum", "mean"]
)

fico_summary.columns = ["borrowers", "defaults", "default_rate"]

print(fico_summary)
ax = fico_summary["default_rate"].plot(
    kind="bar", label="Group rate",
    color="steelblue",
    edgecolor="black"
)

plt.axhline(
    train_df["default"].mean(),
    color="red",
    linestyle="--",
    label="Training average"
)

ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.bar_label(ax.containers[0], fmt=lambda x: f"{x:.1%}", padding=3)

plt.ylim(0, 0.25)
plt.xlabel("FICO Score Group")
plt.ylabel("Charge-off Rate")
plt.title("Charge-off Rate by FICO Score")
plt.xticks(rotation=45)
plt.legend(loc="upper center", ncol=2, fontsize=8)
plt.tight_layout()

plt.savefig(Path(__file__).parent / "fico_default_rate.png", dpi=300)

plt.close()

# Compare rates across debt-to-income bands
dti_bins = [0, 10, 20, 30, 40]

dti_groups = pd.cut(
    train_df["dti"],
    bins=dti_bins,
    right=False
)
dti_summary = train_df.groupby(dti_groups, observed=True)["default"].agg(
    ["count", "sum", "mean"]
)

dti_summary.columns = ["borrowers", "defaults", "default_rate"]

print(dti_summary)

plt.figure()

ax = dti_summary["default_rate"].plot(
    kind="bar", label="Group rate",
    color="steelblue",
    edgecolor="black"
)

plt.axhline(
    train_df["default"].mean(),
    color="red",
    linestyle="--",
    label="Training average"
)

ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.bar_label(ax.containers[0], fmt=lambda x: f"{x:.1%}", padding=3)

plt.ylim(0, 0.27)
plt.xlabel("Debt-to-Income Ratio (%)")
plt.ylabel("Charge-off Rate")
plt.title("Charge-off Rate by Debt-to-Income Ratio")
plt.xticks(rotation=45)
plt.legend(loc="upper center", ncol=2, fontsize=8)
plt.tight_layout()

plt.savefig(Path(__file__).parent / "dti_default_rate.png", dpi=300)

plt.close()

# Reproduce the DTI summary in SQLite
conn = sqlite3.connect(":memory:")

sql_df = train_df[["fico_score", "dti", "default"]].copy()

sql_df = sql_df.rename(columns={"default": "charge_off"})

sql_df.to_sql("loans", conn, index=False, if_exists="replace")
query = """
SELECT
    COUNT(*) AS total_loans,
    SUM(charge_off) AS total_defaults,
    AVG(charge_off) AS default_rate
FROM loans
"""

print(pd.read_sql_query(query, conn))
query = """
SELECT
    COUNT(*) AS total_loans,
    SUM(charge_off) AS total_defaults,
    AVG(charge_off) AS default_rate
FROM loans
WHERE dti >= 20
"""

print(pd.read_sql_query(query, conn))

query = """
SELECT
    CASE
        WHEN dti < 10 THEN '0-10'
        WHEN dti < 20 THEN '10-20'
        WHEN dti < 30 THEN '20-30'
        WHEN dti < 40 THEN '30-40'
        ELSE '40+'
    END AS dti_group,

    COUNT(*) AS borrowers,
    SUM(charge_off) AS defaults,
    AVG(charge_off) AS default_rate

FROM loans
GROUP BY dti_group
ORDER BY MIN(dti)
"""

print(pd.read_sql_query(query, conn))
conn.close()

# Select the eight predictors available at origination
features = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "revol_util",
    "delinq_2yrs",
    "open_acc",
    "inq_last_6mths",
    "fico_score"
]

X_train = train_df[features]
y_train = train_df["default"]

X_test = test_df[features]
y_test = test_df["default"]

# Standardize with training statistics and fit logistic regression
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train_scaled, y_train)
print(log_model.intercept_)

coefficients = pd.Series(
    log_model.coef_[0],
    index=features
)

print(coefficients)

y_prob = log_model.predict_proba(X_test_scaled)[:, 1]
y_pred = log_model.predict(X_test_scaled)
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Baseline Accuracy:", (y_test == 0).mean())

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(
    y_test, y_pred, zero_division=0
))

print("Recall:", recall_score(
    y_test, y_pred, zero_division=0
))

print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Compare a random forest on the same split
# Create and train the model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    min_samples_leaf=10,
    random_state=42
)

rf_model.fit(X_train, y_train)

# Generate predictions
rf_prob = rf_model.predict_proba(X_test)[:, 1]
rf_pred = rf_model.predict(X_test)

# Evaluate model performance
print("\nRandom Forest Results")

print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred, zero_division=0))
print("Recall:", recall_score(y_test, rf_pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, rf_prob))

# Examine feature importance
rf_importance = pd.Series(
    rf_model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\nRandom Forest Feature Importance:")
print(rf_importance)

# Choose among six cutoffs by pooled out-of-fold F1 on training data
# Generate validation probabilities using training data only
pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

validation_prob = cross_val_predict(
    pipeline,
    X_train,
    y_train,
    cv=5,
    method="predict_proba"
)[:, 1]

# Compare classification thresholds
thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.50]

results = []

for threshold in thresholds:
    predictions = (validation_prob >= threshold).astype(int)

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_train, predictions),
        "precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_train, predictions, zero_division=0
        )
    })

threshold_results = pd.DataFrame(results)

print("\nThreshold Analysis:")
print(threshold_results)

# Select the threshold using training validation results
best_threshold = threshold_results.loc[
    threshold_results["f1"].idxmax(), "threshold"
]

# Apply selected threshold to test probabilities
adjusted_pred = (y_prob >= best_threshold).astype(int)

print("\nSelected Threshold:", best_threshold)
print("Adjusted Confusion Matrix:")
print(confusion_matrix(y_test, adjusted_pred))

print("Adjusted Accuracy:", accuracy_score(y_test, adjusted_pred))
print("Adjusted Precision:", precision_score(
    y_test, adjusted_pred, zero_division=0
))
print("Adjusted Recall:", recall_score(
    y_test, adjusted_pred, zero_division=0
))
print("Adjusted F1:", f1_score(
    y_test, adjusted_pred, zero_division=0
))

# Compare test rankings across classification thresholds
# Calculate ROC curves
log_fpr, log_tpr, log_thresholds = roc_curve(y_test, y_prob)

rf_fpr, rf_tpr, rf_thresholds = roc_curve(y_test, rf_prob)

# Calculate AUC scores
log_auc = roc_auc_score(y_test, y_prob)
rf_auc = roc_auc_score(y_test, rf_prob)

# Plot ROC curves
plt.figure(figsize=(8, 6))

plt.plot(
    log_fpr,
    log_tpr,
    label=f"Logistic Regression (AUC = {log_auc:.3f})"
)

plt.plot(
    rf_fpr,
    rf_tpr,
    label=f"Random Forest (AUC = {rf_auc:.3f})"
)

# Random classifier baseline
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()

plt.savefig(Path(__file__).parent / "roc_comparison.png", dpi=300)

plt.close()
