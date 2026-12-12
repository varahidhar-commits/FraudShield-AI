from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
import json
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

# Load dataset
path = Path(__file__).resolve().parent / "data/creditcard.csv"

print("Loading dataset...")

df = pd.read_csv(path, dtype="float32")
df = df.drop_duplicates()

X = df.drop(columns="Class")
y = df["Class"].astype("int8")

del df

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

del X, y

# Create validation dataset
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Create XGBoost model
ratio = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=ratio,
    tree_method="hist",
    random_state=42,
    n_jobs=1
)

print("Training model...")

model.fit(X_train, y_train)

# Predict validation risk scores
scores = model.predict_proba(X_val)[:, 1]

review_cost = 5

# Calculate estimated financial loss
def calculate_cost(X, y, scores, threshold):

    flagged = scores >= threshold

    missed = (y == 1) & (~flagged)

    fraud_loss = X.loc[missed, "Amount"].sum()

    investigation_cost = flagged.sum() * review_cost

    return float(fraud_loss + investigation_cost)


# Compare different thresholds
results = []

for threshold in np.arange(1, 100) / 100:

    cost = calculate_cost(
        X_val, y_val, scores, threshold
    )

    results.append({
        "Threshold": threshold,
        "Estimated Loss": cost
    })

results_df = pd.DataFrame(results)

best = results_df.loc[
    results_df["Estimated Loss"].idxmin()
]

best_threshold = float(best["Threshold"])

# Evaluate on separate test data
test_scores = model.predict_proba(X_test)[:, 1]

default_loss = calculate_cost(
    X_test, y_test, test_scores, 0.50
)

optimized_loss = calculate_cost(
    X_test, y_test, test_scores, best_threshold
)

savings = default_loss - optimized_loss

print("\n===== FINANCIAL LOSS OPTIMIZATION =====")

print("Best Threshold:", best_threshold)
print("Default Loss:", round(default_loss, 2))
print("Optimized Loss:", round(optimized_loss, 2))
print("Estimated Savings:", round(savings, 2))

if default_loss > 0:
    print("Savings Percentage:",
          round(savings / default_loss * 100, 2), "%")

# Save results
folder = str(path.parent.parent) + "/"

results_df.to_csv(
    folder + "cost_analysis.csv",
    index=False
)

model.save_model(folder + "optimized_model.json")

with open(folder + "threshold.json", "w") as file:
    json.dump({"threshold": best_threshold}, file)

print("\nOptimization Completed Successfully!")
report = X_test[['Amount']].copy()
report['Class'] = y_test
report['score'] = test_scores
report.to_csv(folder+'holdout.csv',index=False)
demo = X_test.loc[report.nlargest(50,'score').index.union(report.nsmallest(20,'score').index).union(report.sample(30,random_state=42).index)]
demo.to_csv(folder+'examples.csv',index=False)
