import os
from pathlib import Path

# Limit temporary memory used by numerical libraries.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parent

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import average_precision_score
import joblib

# Load dataset
df = pd.read_csv(ROOT / "data" / "creditcard.csv", dtype={"Class": "int8"})

# Remove exact duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

print("Dataset Shape:", df.shape)

# Separate inputs and output
X = df.drop(columns="Class").astype("float32")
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
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Create machine learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000
    ))
])

# Train model
print("\nTraining Model...")
model.fit(X_train, y_train)

# Predict results
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate model
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nAverage Precision:")
print(average_precision_score(y_test, y_prob))

# Save trained model
joblib.dump(model, ROOT / "fraud_model.pkl")

print("\nModel Saved Successfully!")