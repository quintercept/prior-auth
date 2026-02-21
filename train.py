import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# ---------------------------
# 1. Create Synthetic Data
# ---------------------------

np.random.seed(42)
n = 1000

data = pd.DataFrame({
    "age": np.random.randint(18, 90, n),
    "risk_score": np.random.normal(1.0, 0.3, n),
    "prior_denials": np.random.poisson(1.5, n),
    "inpatient_history": np.random.binomial(1, 0.3, n)
})

# Create outcome variable (denial probability logic)
data["denied"] = (
    0.02 * data["age"] +
    0.8 * data["risk_score"] +
    0.5 * data["prior_denials"] +
    1.5 * data["inpatient_history"] +
    np.random.normal(0, 1, n)
) > 4

data["denied"] = data["denied"].astype(int)

# ---------------------------
# 2. Train Model
# ---------------------------

X = data.drop("denied", axis=1)
y = data["denied"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------
# 3. Evaluate Model
# ---------------------------

preds = model.predict(X_test)
print(classification_report(y_test, preds))

# ---------------------------
# 4. Save Model
# ---------------------------

joblib.dump(model, "model.pkl")
print("Model saved as model.pkl")

print("Model coefficients:")
for feature, coef in zip(X.columns, model.coef_[0]):
    print(f"{feature}: {coef:.3f}")