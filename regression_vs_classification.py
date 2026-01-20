import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# ------------------------------------
# STEP 1: Load REAL dataset
# ------------------------------------
data = fetch_california_housing()

X = data.data              # Features
y = data.target            # House price (in $100,000s)

# ------------------------------------
# STEP 2: REGRESSION (Predict Price)
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

y_pred_reg = reg_model.predict(X_test)

print("REGRESSION RESULTS")
print("Actual prices (first 5):", y_test[:5])
print("Predicted prices (first 5):", y_pred_reg[:5])
print("Mean Squared Error:", mean_squared_error(y_test, y_pred_reg))

# ------------------------------------
# STEP 3: Convert SAME target to CLASSIFICATION
# ------------------------------------
# Binary classification: Expensive vs Not Expensive
median_price = np.median(y)
y_class = np.where(y >= median_price, 1, 0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

# Feature Scaling (IMPORTANT)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

clf_model = LogisticRegression(max_iter=2000)
clf_model.fit(X_train, y_train)

y_pred_clf = clf_model.predict(X_test)

print("\nCLASSIFICATION RESULTS")
print("Actual labels (first 5):", y_test[:5])
print("Predicted labels (first 5):", y_pred_clf[:5])
print("Accuracy:", accuracy_score(y_test, y_pred_clf))

# Correct target names (2 classes only)
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_clf,
    target_names=["Not Expensive", "Expensive"]
))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_clf)
print("Confusion Matrix:\n", cm)

# ------------------------------------
# STEP 4: Visualization (Using one feature)
# ------------------------------------
feature_index = 0  # Median Income

plt.figure()
plt.scatter(X[:, feature_index], y)
plt.xlabel("Median Income")
plt.ylabel("House Price")
plt.title("Regression on Real Dataset")
plt.show()

plt.figure()
plt.scatter(X[:, feature_index], y_class)
plt.xlabel("Median Income")
plt.ylabel("Expensive (1) / Not Expensive (0)")
plt.title("Classification on Same Dataset")
plt.show()
