import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Given dataset (Hours vs Pass)
hours = np.array([
    0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50,
    2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75, 5.00, 5.50
]).reshape(-1, 1)

passes = np.array([
    0, 0, 0, 0, 0, 0, 1, 0, 1, 0,
    1, 0, 1, 0, 1, 1, 1, 1, 1, 1
])

# Logistic Regression model
model = LogisticRegression()
model.fit(hours, passes)

# Create smooth curve for plotting
x_range = np.linspace(0, 6, 200).reshape(-1, 1)
y_prob = model.predict_proba(x_range)[:, 1]

# Plot
plt.scatter(hours, passes)
plt.plot(x_range, y_prob)
plt.xlabel("Hours Studied")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression Curve (Hours vs Pass)")
plt.show()
