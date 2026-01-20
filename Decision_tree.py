# Import required libraries
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# Step 1: Create the dataset
data = {
    "Income": [60, 75, 85.5, 52.8, 64.8, 64.8, 61.5, 43.2, 87, 84, 110.1, 49.2,
               108, 59.2, 82.8, 66, 69, 47.4, 93, 33, 51, 51, 81, 63],
    
    "LawnSize": [18.4, 19.6, 16.8, 20.8, 21.6, 17.2, 20.8, 20.4, 23.6, 17.6,
                 19.2, 17.6, 17.6, 16, 22.4, 18.4, 20, 16.4, 20.8, 18.8,
                 22, 14, 20, 14.8],
    
    "Decision": ["Owner", "Nonowner", "Owner", "Nonowner", "Owner", "Nonowner",
                 "Owner", "Nonowner", "Owner", "Nonowner", "Owner", "Nonowner",
                 "Owner", "Nonowner", "Owner", "Nonowner", "Owner", "Nonowner",
                 "Owner", "Nonowner", "Owner", "Nonowner", "Owner", "Nonowner"]
}

df = pd.DataFrame(data)

# Step 2: Encode target labels
label_encoder = LabelEncoder()
df["Decision"] = label_encoder.fit_transform(df["Decision"])
# Nonowner -> 0, Owner -> 1

# Step 3: Separate features and target
X = df[["Income", "LawnSize"]]
y = df["Decision"]

# Step 4: Train Decision Tree using GINI INDEX
model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)
model.fit(X, y)

# Step 5: Visualize the tree
plt.figure(figsize=(14, 8))
plot_tree(
    model,
    feature_names=["Income", "Lawn Size"],
    class_names=["Nonowner", "Owner"],
    filled=True
)
plt.show()

# Step 6: Sample prediction
sample = [[70, 19]]
prediction = model.predict(sample)

print("Prediction:", label_encoder.inverse_transform(prediction))
