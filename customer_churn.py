import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# 1. Load Dataset
train = pd.read_csv("dataset/train.csv")
test = pd.read_csv("dataset/test.csv")

print("Train Shape:", train.shape)
print("Test Shape:", test.shape)

# 2. Drop ID column
train.drop("CustomerID", axis=1, inplace=True)
test.drop("CustomerID", axis=1, inplace=True)

# 3. Handle Missing Values (Correct way)

num_cols = train.select_dtypes(include=np.number).columns.drop("Churn")

for col in num_cols:
    mean_val = train[col].mean()
    train[col].fillna(mean_val, inplace=True)
    test[col].fillna(mean_val, inplace=True)

cat_cols = train.select_dtypes(include="object").columns

for col in cat_cols:
    mode_val = train[col].mode()[0]
    train[col].fillna(mode_val, inplace=True)
    test[col].fillna(mode_val, inplace=True)

# 4. Split features and target
X = train.drop("Churn", axis=1)
y = train["Churn"]

# 5. One Hot Encoding
combined = pd.concat([X, test], axis=0)
combined = pd.get_dummies(combined, drop_first=True)

X = combined.iloc[:len(X)]
test = combined.iloc[len(X):]

# 6. Train Test Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
test_scaled = scaler.transform(test)

# 8. Models

# Logistic Regression (balanced)
lr = LogisticRegression(max_iter=2000, class_weight='balanced')
lr.fit(X_train, y_train)

# Decision Tree
dt = DecisionTreeClassifier(
    max_depth=6,
    min_samples_split=10,
    random_state=42
)
dt.fit(X_train, y_train)

# 9. Evaluation

def evaluate(model, name):
    pred = model.predict(X_val)
    acc = accuracy_score(y_val, pred)

    print(f"\n===== {name} =====")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_val, pred))
    print("Classification Report:\n", classification_report(y_val, pred))

    return acc

lr_acc = evaluate(lr, "Logistic Regression")
dt_acc = evaluate(dt, "Decision Tree")

# 10. Best Model
if lr_acc > dt_acc:
    best_model = lr
    print("\nBest Model: Logistic Regression")
else:
    best_model = dt
    print("\nBest Model: Decision Tree")

# 11. Visualization
plt.figure(figsize=(6,4))
sns.barplot(
    x=["Logistic Regression","Decision Tree"],
    y=[lr_acc, dt_acc]
)
plt.title("Model Comparison")
plt.show()

# 12. Final Prediction
final_predictions = best_model.predict(test_scaled)

output = pd.DataFrame({
    "Churn": final_predictions
})

output.to_csv("final_predictions.csv", index=False)

print("Predictions saved")