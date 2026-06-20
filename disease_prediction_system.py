import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# --------------------------------------------------
# SAMPLE MEDICAL DATASET
# Features:
# Age, Glucose, BloodPressure, BMI, Cholesterol
# Target:
# 0 = Healthy
# 1 = Disease Risk
# --------------------------------------------------

data = {
    "Age": [25,30,45,50,35,60,55,40,28,48,
            52,33,58,47,36,62,29,44,53,39,
            41,57,31,49,65,27,46,54,38,59],

    "Glucose": [90,95,140,160,100,180,170,130,85,150,
                165,98,175,145,105,190,88,135,168,110,
                125,172,92,155,200,87,142,166,115,178],

    "BloodPressure": [70,72,85,90,75,95,92,82,68,88,
                      91,73,94,86,76,98,69,83,89,77,
                      80,93,71,87,100,67,84,90,78,96],

    "BMI": [22,24,30,33,25,35,34,29,21,32,
            34,24,36,31,26,37,22,28,35,27,
            29,36,23,32,38,21,30,34,28,35],

    "Cholesterol": [170,180,240,260,190,280,275,220,165,250,
                    265,185,285,245,195,295,168,225,270,205,
                    215,278,175,255,300,160,235,268,210,282],

    "Disease": [0,0,1,1,0,1,1,1,0,1,
                1,0,1,1,0,1,0,1,1,0,
                1,1,0,1,1,0,1,1,0,1]
}

df = pd.DataFrame(data)

# Features and Target
X = df.drop("Disease", axis=1)
y = df["Disease"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------------
# TRAIN MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(probability=True),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_accuracy = 0

print("\n========== MODEL EVALUATION ==========\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"{name}")
    print("-" * 30)
    print(f"Accuracy  : {accuracy:.2f}")
    print(f"Precision : {precision:.2f}")
    print(f"Recall    : {recall:.2f}")
    print(f"F1 Score  : {f1:.2f}")
    print(f"ROC-AUC   : {roc:.2f}")
    print()

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

print("=" * 45)
print(f"Best Model Selected (Accuracy={best_accuracy:.2f})")
print("=" * 45)

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

print("\nEnter Patient Details\n")

age = int(input("Age: "))
glucose = float(input("Glucose Level: "))
bp = float(input("Blood Pressure: "))
bmi = float(input("BMI: "))
chol = float(input("Cholesterol: "))

patient = pd.DataFrame(
    [[age, glucose, bp, bmi, chol]],
    columns=[
        "Age",
        "Glucose",
        "BloodPressure",
        "BMI",
        "Cholesterol"
    ]
)

prediction = best_model.predict(patient)[0]
probability = best_model.predict_proba(patient)[0][1]

print("\n========== RESULT ==========")

if prediction == 1:
    print("Prediction : Disease Risk Detected")
else:
    print("Prediction : Healthy")

print(f"Risk Probability : {probability*100:.2f}%")

print("\nNote:")
print("This is a machine learning academic project.")
print("It should not be used as a real medical diagnosis.")