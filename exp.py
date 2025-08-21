import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# ---------------------------
# 1. Load Dataset
# ---------------------------
# Assuming dataset is in CSV format (heart.csv)
# Load the dataset from the URL

df = pd.read_csv("C:\Users\chanakya\Desktop\intern\dataset.csv")

# Display first rows
print(df.head())

# ---------------------------
# 2. Data Preprocessing
# ---------------------------
print(df.info())
print(df.describe())

# Check missing values
print("Missing values:\n", df.isnull().sum())

# Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.show()

# Features and target
X = df.drop("target", axis=1)
y = df["target"]

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 3. Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ---------------------------
# 4. Model Training
# ---------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='linear', probability=True, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.2f}")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print("-"*40)

# ---------------------------
# 5. Predict for New Patient
# ---------------------------
# Example input (replace values with patient data)
sample_patient = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0]])
# order = [age, sex, chest pain type, resting bp, chol, fasting sugar,
#          resting ecg, max heart rate, exercise angina, oldpeak, ST slope]

sample_patient_scaled = scaler.transform(sample_patient)

# Predict with best model (Random Forest here)
best_model = models["Random Forest"]
prediction = best_model.predict(sample_patient_scaled)

print("Prediction (0 = No Heart Disease, 1 = Heart Disease):", prediction[0])