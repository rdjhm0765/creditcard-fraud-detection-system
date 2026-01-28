import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, roc_auc_score
)
from imblearn.over_sampling import SMOTE
import os
import warnings
import joblib   # 🔑 for saving/loading model

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Limit parallel jobs (avoid Loky issue on some PCs)
os.environ["LOKY_MAX_CPU_COUNT"] = "1"   

print("🚀 Starting Fraud Detection Project...")

# Load dataset
print("📂 Loading dataset...")
df = pd.read_csv("creditcard.csv")
print(f"✅ Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns")

# Fraud distribution
print("\n🔎 Class distribution:")
print(df["Class"].value_counts())

# Features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Train-test split
print("\n📊 Splitting dataset into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"✅ Train size: {X_train.shape}, Test size: {X_test.shape}")

# Handle imbalance with SMOTE
print("\n⚖️ Balancing dataset with SMOTE...")
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)

unique, counts = np.unique(y_res, return_counts=True)
print("✅ After SMOTE →")
print(dict(zip(unique, counts)))

# Train model
print("\n🤖 Training RandomForest model...")
start_time = time.time()
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_res, y_res)
print(f"✅ Model trained in {time.time() - start_time:.2f} seconds")

# Save model
joblib.dump(model, "fraud_model.pkl")
print("💾 Model saved as fraud_model.pkl")

# Predict
print("\n📈 Evaluating model...")
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # For ROC-AUC

# Show results
print("\n🟢 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

print(f"🎯 Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"🔥 ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

# Example of loading model later
print("\n📂 Loading saved model for test prediction...")
loaded_model = joblib.load("fraud_model.pkl")
test_pred = loaded_model.predict(X_test[:5])
print("✅ Sample predictions from loaded model:", test_pred)
