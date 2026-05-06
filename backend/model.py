"""
SoilSmart - Python ML Backend
Trains Random Forest on Kaggle Crop Recommendation Dataset
Run: python model.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import json

# ── LOAD DATA ──
df = pd.read_csv('Crop_recommendation.csv')  # place CSV in same folder
print(f"Dataset shape: {df.shape}")
print(f"Crops: {sorted(df['label'].unique())}")

# ── FEATURES & TARGET ──
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
X = df[FEATURES].values
y = df['label'].values

# ── ENCODE LABELS ──
le = LabelEncoder()
y_enc = le.fit_transform(y)

# ── SPLIT ──
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ── TRAIN RANDOM FOREST ──
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# ── EVALUATE ──
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── SAVE MODEL ──
joblib.dump(rf, 'crop_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
print("\n✅ Model saved: crop_model.pkl, label_encoder.pkl")

# ── EXPORT STATS FOR BROWSER ──
stats = {}
for crop in le.classes_:
    subset = df[df['label']==crop][FEATURES]
    stats[crop] = {
        'mean': subset.mean().tolist(),
        'std': subset.std().tolist(),
        'min': subset.min().tolist(),
        'max': subset.max().tolist()
    }

with open('crop_stats.json', 'w') as f:
    json.dump({'crops': le.classes_.tolist(), 'stats': stats, 'columns': FEATURES}, f)
print("✅ Stats exported: crop_stats.json")