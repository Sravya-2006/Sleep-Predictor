"""
train_model.py
--------------
Generates a realistic sleep dataset and trains a Random Forest classifier.
Run this ONCE before starting the app:  python train_model.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os

np.random.seed(42)
N = 3000  # number of samples

# ── Generate synthetic but realistic data ──────────────────────────────────────
sleep_duration   = np.random.normal(7, 1.5, N).clip(3, 12)
stress_level     = np.random.randint(0, 11, N)
screen_time      = np.random.randint(0, 180, N)          # minutes before bed
exercise         = np.random.randint(0, 120, N)           # minutes per day
caffeine_map     = {0: "none", 1: "low", 2: "moderate", 3: "high"}
caffeine_raw     = np.random.choice([0, 1, 2, 3], N, p=[0.2, 0.3, 0.35, 0.15])
mood_map         = {0: "happy", 1: "neutral", 2: "sad", 3: "anxious"}
mood_raw         = np.random.choice([0, 1, 2, 3], N, p=[0.3, 0.4, 0.15, 0.15])
interruptions    = np.random.choice([0, 1], N, p=[0.6, 0.4])   # 0=No, 1=Yes
bedtime_hour     = np.random.randint(20, 26, N) % 24             # 20:00 – 01:59

# ── Compute a "sleep score" to derive ground-truth labels ──────────────────────
score = np.zeros(N)

# Duration: sweet spot 7-9 hrs
score += np.where(sleep_duration >= 7,  20, 0)
score += np.where(sleep_duration >= 7.5, 5, 0)
score -= np.where(sleep_duration < 5,   25, 0)
score -= np.where(sleep_duration > 10,  10, 0)

# Stress: lower is better
score -= stress_level * 3

# Screen time: less is better
score -= (screen_time / 180) * 15

# Exercise: more is better (up to a point)
score += np.minimum(exercise, 60) / 60 * 15

# Caffeine
score -= caffeine_raw * 5       # 0,5,10,15 penalty

# Mood
score += np.where(mood_raw == 0, 10,
         np.where(mood_raw == 1, 5,
         np.where(mood_raw == 2, -5, -10)))

# Interruptions
score -= interruptions * 12

# Bedtime: ~22-23 is ideal
score -= np.abs(bedtime_hour - 22.5) * 2

# Add small noise
score += np.random.normal(0, 4, N)

# ── Map score → quality label ──────────────────────────────────────────────────
def score_to_label(s):
    if s >= 25:  return "Good"
    if s >= 5:   return "Average"
    return "Poor"

labels = np.array([score_to_label(s) for s in score])

# ── Build DataFrame ────────────────────────────────────────────────────────────
df = pd.DataFrame({
    "sleep_duration":   sleep_duration,
    "stress_level":     stress_level,
    "screen_time":      screen_time,
    "exercise":         exercise,
    "caffeine":         caffeine_raw,       # encoded int
    "mood":             mood_raw,           # encoded int
    "interruptions":    interruptions,
    "bedtime_hour":     bedtime_hour,
    "quality":          labels
})

print("Label distribution:")
print(df["quality"].value_counts())
print(f"\nTotal samples: {len(df)}\n")

# ── Train / test split ─────────────────────────────────────────────────────────
X = df.drop("quality", axis=1)
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train Random Forest ────────────────────────────────────────────────────────
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
clf.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.2%}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# ── Feature importances ────────────────────────────────────────────────────────
feat_imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Feature Importances:")
print(feat_imp.to_string())

# ── Save model ────────────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(clf, "model/sleep_model.pkl")
print("\n✅  Model saved to model/sleep_model.pkl")
