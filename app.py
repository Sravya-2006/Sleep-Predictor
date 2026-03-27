from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "sleep_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "❌  Model not found! Run  python train_model.py  first."
    )

clf = joblib.load(MODEL_PATH)
print("✅  Model loaded successfully.")

CAFFEINE_MAP  = {"none": 0, "low": 1, "moderate": 2, "high": 3}
MOOD_MAP      = {"happy": 0, "neutral": 1, "sad": 2, "anxious": 3}

def generate_tips(data: dict, quality: str, proba: dict) -> list:
    tips = []

    if data["sleep_duration"] < 6:
        tips.append({"icon": "🛏️", "text": f"You only slept {data['sleep_duration']:.1f} hrs. Aim for 7–9 hours — this is the single biggest lever for sleep quality."})
    elif data["sleep_duration"] > 10:
        tips.append({"icon": "⏰", "text": "Sleeping over 10 hours can actually leave you groggy. Try setting a consistent wake-up alarm."})

    if data["stress_level"] >= 7:
        tips.append({"icon": "🧘", "text": f"Your stress level is {data['stress_level']}/10. Try 5 minutes of box breathing (4-4-4-4) before bed to calm your nervous system."})
    elif data["stress_level"] >= 4:
        tips.append({"icon": "📓", "text": "Moderate stress detected. Writing down 3 things you're grateful for before bed can ease mental chatter."})

    if data["screen_time"] > 60:
        tips.append({"icon": "📵", "text": f"You had {data['screen_time']} min of screen time before bed. Blue light suppresses melatonin — try cutting off devices 45 min before sleep."})
    elif data["screen_time"] > 30:
        tips.append({"icon": "🌙", "text": "Try switching your phone to Night Mode after 9 PM to reduce blue light exposure."})

    if data["caffeine"] >= 2:
        caffeine_label = ["none","low","moderate","high"][data["caffeine"]]
        tips.append({"icon": "☕", "text": f"Your caffeine intake was {caffeine_label}. Caffeine has a 5-6 hour half-life — avoid it after 2 PM for better sleep."})

    if data["exercise"] < 20:
        tips.append({"icon": "🏃", "text": "You exercised less than 20 minutes today. Even a 20-minute walk improves sleep quality significantly."})

    if data["interruptions"] == 1:
        tips.append({"icon": "🔇", "text": "You had sleep interruptions. Try white noise, blackout curtains, or earplugs to reduce nighttime wake-ups."})

    if data["mood"] in [2, 3]:  
        mood_label = ["happy","neutral","sad","anxious"][data["mood"]]
        tips.append({"icon": "💙", "text": f"You felt {mood_label} before sleep. A short body-scan meditation or progressive muscle relaxation can help transition to rest."})

    bedtime = data["bedtime_hour"]
    if bedtime >= 0 and bedtime <= 3:
        tips.append({"icon": "🕐", "text": f"You went to bed at {bedtime}:00 AM. Sleeping before midnight aligns better with your circadian rhythm."})

    if quality == "Good":
        tips.insert(0, {"icon": "✨", "text": "Great sleep habits! Keep your consistent schedule — regularity is the most important sleep factor."})

    # Cap at 4 tips
    return tips[:4] if tips else [
        {"icon": "💡", "text": "Maintain a consistent sleep schedule — same bedtime and wake time every day, including weekends."},
        {"icon": "🌡️", "text": "Keep your bedroom cool (around 18–20°C / 65–68°F) for optimal sleep temperature."},
    ]

def quality_to_score(quality: str, proba: dict) -> int:
    """Convert predicted class + probabilities into a 0-100 score."""
    base = {"Good": 75, "Average": 50, "Poor": 20}[quality]
    confidence = proba[quality]
    if quality == "Good":
        return int(base + confidence * 25)      
    elif quality == "Average":
        return int(40 + confidence * 25)        
    else:
        return int(max(5, 35 - confidence * 30)) 

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        body = request.get_json(force=True)

        # Parse & validate inputs
        sleep_duration = float(body.get("sleep_duration", 7))
        stress_level   = int(body.get("stress_level", 5))
        screen_time    = int(body.get("screen_time", 30))
        exercise       = int(body.get("exercise", 30))
        caffeine       = CAFFEINE_MAP.get(body.get("caffeine", "low"), 1)
        mood           = MOOD_MAP.get(body.get("mood", "neutral"), 1)
        interruptions  = 1 if body.get("interruptions", "no") == "yes" else 0

        # Bedtime → hour integer  ("23:30" → 23)
        bedtime_str = body.get("bedtime", "23:00")
        bedtime_hour = int(bedtime_str.split(":")[0]) if bedtime_str else 23

        # Feature vector (same order as training)
        features = np.array([[
            sleep_duration,
            stress_level,
            screen_time,
            exercise,
            caffeine,
            mood,
            interruptions,
            bedtime_hour
        ]])

        feature_names = [
            "sleep_duration", "stress_level", "screen_time",
            "exercise", "caffeine", "mood", "interruptions", "bedtime_hour"
        ]

        import pandas as pd
        features_df = pd.DataFrame(features, columns=feature_names)

        quality    = clf.predict(features_df)[0]
        raw_proba  = clf.predict_proba(features_df)[0]
        proba_dict = dict(zip(clf.classes_, raw_proba.tolist()))

        score = quality_to_score(quality, proba_dict)

        # Rebuild dict for tip generation
        input_data = {
            "sleep_duration": sleep_duration,
            "stress_level":   stress_level,
            "screen_time":    screen_time,
            "exercise":       exercise,
            "caffeine":       caffeine,
            "mood":           mood,
            "interruptions":  interruptions,
            "bedtime_hour":   bedtime_hour,
        }
        tips = generate_tips(input_data, quality, proba_dict)

        return jsonify({
            "quality":      quality,
            "score":        score,
            "probabilities": {k: round(v * 100, 1) for k, v in proba_dict.items()},
            "tips":         tips
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    print("\n🌙  SleepSense is running at  http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
