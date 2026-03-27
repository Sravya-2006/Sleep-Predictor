# 🌙 SleepSense — Sleep Quality Predictor

A full Python ML web app that predicts sleep quality (Good / Average / Poor)
using a **Random Forest classifier** trained on lifestyle & health data.

---

## 📁 Project Structure

```
sleep_predictor/
│
├── app.py               ← Flask web server (run this to start the app)
├── train_model.py       ← Train & save the ML model (run this ONCE first)
├── requirements.txt     ← Python dependencies
│
├── model/
│   └── sleep_model.pkl  ← Saved trained model (created after training)
│
└── templates/
    └── index.html       ← Frontend UI (served by Flask automatically)
```

---

## 🚀 Setup & Run (Windows — VS Code Terminal)

### Step 1 — Open the project folder in VS Code
```
File → Open Folder → select the sleep_predictor folder
```

### Step 2 — Open terminal in VS Code
```
Terminal → New Terminal   (or press Ctrl + ` )
```

### Step 3 — Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```
You should see `(venv)` appear in your terminal prompt.

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Train the ML model (run ONCE)
```bash
python train_model.py
```
This generates `model/sleep_model.pkl`. You'll see accuracy results printed.

### Step 6 — Start the app
```bash
python app.py
```

### Step 7 — Open in browser
```
http://127.0.0.1:5000
```

---

## ⚡ Why is it fast now?

- The old HTML version used the **Claude AI API** (external internet call = slow)
- This version runs a **local Random Forest model** — prediction happens in milliseconds on your machine, no internet needed

---

## 🧠 How the ML model works

| Feature            | Type        | Impact         |
|--------------------|-------------|----------------|
| Sleep Duration     | Number (hrs)| Highest        |
| Stress Level       | 0–10 slider | High           |
| Bedtime Hour       | Time        | High           |
| Screen Time        | Minutes     | Medium         |
| Caffeine Intake    | Category    | Medium         |
| Exercise Duration  | Minutes     | Medium         |
| Mood Before Sleep  | Category    | Medium-Low     |
| Sleep Interruptions| Yes/No      | Low            |

**Algorithm:** Random Forest (200 trees, balanced class weights)  
**Test Accuracy:** ~93%

---

## 🔄 Re-train the model

To retrain on new data, just run:
```bash
python train_model.py
```

---

## 🛑 Common Issues

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `Model not found` error | Run `python train_model.py` first |
| Port 5000 already in use | Change `port=5000` to `port=5001` in `app.py` |
| `venv\Scripts\activate` not recognized | Use PowerShell, not CMD |
