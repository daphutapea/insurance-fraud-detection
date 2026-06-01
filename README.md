---
title: Insurance Fraud Detection
emoji: 🚗
colorFrom: blue
colorTo: red
sdk: streamlit
sdk_version: 1.51.0
app_file: app.py
pinned: false
---

# Insurance Fraud Detection — Streamlit App

A machine-learning **screening tool** that estimates the probability an auto-insurance
claim is fraudulent, to help a claims team prioritize investigations.

Built for Hacktiv8 Data Science Fulltime — Phase 1 Milestone 2.

## Pages
- **Home** — overview of the app and model.
- **EDA** — dataset exploration and the key fraud-driving patterns.
- **Prediction** — enter a claim's details to get a fraud probability + investigation priority.

## Model
- **Algorithm:** tuned XGBoost (chosen over Decision Tree, Random Forest, KNN, SVM via 5-fold CV F1).
- **Pipeline:** preprocessing (imputation + scaling + encoding) → SMOTE → classifier, bundled into one
  `imblearn.Pipeline`, so the app sends **raw inputs** straight to `model.predict`.
- **Operating threshold:** 0.26 (recall-leaning) — for a screening tool, a missed fraud costs more than
  a false alarm; the human investigator is the precision backstop.

## Files
```
app.py                   # main entry — sidebar radio navigation
eda.py                   # EDA page (def app())
prediction.py            # Prediction page (def app())
best_model.joblib        # fitted pipeline
expected_columns.joblib  # column schema the pipeline expects
Insurance.csv            # dataset (EDA + dropdown options)
requirements.txt
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Hugging Face Spaces
1. Create a new Space (SDK: **Streamlit**).
2. Push these files to the Space repo root:
   ```bash
   git clone https://huggingface.co/spaces/<username>/<space-name>
   cd <space-name>
   cp -r /path/to/deployment/* .
   git add .
   git commit -m "Add insurance fraud detection app"
   git push
   ```
3. The Space builds from `requirements.txt` and runs `app.py` automatically.
