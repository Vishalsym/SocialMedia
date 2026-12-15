# 📱 Student Social Media Addiction Dashboard

A colorful, interactive Streamlit dashboard analyzing patterns of social media
addiction among students — with data visualization, filtering, risk analysis,
and machine learning prediction.

## 🎨 Features

1. **🏠 Home Dashboard** – Key metrics at a glance (students, screen time, addiction score, high-addiction %)
2. **📊 Data Visualization** – Histograms, box plots, scatter plots, correlation heatmap
3. **🔍 Interactive Filters** – Sidebar filters for gender, age, academic level, platform
4. **🧠 Addiction Risk Analyzer** – Heuristic risk calculator with gauge visualization
5. **🤖 ML Prediction** – Logistic Regression model with confusion matrix & feature importance
6. **💡 Key Insights** – Dynamic findings and recommendations
7. **🧪 Model Lab (ANN)** – PyTorch ANN vs Logistic Regression vs Random Forest: leaderboard (accuracy, precision, recall, F1, ROC-AUC, PR-AUC), ROC/PR curves, neuron-count study, and a live "design your own network" trainer
8. **🛡️ Regularization Lab** – over-sized network trained 5 ways (Baseline, Dropout, Early Stopping, L2, combined) with train-vs-validation curves and generalization-gap table
9. **🔎 Explainability (SHAP/LIME)** – global SHAP importance + beeswarm, per-student SHAP vs LIME, what-if sliders, and a deletion-test faithfulness comparison
10. **📄 Download Report** – Export filtered data (CSV/Excel) and analysis summary

## 🚀 Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Ensure the dataset is in the project folder

Place `Students_Social_Media_Addiction.csv` in the same directory as `streamlit_app.py`.

### 3. Run the app

```bash
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`.

## 📁 Project Structure

```
project/
├── streamlit_app.py                     # Main Streamlit application
├── Students_Social_Media_Addiction.csv  # Dataset
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

## 🎓 Academic Notes

- **ML Model:** Logistic Regression trained on 6 features (Age, Usage Hours, Sleep, Mental Health, Conflicts, Academic Level) with 80/20 train-test split.
- **Addiction Levels:** Low (score ≤ 4), Medium (5–7), High (8–10).
- **Risk Analyzer:** Heuristic formula combining weighted inputs — distinct from the ML model.

## 🎨 Design

Colorful and vibrant theme with pink/purple/blue gradients, rounded cards,
and animated hover effects on metric cards.

## 📊 Dataset

705 student records with 13 attributes covering demographics, social media
usage patterns, sleep, mental health, and academic impact.

### 🧑‍⚕️ RL Intervention Advisor (Q-learning)
Tabular Q-learning agent (`rl_advisor.py`) that learns which habit changes (cut usage, more sleep, mental-health support, fewer conflicts) lower a student's predicted addiction risk for the least effort. The environment is the trained model, so results are associative, not causal. Includes learning curves, Q-table heatmap, per-student plans, and a comparison against random, "always cut usage" and brute-force-optimal policies.
