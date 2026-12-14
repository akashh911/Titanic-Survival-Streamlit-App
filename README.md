# Project 05: Interactive Titanic Survival Web App (Streamlit)

**InternCircle — Data Science & AI Internship | Project 05**

## Overview
An interactive Streamlit web application that loads a serialized Scikit-Learn `DecisionTreeClassifier` (`model.joblib`) via `@st.cache_resource` and predicts Titanic survival probability in real time from passenger inputs (`pclass`, `sex`, `age`, `fare`).

## Features
- **Cached Model Loading:** Loads `model.joblib` once via `@st.cache_resource`.
- **Interactive Controls:** Ticket class `selectbox`, sex `radio`, age `slider`, and fare `slider` with sensible limits.
- **Live Prediction & Explanation:** Computes `predict_proba` on a one-row DataFrame matching training feature order (`["pclass", "sex", "age", "fare"]`) and displays probability with `st.metric` plus an educational disclaimer caption.
- **Friendly Error Handling:** Catches missing `model.joblib` or invalid inputs cleanly without stack traces, and includes an optional sidebar button to generate `model.joblib` on first run.

## Project Structure
```text
titanic-streamlit-app-interncircle/
├── app.py                     # Streamlit web application
├── train_and_save_model.ipynb # Colab notebook to train & export model.joblib
├── train_model.py             # Standalone Python script to train & export model.joblib
├── model.joblib               # Saved DecisionTreeClassifier
├── requirements.txt           # Pinned-compatible dependencies for Streamlit Community Cloud
├── .gitignore                 # Ignored local/temp files
└── README.md                  # Project overview and deployment steps
```

## How to Run Locally or Deploy
### Deploy on Streamlit Community Cloud (Free)
1. Run `train_and_save_model.ipynb` in Google Colab and download `model.joblib`.
2. Upload all files (including `app.py`, `model.joblib`, `requirements.txt`, `train_model.py`, `README.md`, and `.gitignore`) to a **Public** GitHub repository.
3. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
4. Click **Create app → Deploy a public app from GitHub**, select your repository, branch `main`, and main file path `app.py`.
5. Click **Deploy!** and test the live public URL on desktop and mobile.

### Run Locally
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
