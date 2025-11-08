# Customer Churn Prediction (End-to-End)

An end-to-end basic data science project that generates/loads customer churn data, cleans and preprocesses it, trains a RandomForest model, evaluates performance, and serves predictions via a Streamlit dashboard.

## What you will learn
- Data preparation with Pandas
- Feature engineering with scikit-learn ColumnTransformer/Pipeline
- Model training and evaluation (RandomForest)
- Saving/loading models
- Building a simple Streamlit app for interactive predictions

## Project structure
```
.
├── app.py                 # Streamlit UI
├── train.py               # Data + preprocessing + training + save model
├── customer_churn.csv     # Dataset (auto-generated on first run if missing)
├── churn_model.pkl        # Saved pipeline model (created by train.py)
├── churn_notebook.ipynb   # EDA/Walkthrough (optional)
├── requirements.txt       # Dependencies
└── README.md
```

## Quickstart
1) Create a virtual environment and install deps
```
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Train the model (also creates `customer_churn.csv` if not present)
```
python train.py
```
You should see accuracy, classification report, and `churn_model.pkl` saved.

3) Launch the Streamlit app
```
streamlit run app.py
```
Open the provided local URL to use the dashboard.

## Notes
- The training script will generate a synthetic Telco-style dataset if `customer_churn.csv` is not found, so you can run it out-of-the-box.
- The model is stored as a full scikit-learn Pipeline (preprocessing + model), so the app only needs to format inputs as a single-row DataFrame.

## Resume bullets (example)
- Built an end-to-end Customer Churn Prediction system using Python, Pandas, and RandomForest.
- Visualized key churn insights using Matplotlib/Seaborn and an interactive Streamlit dashboard.
- Improved data preprocessing and model accuracy through feature encoding and cleaning.
- Strengthened understanding of the complete data science workflow — from data preparation to deployment.
