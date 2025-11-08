import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "churn_model.pkl"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="centered")

st.title("📊 Customer Churn Prediction Dashboard")
st.write("Enter customer details to predict churn. This demo uses a RandomForest model and preprocessing pipeline.")

@st.cache_resource
def load_model():
	return joblib.load(MODEL_PATH)


def ensure_model_loaded():
	try:
		model = load_model()
		return model
	except Exception as e:
		st.error("Model file not found. Please run 'python train.py' first to create churn_model.pkl.")
		st.stop()


with st.sidebar:
	st.header("About")
	st.markdown(
		"This app loads a trained pipeline (preprocessing + RandomForest) and predicts churn probability."
	)

# Collect inputs
col1, col2 = st.columns(2)
with col1:
	gender = st.selectbox("Gender", ["Male", "Female"])
	SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
	Partner = st.selectbox("Partner", ["Yes", "No"])
	Dependents = st.selectbox("Dependents", ["Yes", "No"])
	tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
	PhoneService = st.selectbox("Phone Service", ["Yes", "No"]) 
	MultipleLines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"]) 
	InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"]) 

with col2:
	OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"]) 
	OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"]) 
	DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"]) 
	TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"]) 
	StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"]) 
	StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"]) 
	Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"]) 
	PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"]) 
	PaymentMethod = st.selectbox(
		"Payment Method",
		["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
	)

MonthlyCharges = st.slider("Monthly Charges", min_value=0.0, max_value=200.0, value=75.0, step=0.5)
TotalCharges = st.number_input("Total Charges", min_value=0.0, value=float(tenure) * float(MonthlyCharges))

if st.button("Predict Churn"):
	model = ensure_model_loaded()
	input_row = {
		"gender": gender,
		"SeniorCitizen": SeniorCitizen,
		"Partner": Partner,
		"Dependents": Dependents,
		"tenure": int(tenure),
		"PhoneService": PhoneService,
		"MultipleLines": MultipleLines,
		"InternetService": InternetService,
		"OnlineSecurity": OnlineSecurity,
		"OnlineBackup": OnlineBackup,
		"DeviceProtection": DeviceProtection,
		"TechSupport": TechSupport,
		"StreamingTV": StreamingTV,
		"StreamingMovies": StreamingMovies,
		"Contract": Contract,
		"PaperlessBilling": PaperlessBilling,
		"PaymentMethod": PaymentMethod,
		"MonthlyCharges": float(MonthlyCharges),
		"TotalCharges": float(TotalCharges),
	}
	X = pd.DataFrame([input_row])
	proba = model.predict_proba(X)[0][1]
	pred = int(proba >= 0.5)

	st.subheader("Prediction")
	st.metric(label="Churn Probability", value=f"{proba*100:.1f}%")
	if pred == 1:
		st.warning("⚠️ Customer likely to churn")
	else:
		st.success("✅ Customer will stay")

st.caption("Tip: If you see an error about the model file, run: python train.py")
