import os
import warnings
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

CSV_PATH = "customer_churn.csv"
MODEL_PATH = "churn_model.pkl"
RANDOM_STATE = 42


def generate_synthetic_telco_churn(num_rows: int = 5000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
	"""Generate a synthetic Telco-like churn dataset if no CSV is present."""
	rng = np.random.default_rng(random_state)
	gender = rng.choice(["Male", "Female"], size=num_rows)
	SeniorCitizen = rng.integers(0, 2, size=num_rows)
	Partner = rng.choice(["Yes", "No"], size=num_rows)
	Dependents = rng.choice(["Yes", "No"], size=num_rows)
	tenure = rng.integers(0, 72, size=num_rows)
	PhoneService = rng.choice(["Yes", "No"], size=num_rows)
	MultipleLines = rng.choice(["No", "Yes", "No phone service"], size=num_rows, p=[0.5, 0.4, 0.1])
	InternetService = rng.choice(["DSL", "Fiber optic", "No"], size=num_rows, p=[0.35, 0.55, 0.10])
	OnlineSecurity = rng.choice(["Yes", "No", "No internet service"], size=num_rows, p=[0.3, 0.6, 0.1])
	OnlineBackup = rng.choice(["Yes", "No", "No internet service"], size=num_rows, p=[0.35, 0.55, 0.1])
	DeviceProtection = rng.choice(["Yes", "No", "No internet service"], size=num_rows, p=[0.35, 0.55, 0.1])
	TechSupport = rng.choice(["Yes", "No", "No internet service"], size=num_rows, p=[0.3, 0.6, 0.1])
	StreamingTV = rng.choice(["Yes", "No", "No internet service"], size=num_rows, p=[0.45, 0.45, 0.1])
	StreamingMovies = rng.choice(["Yes", "No", "No internet service"], size=num_rows, p=[0.45, 0.45, 0.1])
	Contract = rng.choice(["Month-to-month", "One year", "Two year"], size=num_rows, p=[0.6, 0.25, 0.15])
	PaperlessBilling = rng.choice(["Yes", "No"], size=num_rows, p=[0.7, 0.3])
	PaymentMethod = rng.choice([
		"Electronic check",
		"Mailed check",
		"Bank transfer (automatic)",
		"Credit card (automatic)",
	], size=num_rows, p=[0.45, 0.2, 0.2, 0.15])
	MonthlyCharges = np.round(rng.normal(75, 30, size=num_rows).clip(18, 180), 2)
	TotalCharges = np.round(MonthlyCharges * (tenure + rng.normal(0, 2, size=num_rows)).clip(0, None), 2)
	# Churn probability shaped by some drivers
	prob = (
		0.55 * (Contract == "Month-to-month").astype(float)
		+ 0.15 * (InternetService == "Fiber optic").astype(float)
		+ 0.10 * (PaperlessBilling == "Yes").astype(float)
		+ 0.20 * (MonthlyCharges > 90).astype(float)
		+ 0.10 * (tenure < 12).astype(float)
	)
	prob = 1 / (1 + np.exp(- (prob - 1.0)))
	Churn = (rng.random(num_rows) < prob).astype(int)

	return pd.DataFrame({
		"gender": gender,
		"SeniorCitizen": SeniorCitizen,
		"Partner": Partner,
		"Dependents": Dependents,
		"tenure": tenure,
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
		"MonthlyCharges": MonthlyCharges,
		"TotalCharges": TotalCharges,
		"Churn": Churn,
	})


def load_or_generate(csv_path: str) -> pd.DataFrame:
	if os.path.exists(csv_path):
		print(f"[data] Loading dataset from {csv_path}")
		return pd.read_csv(csv_path)
	print("[data] CSV not found. Generating synthetic dataset...")
	df = generate_synthetic_telco_churn()
	df.to_csv(csv_path, index=False)
	print(f"[data] Saved synthetic dataset to {csv_path}")
	return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
	X = df.drop(columns=["Churn"]) if "Churn" in df.columns else df.copy()
	y = df["Churn"].astype(int) if "Churn" in df.columns else None
	return X, y


def build_preprocess_model(X: pd.DataFrame) -> Pipeline:
	numeric_features = [
		"tenure",
		"MonthlyCharges",
		"TotalCharges",
	]
	categorical_features = [
		c for c in X.columns if c not in numeric_features
	]

	numeric_transformer = Pipeline(steps=[
		("scaler", StandardScaler(with_mean=False)),
	])

	categorical_transformer = OneHotEncoder(handle_unknown="ignore")

	preprocess = ColumnTransformer(
		transformers=[
			("num", numeric_transformer, numeric_features),
			("cat", categorical_transformer, categorical_features),
		]
	)

	rf = RandomForestClassifier(
		n_estimators=300,
		max_depth=None,
		random_state=RANDOM_STATE,
	)

	clf = Pipeline(steps=[("preprocess", preprocess), ("model", rf)])
	return clf


def main() -> None:
	df = load_or_generate(CSV_PATH)
	# Basic cleaning: coerce numeric TotalCharges if loaded externally
	if "TotalCharges" in df.columns:
		df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
		df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

	X, y = split_features_target(df)
	assert y is not None, "Target column 'Churn' is required in dataset."

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
	)

	clf = build_preprocess_model(X_train)
	print("[train] Fitting model...")
	clf.fit(X_train, y_train)

	print("[eval] Evaluating on test set...")
	y_pred = clf.predict(X_test)
	acc = accuracy_score(y_test, y_pred)
	print(f"Accuracy: {acc:.4f}")
	print("\nClassification Report:\n", classification_report(y_test, y_pred))
	print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

	joblib.dump(clf, MODEL_PATH)
	print(f"[save] Model pipeline saved to {MODEL_PATH}")


if __name__ == "__main__":
	main()
