"""Train the AQI model once, using only the project's supplied dataset."""
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "final_air_quality_weather_dataset_with_season.csv"
OUTPUT = Path(__file__).resolve().parent / "aqi_model.joblib"
METRICS = Path(__file__).resolve().parent / "metrics.json"
FEATURES = ["CO", "NH3", "NO2", "OZONE", "PM10", "PM2.5", "SO2", "Temperature", "Humidity", "Wind_Speed", "Season"]

if not DATA.exists():
    sys.exit(f"Dataset not found: {DATA}")

df = pd.read_csv(DATA)
missing = set(FEATURES + ["AQI"]) - set(df.columns)
if missing:
    sys.exit(f"Dataset is missing columns: {', '.join(sorted(missing))}")

X, y = df[FEATURES], pd.to_numeric(df["AQI"], errors="coerce")
valid = y.notna()
X, y = X.loc[valid], y.loc[valid]
numeric = FEATURES[:-1]
preprocessor = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
    ("season", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore"))]), ["Season"]),
])
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=350, min_samples_leaf=2, random_state=42, n_jobs=-1)),
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
predicted = model.predict(X_test)
metrics = {
    "MAE": round(float(mean_absolute_error(y_test, predicted)), 2),
    "RMSE": round(float(mean_squared_error(y_test, predicted) ** 0.5), 2),
    "R2": round(float(r2_score(y_test, predicted)), 3),
    "model": "Random Forest Regressor",
    "features": FEATURES,
}
joblib.dump(model, OUTPUT)
pd.Series(metrics).to_json(METRICS, indent=2)
print(f"Saved {OUTPUT}\nMetrics: {metrics}")
