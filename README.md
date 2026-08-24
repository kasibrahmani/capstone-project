# Air Quality Level Prediction

A professional Streamlit dashboard for predicting Indian AQI from pollution and weather inputs. Location fields identify the result only; the model uses environmental features exclusively.

## Run

1. Install dependencies: `pip install -r requirements.txt`
2. Train once from the provided dataset: `python model/train_model.py`
3. Start the dashboard: `streamlit run app.py`

The model is deliberately not trained during app navigation. If `model/aqi_model.joblib` is missing, the app provides a clear setup message rather than generating a fabricated prediction.
