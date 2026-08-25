from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit as st

OPENAQ_API_KEY = st.secrets["OPENAQ_API_KEY"]

try:
    import folium
    from streamlit_folium import st_folium
    MAP_AVAILABLE = True
except ImportError:
    MAP_AVAILABLE = False

try:
    from streamlit_js_eval import get_geolocation
    GEOLOCATION_AVAILABLE = True
except ImportError:
    GEOLOCATION_AVAILABLE = False

st.set_page_config(page_title="Air Quality Intelligence", page_icon="🌍", layout="wide")
ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "final_air_quality_weather_dataset_with_season.csv"
if not DATA_PATH.exists():
    DATA_PATH = ROOT / "final_air_quality_weather_dataset_with_season.csv"
MODEL_PATH = ROOT / "model" / "aqi_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"
FEATURES = ["CO", "NH3", "NO2", "OZONE", "PM10", "PM2.5", "SO2", "Temperature", "Humidity", "Wind_Speed", "Season"]
COLORS = {"Good": "#2E7D32", "Satisfactory": "#66BB6A", "Moderate": "#FBC02D", "Poor": "#F57C00", "Very Poor": "#D32F2F", "Severe": "#7B1FA2"}
PAGES = ["🏠 Dashboard", "🌫️ Current Air Quality", "🏭 Pollution Drivers", "🗺️ AQI Map", "🚨 Alerts & Warnings", "📄 Reports", "💬 AI Assistant", "⚙️ About"]

PAGES.extend(["\U0001f4e1 Live Air Quality", "\U0001f916 Live AQI Prediction", "\U0001f4c8 AQI Trends", "\U0001f9e0 AQI Explanation"])

st.markdown("""<style>
html, body, [class*="css"] {font-family:Inter,Arial,Helvetica,sans-serif;font-size:14px;color:#111827;}
[data-testid="stAppViewContainer"] {background:#f8fafc;padding-top:0!important;}
[data-testid="stMainBlockContainer"] {max-width:1400px!important;padding:1.1rem 1.5rem 2rem!important;}
h1 {font-size:28px!important;font-weight:700!important;line-height:1.2!important;margin:0 0 4px!important;color:#172033!important;}
h2 {font-size:20px!important;font-weight:650!important;line-height:1.25!important;color:#172033!important;}
h3 {font-size:16px!important;font-weight:600!important;line-height:1.3!important;color:#172033!important;}
p,.stMarkdown {font-size:14px!important;line-height:1.45!important;color:#374151!important;}
label,[data-testid="stWidgetLabel"] p {font-size:12px!important;color:#374151!important;}
[data-testid="stCaptionContainer"],.stCaption {font-size:11px!important;color:#6b7280!important;}
[data-testid="stSidebar"] {background:#102a43;min-width:270px!important;max-width:270px!important;}
[data-testid="stSidebar"] * {color:#f8fafc;}
[data-testid="stSidebar"] h1 {font-size:18px!important;color:#fff!important;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {font-size:12px!important;color:#e5edf5!important;}
[data-testid="stSidebar"] [data-baseweb="select"] *,[data-testid="stSidebar"] input {color:#172033!important;}
[data-testid="stSidebar"] [data-baseweb="input"] input {font-size:13px!important;min-height:38px!important;}
[data-testid="stSidebar"] [data-baseweb="select"] > div {min-height:38px!important;font-size:13px!important;}
[data-testid="stSidebar"] .stRadio label {font-size:13px!important;padding:2px 0;}
[data-testid="stSidebar"] .stButton>button {height:38px;font-size:13px!important;}
.metric-card{background:#fff;border:1px solid #e4ebf3;border-radius:12px;padding:13px 14px;box-shadow:0 3px 12px rgba(16,42,67,.06);height:102px;box-sizing:border-box;}
.metric-card small{font-size:11px;color:#4b5563!important;text-transform:uppercase;font-weight:700;letter-spacing:.03em}.metric-card h2{font-size:26px!important;margin:5px 0 2px!important;color:#111827!important}.metric-card .metric-sub{font-size:12px;color:#6b7280!important;}
.result{border-radius:12px;padding:12px 16px;margin:12px 0;min-height:72px;box-sizing:border-box}.result small{font-size:11px!important}.result h2{font-size:28px!important;margin:2px 0!important;color:#fff!important}.result b{font-size:13px}.result .result-description{font-size:13px!important;margin:4px 0 0;color:#fff!important;}
.alert-card{padding:12px 16px;border-radius:10px;margin:10px 0;min-height:70px;box-sizing:border-box;border-left:5px solid #627d98;background:#fff;box-shadow:0 2px 8px rgba(16,42,67,.05)}.alert-title{font-size:15px!important;font-weight:700;color:#172033!important}.alert-message{font-size:13px!important;line-height:1.4;color:#374151!important;margin-top:3px}
.stButton>button{border-radius:8px;font-weight:700;width:100%;font-size:13px!important;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not DATA_PATH.exists(): return pd.DataFrame()
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists(): return None
    return joblib.load(MODEL_PATH)

def category(aqi: float) -> str:
    if aqi <= 50: return "Good"
    if aqi <= 100: return "Satisfactory"
    if aqi <= 200: return "Moderate"
    if aqi <= 300: return "Poor"
    if aqi <= 400: return "Very Poor"
    return "Severe"

def description(cat):
    return {"Good":"Air quality is good for normal outdoor activity.", "Satisfactory":"Air quality is acceptable for most people.", "Moderate":"Sensitive individuals may consider reducing prolonged outdoor exposure.", "Poor":"Consider reducing prolonged outdoor exposure.", "Very Poor":"Air quality is very poor; limit prolonged outdoor exposure.", "Severe":"Air quality is severe; avoid prolonged outdoor exposure."}[cat]

def value_range(df, column, default):
    values = pd.to_numeric(df.get(column, pd.Series(dtype=float)), errors="coerce").dropna()
    if values.empty: return 0.0, max(default * 3, 1.0), float(default)
    low, high = max(0.0, float(values.min())), float(values.max())
    return low, max(high * 1.2, low + 1), float(values.median())

def state_defaults(df):
    for feature in FEATURES:
        if feature == "Season": continue
        if feature not in st.session_state:
            st.session_state[feature] = value_range(df, feature, 10)[2]
    st.session_state.setdefault("state", "Telangana"); st.session_state.setdefault("city", "Hyderabad")
    st.session_state.setdefault("Season", "Monsoon"); st.session_state.setdefault("prediction", None); st.session_state.setdefault("chat", [])
    st.session_state.setdefault("chat_history", st.session_state["chat"])

def input_sidebar(df):
    with st.sidebar:
        st.title("🌍 Air Quality\nIntelligence")
        st.caption("India Air Quality Monitoring & Prediction")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider(); st.subheader("Input Parameters"); st.caption("Country: India")
        states = sorted(set(df.get("state", pd.Series(dtype=str)).dropna()))
        state = st.selectbox("State", sorted(set(states + [st.session_state.state])), key="state")
        city = st.text_input("City", key="city", placeholder="Enter any city")
        st.caption("Pollutants (µg/m³, except as recorded)")
        cols = ["CO", "NH3", "NO2", "OZONE", "PM2.5", "PM10", "SO2"]
        for name in cols:
            lo, hi, default = value_range(df, name, 10)
            st.number_input(name, min_value=0.0, max_value=hi, key=name, step=max(round((hi-lo)/100, 1), .1))
        st.caption("Weather")
        for name, label, min_v in [("Temperature", "Temperature (°C)", -30.0), ("Humidity", "Humidity (%)", 0.0), ("Wind_Speed", "Wind Speed (km/h)", 0.0)]:
            _, hi, _ = value_range(df, name, 20)
            st.number_input(label, min_value=min_v, max_value=100.0 if name == "Humidity" else hi, key=name)
        st.selectbox("Season", ["Winter", "Summer", "Monsoon", "Post-Monsoon"], key="Season")
        predict = st.button("🔮 Predict AQI", type="primary")
        if st.button("↻ Reset"):
            for k in FEATURES + ["prediction"]: st.session_state.pop(k, None)
            st.rerun()
    if predict:
        if not city.strip(): st.sidebar.error("Please enter a city.")
        elif load_model() is None: st.sidebar.error("⚠️ AQI model not found. Please place the trained model inside the model folder.")
        else:
            frame = pd.DataFrame([{f: st.session_state[f] for f in FEATURES}])
            try:
                result = float(load_model().predict(frame)[0]); result = max(0, round(result))
                st.session_state.prediction = {"aqi": result, "category": category(result), "time": datetime.now().strftime("%d %b %Y, %H:%M")}
                st.sidebar.success("Prediction updated.")
            except Exception as exc: st.sidebar.error(f"Prediction could not be completed: {exc}")
    return page

def current():
    return st.session_state.prediction or {"aqi": None, "category": "—", "time": "Not yet predicted"}

def result_card(p):
    if p["aqi"] is None:
        st.info("Enter input parameters and select **Predict AQI** to see a model prediction."); return
    color = COLORS[p["category"]]
    st.markdown(f"<div class='result' style='background:{color}'><small>PREDICTED AQI · {st.session_state.city}, {st.session_state.state}</small><h2>{p['aqi']}</h2><b>{p['category']}</b><div class='result-description'>{description(p['category'])}</div></div>", unsafe_allow_html=True)

def metrics(p):
    items = [("Current AQI", "—" if p['aqi'] is None else p['aqi'], p['category']), ("PM2.5", f"{st.session_state['PM2.5']:.1f} µg/m³", "entered value"), ("PM10", f"{st.session_state['PM10']:.1f} µg/m³", "entered value"), ("Temperature", f"{st.session_state['Temperature']:.1f} °C", "weather"), ("Humidity", f"{st.session_state['Humidity']:.0f}%", "weather")]
    for col, (label, value, sub) in zip(st.columns(5), items):
        accent = f"border-top:3px solid {COLORS[p['category']]};" if label == "Current AQI" and p['aqi'] is not None else ""
        col.markdown(f"<div class='metric-card' style='{accent}'><small>{label}</small><h2>{value}</h2><div class='metric-sub'>{sub}</div></div>", unsafe_allow_html=True)

def gauge(aqi, cat):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=aqi or 0, number={"suffix":" AQI"}, gauge={"axis":{"range":[0,500]}, "bar":{"color":COLORS.get(cat,"#627d98")}, "steps":[{"range":[0,50],"color":"#e8f5e9"},{"range":[50,100],"color":"#dcedc8"},{"range":[100,200],"color":"#fff9c4"},{"range":[200,300],"color":"#ffe0b2"},{"range":[300,400],"color":"#ffcdd2"},{"range":[400,500],"color":"#e1bee7"}]}))
    fig.update_layout(height=285, margin=dict(l=15,r=15,t=20,b=5), font=dict(color="#172033", size=11)); return fig

def compact_chart(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=30, r=15, t=45, b=30), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#172033", size=11), title_font=dict(size=16, color="#172033"), legend=dict(font=dict(size=10)))
    fig.update_xaxes(title_font=dict(size=11), tickfont=dict(size=10), gridcolor="#e5e7eb")
    fig.update_yaxes(title_font=dict(size=11), tickfont=dict(size=10), gridcolor="#e5e7eb")
    return fig

# Live OpenAQ support is deliberately isolated from the existing manual pipeline.
OPENAQ_BASE = "https://api.openaq.org/v3"
LIVE_PARAMETERS = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2", "so2": "SO2", "co": "CO", "o3": "OZONE", "nh3": "NH3"}

def openaq_api_key():
    """Return the server-side secret without ever displaying it."""
    return st.secrets["OPENAQ_API_KEY"] if "OPENAQ_API_KEY" in st.secrets else None

@st.cache_data(ttl=300, show_spinner=False)
def openaq_request(path, api_key, params=None):
    try:
        response = requests.get(f"{OPENAQ_BASE}{path}", headers={"X-API-Key": api_key}, params=params or {}, timeout=12)
        if response.status_code == 429:
            return {"_error": "The live air-quality service is temporarily rate limited."}
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return {"_error": "Live air-quality service is temporarily unavailable."}
    except ValueError:
        return {"_error": "Live air-quality service returned an unreadable response."}

def distance_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    a = np.sin(np.radians(lat2-lat1)/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(np.radians(lon2-lon1)/2)**2
    return float(2 * radius * np.arcsin(np.sqrt(a)))

def location_coordinates(location):
    coords = location.get("coordinates") or {}
    try:
        return float(coords["latitude"]), float(coords["longitude"])
    except (KeyError, TypeError, ValueError):
        return None

def latest_pollutants(results):
    values, observed = {}, {}
    for item in results:
        parameter = item.get("parameter") or {}
        name = str(parameter.get("name", "")).lower()
        if name not in LIVE_PARAMETERS or item.get("value") is None:
            continue
        try:
            values[LIVE_PARAMETERS[name]] = {"value": float(item["value"]), "unit": parameter.get("units") or "", "parameter": name}
            dt = item.get("datetime") or item.get("datetimeTo") or {}
            observed[LIVE_PARAMETERS[name]] = dt.get("utc") or dt.get("local") or "Not available"
        except (TypeError, ValueError):
            continue
    return values, observed

def fetch_live_station(latitude, longitude):
    key = openaq_api_key()
    if not key:
        return {"error": "Live air quality needs an OpenAQ API key in Streamlit Secrets."}
    payload = openaq_request("/locations", key, {"coordinates": f"{latitude},{longitude}", "radius": 25000, "limit": 100, "page": 1})
    if payload.get("_error"):
        return {"error": payload["_error"]}
    nearby = []
    for item in payload.get("results", []):
        coords = location_coordinates(item)
        if coords:
            nearby.append((distance_km(latitude, longitude, *coords), item, coords))
    if not nearby:
        return {"error": "No nearby monitoring station was found."}
    distance, station, coords = min(nearby, key=lambda item: item[0])
    latest = openaq_request(f"/locations/{station['id']}/latest", key, {"limit": 100, "page": 1})
    if latest.get("_error"):
        return {"error": latest["_error"]}
    pollutants, observed = latest_pollutants(latest.get("results", []))
    provider = station.get("provider") or {}
    return {"latitude": latitude, "longitude": longitude, "accuracy": st.session_state.get("live_accuracy"), "station": station,
            "station_latitude": coords[0], "station_longitude": coords[1], "distance_km": distance,
            "provider": provider.get("name") if isinstance(provider, dict) else str(provider or "Not available"),
            "pollutants": pollutants, "observed": observed,
            "last_updated": max(observed.values(), default=station.get("datetimeLast", {}).get("utc", "Not available"))}

def safe_live_model_frame(df, live):
    """Use measured values only when their units match the dataset's mass-concentration scale."""
    frame, fallbacks = {}, []
    for feature in FEATURES:
        if feature == "Season":
            frame[feature] = st.session_state["Season"]
            continue
        measurement = live.get("pollutants", {}).get(feature)
        unit = str(measurement.get("unit", "")).replace("³", "3").lower() if measurement else ""
        compatible = measurement and ("µg/m3" in unit or "ug/m3" in unit or "μg/m3" in unit)
        if compatible:
            frame[feature] = measurement["value"]
        else:
            frame[feature] = value_range(df, feature, 10)[2]
            fallbacks.append(feature if not measurement else f"{feature} (unit not compatible with the model)")
    return pd.DataFrame([frame]), fallbacks

def display_manual_fallback(message):
    st.warning(message)
    st.info("Use the existing manual inputs in the sidebar, then select **Predict AQI**.")

def resolve_browser_location():
    if st.button("📍 Use My Live Location", type="primary", key="live_location_button"):
        st.session_state["request_live_location"] = True
    if not st.session_state.get("request_live_location"):
        return None
    if not GEOLOCATION_AVAILABLE:
        display_manual_fallback("Browser geolocation requires the optional `streamlit-js-eval` package.")
        return None
    try:
        raw = get_geolocation(component_key="openaq_browser_location")
    except TypeError:
        raw = get_geolocation()
    except Exception:
        display_manual_fallback("Browser location could not be requested. Check browser location permission.")
        return None
    coords = (raw or {}).get("coords", raw or {}) if isinstance(raw, dict) else {}
    try:
        st.session_state["live_accuracy"] = coords.get("accuracy")
        return float(coords["latitude"]), float(coords["longitude"])
    except (KeyError, TypeError, ValueError):
        st.caption("Waiting for browser location permission…")
        return None

def live_air_quality_page():
    st.title("📡 Live Air Quality")
    st.caption("Finds the nearest available OpenAQ monitoring station; it is not a measurement at your exact location.")
    location = resolve_browser_location()
    if not location:
        return
    live = fetch_live_station(*location)
    st.session_state["live_air_data"] = live
    if live.get("error"):
        display_manual_fallback(live["error"])
        return
    st.subheader("📍 Current Location")
    a, b, c = st.columns(3); a.metric("Latitude", f"{live['latitude']:.5f}"); b.metric("Longitude", f"{live['longitude']:.5f}"); c.metric("Location accuracy", "Not available" if live["accuracy"] is None else f"{live['accuracy']:.0f} m")
    station = live["station"]
    st.subheader("📡 Nearest Monitoring Station")
    st.write(f"**{station.get('name', 'Unnamed station')}** · {station.get('locality') or station.get('city') or 'Locality not available'}")
    st.caption(f"Provider: {live['provider']} · Distance: {live['distance_km']:.1f} km · Coordinates: {live['station_latitude']:.5f}, {live['station_longitude']:.5f} · Last updated: {live['last_updated']}")
    st.info("These measurements are from the nearest available monitoring station.")
    rows = []
    for name in ["PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3"]:
        item = live["pollutants"].get(name)
        rows.append({"Pollutant": name.replace("OZONE", "O₃"), "Latest value": "Not available" if not item else f"{item['value']:g} {item['unit']}", "Observed": live["observed"].get(name, "Not available")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Data source: OpenAQ · Station: {station.get('name', 'Unnamed station')} · Last updated: {live['last_updated']} · Distance: {live['distance_km']:.1f} km")

def get_live_data_or_fallback():
    live = st.session_state.get("live_air_data")
    if not live or live.get("error"):
        display_manual_fallback("Use **Live Air Quality** first to retrieve a station reading.")
        return None
    return live

def live_prediction_page(df):
    st.title("🤖 Live AQI Prediction")
    live = get_live_data_or_fallback()
    if not live:
        return
    frame, fallbacks = safe_live_model_frame(df, live)
    rows = [{"Input": f.replace("OZONE", "O₃").replace("_", " "), "Value": frame.iloc[0][f], "Source": "Nearest station" if f not in fallbacks and not any(x.startswith(f + " ") for x in fallbacks) else "Dataset median fallback"} for f in FEATURES]
    rows.extend([{"Input": "Wind Direction", "Value": "Not available", "Source": "Not reported by OpenAQ"}, {"Input": "Pressure", "Value": "Not available", "Source": "Not reported by OpenAQ"}, {"Input": "Rainfall", "Value": "Not available", "Source": "Not reported by OpenAQ"}])
    st.subheader("🌫️ Live Input Values"); st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if fallbacks:
        st.info("Fallback values used from the existing dataset medians: " + ", ".join(fallbacks) + ".")
    model = load_model()
    if model is None:
        display_manual_fallback("The existing AQI model could not be loaded.")
        return
    try:
        result = max(0, round(float(model.predict(frame)[0])))
    except Exception:
        display_manual_fallback("Live values could not safely be prepared for the existing model.")
        return
    prediction = {"aqi": result, "category": category(result), "time": datetime.now().strftime("%d %b %Y, %H:%M")}
    st.session_state["live_prediction"] = prediction
    st.subheader("🤖 ML MODEL"); st.markdown("↓")
    color = COLORS[prediction["category"]]
    st.markdown(f"<div class='result' style='background:{color}'><small>LIVE MODEL PREDICTION</small><h2>{result}</h2><b>{prediction['category']}</b><div class='result-description'>Prediction timestamp: {prediction['time']}</div></div>", unsafe_allow_html=True)

def aqi_trends_page():
    st.title("📈 AQI Trends")
    live = get_live_data_or_fallback()
    if not live:
        return
    period = st.selectbox("Time range", ["6 hours", "12 hours", "24 hours", "7 days"], key="trend_period")
    sensors = openaq_request(f"/locations/{live['station']['id']}/sensors", openaq_api_key(), {"limit": 100, "page": 1})
    if sensors.get("_error"):
        st.info("Historical data is not available for this station.")
        return
    hours = {"6 hours": 6, "12 hours": 12, "24 hours": 24, "7 days": 168}[period]
    since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)).isoformat()
    series = []
    for sensor in sensors.get("results", []):
        param = str((sensor.get("parameter") or {}).get("name", "")).lower()
        if param not in LIVE_PARAMETERS:
            continue
        history = openaq_request(f"/sensors/{sensor['id']}/hours", openaq_api_key(), {"datetime_from": since, "limit": 1000, "page": 1})
        for item in history.get("results", []):
            try:
                series.append({"Time": (item.get("datetimeFrom") or item.get("datetime") or {}).get("utc"), "Pollutant": LIVE_PARAMETERS[param].replace("OZONE", "O₃"), "Value": float(item["value"])})
            except (TypeError, ValueError, KeyError):
                continue
    trend = pd.DataFrame(series).dropna(subset=["Time"]) if series else pd.DataFrame()
    if trend.empty:
        st.info("Historical data is not available for this station.")
        return
    trend["Time"] = pd.to_datetime(trend["Time"], utc=True)
    st.plotly_chart(compact_chart(px.line(trend, x="Time", y="Value", color="Pollutant", title=f"Station pollutant trends — {period}")), use_container_width=True)
    if st.session_state.get("live_prediction"):
        prediction = st.session_state["live_prediction"]
        st.caption(f"Current live-model AQI: {prediction['aqi']} ({prediction['category']}). An AQI history is not shown unless the station/API supplies enough model inputs at each historical time; values are never fabricated.")
    else:
        st.caption("AQI history is not calculated from incomplete station records; the chart shows only retrieved pollutant history.")
    insights = []
    for pollutant, group in trend.groupby("Pollutant"):
        group = group.sort_values("Time")
        if len(group) > 1 and group.iloc[0].Value != 0:
            change = (group.iloc[-1].Value/group.iloc[0].Value-1)*100
            if pollutant == "PM2.5": insights.append(f"PM2.5 is {'increasing' if change > 5 else 'decreasing' if change < -5 else 'relatively stable'} ({change:+.0f}%).")
    if insights: st.info(" ".join(insights))
    else: st.info("Current station history is available, but there are not enough comparable points for a trend insight.")

def aqi_explanation_page(df):
    st.title("🧠 AQI Explanation")
    live = get_live_data_or_fallback()
    if not live:
        return
    prediction = st.session_state.get("live_prediction")
    if prediction:
        st.write(f"Current AQI: **{prediction['aqi']}** · **{prediction['category']}**")
    else:
        st.info("Run **Live AQI Prediction** to see a model AQI alongside this explanation.")
    available = {k: v["value"] for k, v in live["pollutants"].items() if "g/m" in str(v.get("unit", "")).lower()}
    if not available:
        st.info("No compatible mass-concentration pollutant values are available to rank.")
        return
    model = load_model(); estimator = getattr(model, "named_steps", {}).get("regressor") if model is not None else None
    label = "Correlation / analytical importance"
    scores = pd.Series(available, dtype=float)
    if hasattr(estimator, "feature_importances_"):
        try:
            names = model.named_steps["preprocessor"].get_feature_names_out()
            importances = pd.Series(estimator.feature_importances_, index=names)
            weights = {feature: float(importances[[n for n in importances.index if n.endswith("__" + feature)]].sum()) for feature in available}
            scores = scores * pd.Series(weights)
            label = "Model feature importance weighted indicator"
        except Exception:
            pass
    ranked = scores.sort_values().reset_index(); ranked.columns = ["Pollutant", "Indicator"]
    st.subheader("🧠 Main Pollution Drivers"); st.caption(label + ". This is not an exact causal contribution.")
    st.plotly_chart(compact_chart(px.bar(ranked, x="Indicator", y="Pollutant", orientation="h", title="Available pollutant indicators", color_discrete_sequence=["#5b5bd6"])), use_container_width=True)
    strongest = ranked.iloc[-1, 0]
    st.write(f"{strongest.replace('OZONE', 'O₃')} is currently the strongest pollution indicator in the available station data.")
    st.caption("Weather, wind, and rainfall influence cannot be assessed here because OpenAQ station measurements do not provide those values.")

def dashboard(df, p):
    st.title("Air Quality Level Prediction"); st.caption("AI-powered air quality monitoring and prediction for India")
    metrics(p); st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.5, 1]);
    pollutants=["PM2.5","PM10","NO2","CO","NH3","SO2","OZONE"]
    with right:
        corr=df[pollutants+["AQI"]].apply(pd.to_numeric,errors="coerce").corr()["AQI"].drop("AQI").sort_values()
        fig=px.bar(corr,orientation="h",title="Pollution Drivers",labels={"value":"Correlation", "index":"Pollutant"},color_discrete_sequence=["#5b5bd6"])
        st.plotly_chart(compact_chart(fig),use_container_width=True)
    with left:
        fig=px.histogram(df,x="AQI",nbins=24,title="AQI Distribution / Historical AQI Analysis",color_discrete_sequence=["#1976D2"])
        st.plotly_chart(compact_chart(fig),use_container_width=True)
    lower_left, lower_right = st.columns(2)
    with lower_left: st.plotly_chart(gauge(p['aqi'],p['category']),use_container_width=True)
    with lower_right:
        values=pd.DataFrame({"Pollutant":["CO","NH3","NO2","OZONE","PM2.5","PM10","SO2"],"Value":[st.session_state[x] for x in ["CO","NH3","NO2","OZONE","PM2.5","PM10","SO2"]]})
        fig=px.bar(values,x="Pollutant",y="Value",title="Current Pollutant Levels",color="Pollutant",color_discrete_sequence=px.colors.qualitative.Safe)
        st.plotly_chart(compact_chart(fig,285),use_container_width=True)
    dashboard_alert(p)

def current_page(p):
    st.title("Current Air Quality")
    st.caption(f"Location: India · {st.session_state.city}, {st.session_state.state}")
    result_card(p); st.plotly_chart(gauge(p['aqi'], p['category']), use_container_width=True)
    if p['aqi'] is not None:
        st.write(f"Based on the entered pollutant and weather conditions, the predicted AQI for **{st.session_state.city}, {st.session_state.state}** is **{p['aqi']}**, classified as **{p['category']}**.")
    fields = ["CO","NH3","NO2","OZONE","PM2.5","PM10","SO2","Temperature","Humidity","Wind_Speed","Season"]
    st.dataframe(pd.DataFrame({"Measurement":fields,"Value":[st.session_state[x] for x in fields]}), hide_index=True, use_container_width=True)

def drivers(df):
    st.title("Pollution Drivers"); pollutants=["PM2.5","PM10","NO2","CO","NH3","SO2","OZONE"]
    numeric=df[pollutants+["AQI"]].apply(pd.to_numeric,errors="coerce"); corr=numeric.corr(numeric_only=True)["AQI"].drop("AQI").sort_values()
    st.plotly_chart(compact_chart(px.bar(corr, orientation="h", title="Pollutant Correlation with AQI", labels={"value":"Correlation","index":"Pollutant"}, color=corr, color_continuous_scale="RdYlGn")), use_container_width=True)
    model=load_model()
    estimator = getattr(model, "named_steps", {}).get("regressor") if model is not None else None
    if hasattr(estimator, "feature_importances_"):
        try:
            names=model.named_steps["preprocessor"].get_feature_names_out()
        except Exception:
            names=[f"Feature {i+1}" for i in range(len(estimator.feature_importances_))]
        importance=pd.DataFrame({"Feature":names,"Importance":estimator.feature_importances_}).sort_values("Importance")
        st.plotly_chart(compact_chart(px.bar(importance,x="Importance",y="Feature",orientation="h",title="Model Feature Importance",color_discrete_sequence=["#5b5bd6"])), use_container_width=True)
    a,b=st.columns(2); a.plotly_chart(compact_chart(px.scatter(df,x="PM2.5",y="AQI",title="PM2.5 vs AQI",color="AQI_Category")),use_container_width=True); b.plotly_chart(compact_chart(px.scatter(df,x="PM10",y="AQI",title="PM10 vs AQI",color="AQI_Category")),use_container_width=True)
    st.info("Correlation describes association in this dataset. Model feature importance, when available, describes how a fitted model used features; they are not the same measure.")

def map_page(df):
    st.title("🗺️ India AQI Map")
    if not MAP_AVAILABLE: st.error("Install `folium` and `streamlit-folium` to view the interactive map."); return
    state=st.selectbox("Filter state",["All"]+sorted(df.state.dropna().unique().tolist()),key="map_state"); subset=df if state=="All" else df[df.state==state]
    city=st.selectbox("Filter city",["All"]+sorted(subset.city.dropna().unique().tolist()),key="map_city"); subset=subset if city=="All" else subset[subset.city==city]
    cat=st.selectbox("Filter AQI category",["All"]+sorted(subset.AQI_Category.dropna().unique().tolist()),key="map_cat"); subset=subset if cat=="All" else subset[subset.AQI_Category==cat]
    subset=subset.dropna(subset=["latitude","longitude"]); fmap=folium.Map(location=[22.6,79.5],zoom_start=4.5,tiles="CartoDB positron")
    for _,r in subset.iterrows():
        c=COLORS.get(category(float(r.AQI)),"#607d8b"); text=f"<b>{r.city}, {r.state}</b><br>{r.station}<br>AQI: {r.AQI} ({r.AQI_Category})<br>PM2.5: {r['PM2.5']}<br>PM10: {r['PM10']}"
        folium.CircleMarker([r.latitude,r.longitude],radius=7,color=c,fill=True,fill_opacity=.9,popup=text).add_to(fmap)
    st_folium(fmap,height=540,use_container_width=True); st.caption("Legend: " + " · ".join([f"{x} ({c})" for x,c in COLORS.items()]))

def dashboard_alert(p):
    if p['aqi'] is None:
        st.markdown("<div class='alert-card'><div class='alert-title'>🚨 Air Quality Alert</div><div class='alert-message'>Run a prediction to generate AQI-specific alerts.</div></div>", unsafe_allow_html=True); return
    color=COLORS[p['category']]
    warnings=[]
    if st.session_state["PM2.5"] > 100: warnings.append("⚠️ PM2.5 level is elevated.")
    if st.session_state["PM10"] > 100: warnings.append("⚠️ PM10 level is elevated.")
    warning_text=" ".join(warnings) or "Pollutant inputs do not trigger an additional elevated-particle alert."
    st.markdown(f"<div class='alert-card' style='border-left-color:{color}'><div class='alert-title'>🚨 Air Quality Alert · {p['category']}</div><div class='alert-message'>{description(p['category'])} {warning_text}</div></div>", unsafe_allow_html=True)

def alerts(p):
    st.title("🚨 Alerts & Warnings"); dashboard_alert(p)
    for pol in ["PM2.5","PM10"]:
        if st.session_state[pol] > 100: st.warning(f"⚠️ {pol} is elevated relative to a 100 µg/m³ screening threshold.")

def reports(p):
    st.title("📄 Reports")
    if p['aqi'] is None: st.info("Create a prediction first to generate a report."); return
    report={"Country":"India","State":st.session_state.state,"City":st.session_state.city,"Generated":p['time'],"Predicted AQI":p['aqi'],"AQI Category":p['category'],**{x:st.session_state[x] for x in FEATURES}}
    st.dataframe(pd.DataFrame(report.items(),columns=["Field","Value"]),hide_index=True,use_container_width=True)
    st.download_button("Download CSV Report",pd.DataFrame([report]).to_csv(index=False),"aqi_prediction_report.csv","text/csv")

def get_ai_response(question, prediction):
    """Return a topic-specific local answer without needing an external AI service."""
    q = question.lower().strip()
    live = st.session_state.get("live_air_data")
    if live and not live.get("error"):
        live_prediction = st.session_state.get("live_prediction")
        if any(term in q for term in ["current aqi", "current air quality", "live aqi"]):
            if live_prediction:
                return f"The latest nearest-station model prediction is AQI {live_prediction['aqi']} ({live_prediction['category']}) at {live_prediction['time']}."
            return "Live station measurements are available, but a live model prediction has not been run yet. Open Live AQI Prediction to calculate one."
        for phrase, feature in [("pm2.5", "PM2.5"), ("pm10", "PM10"), ("no2", "NO2"), ("so2", "SO2"), ("ozone", "OZONE"), ("o3", "OZONE"), ("nh3", "NH3"), ("ammonia", "NH3")]:
            if phrase in q and any(word in q for word in ["current", "live", "level", "highest", "how much"]):
                item = live["pollutants"].get(feature)
                return f"The nearest station reports {feature.replace('OZONE', 'O₃')} as {item['value']:g} {item['unit']}." if item else "This pollutant is not reported by the nearest station."
        if any(term in q for term in ["which pollutant is highest", "highest pollutant"]):
            if live["pollutants"]:
                name, item = max(live["pollutants"].items(), key=lambda pair: pair[1]["value"])
                return f"Among the available station readings (which may use different units), {name.replace('OZONE', 'O₃')} has the largest reported numeric value: {item['value']:g} {item['unit']}."
    has_prediction = prediction["aqi"] is not None
    current = (f"Your predicted AQI is {prediction['aqi']}, classified as {prediction['category']}. "
               f"{description(prediction['category'])}" if has_prediction else
               "I don't have a current prediction yet. Please enter the pollutant and weather values and click Predict AQI first.")

    # Check current values and specific multi-word intents before generic terms.
    input_values = {"pm2.5": ("PM2.5", "µg/m³"), "pm10": ("PM10", "µg/m³"), "temperature": ("Temperature", "°C"), "humidity": ("Humidity", "%"), "wind speed": ("Wind_Speed", "km/h")}
    if any(term in q for term in ["why is my aqi high", "why high", "high aqi"]): return "A high AQI can result from elevated concentrations of one or more pollutants. PM2.5 and PM10 have strong relationships with AQI in this dataset, while weather can influence concentration and dispersion."
    if any(term in q for term in ["why is my aqi low", "why low", "low aqi"]): return "A lower AQI generally reflects lower pollutant concentrations under the entered conditions. Weather that supports dispersion can also contribute, but the model considers all supplied features together."
    aqi_match = re.search(r"\baqi\s*(\d{1,3})\b", q)
    if aqi_match:
        value = int(aqi_match.group(1))
        return f"An AQI of {value} falls in the {category(value)} category according to this application's classification. {description(category(value))}"
    if any(term in q for term in ["my aqi", "current aqi", "current air quality", "my air quality", "my category", "is the air quality safe", "is my aqi"]): return current
    for phrase, (key, unit) in input_values.items():
        if phrase in q and any(word in q for word in ["my", "current", "level", "value", "how much"]):
            return f"Your current {key.replace('_', ' ')} input is {st.session_state[key]:.1f} {unit}."

    if any(term in q for term in ["accuracy", "mae", "rmse", "r²", "r2", "performance"]):
        return "The current model evaluation reports an R² of 0.9916 (99.16%), MAE of 1.74, and RMSE of 4.51. These test-data results do not mean every future prediction will have exactly the same accuracy."
    if any(term in q for term in ["how is aqi predicted", "prediction method", "how does.*predict", "methodology"]):
        return "The application sends CO, NH3, NO2, OZONE, PM2.5, PM10, SO2, temperature, humidity, wind speed, and season to the trained machine-learning model. The returned AQI is then assigned to its category."
    if any(term in q for term in ["feature", "input parameter", "model input"]):
        return "The prediction model uses CO, NH3, NO2, OZONE, PM2.5, PM10, SO2, Temperature, Humidity, Wind Speed, and Season. State and City identify the location but are not model features."
    if "pm2.5" in q: return "PM2.5 is fine particulate matter with a diameter of 2.5 micrometres or smaller. It can remain suspended in the air, making it an important factor in air-quality assessment."
    if "pm10" in q: return "PM10 is particulate matter with a diameter of 10 micrometres or smaller. It is another important pollutant considered in air-quality assessment."
    if "no2" in q or "nitrogen dioxide" in q: return "NO2 is nitrogen dioxide, a gaseous pollutant commonly associated with combustion processes such as vehicle traffic and fuel burning."
    if "ozone" in q: return "Ground-level ozone is an air pollutant that can form through atmospheric chemical reactions, particularly in the presence of sunlight."
    if "so2" in q or "sulfur dioxide" in q: return "SO2 is sulfur dioxide, a gaseous pollutant often associated with burning sulfur-containing fuels and industrial processes."
    if "nh3" in q or "ammonia" in q: return "NH3 is ammonia. In the atmosphere it can contribute to particle formation and is included as one of this model's pollutant inputs."
    if "carbon monoxide" in q or q == "co" or " co " in f" {q} ": return "CO is carbon monoxide, a gaseous pollutant produced by incomplete combustion. It is included in the AQI prediction inputs."
    if "wind" in q: return "Wind speed can affect how pollutants disperse. Lower wind can allow pollutants to accumulate, while stronger wind can aid dispersion depending on local conditions."
    if "humidity" in q: return "Humidity can influence atmospheric conditions and particulate behaviour, so it is included in the model along with pollutant measurements."
    if "temperature" in q: return "Temperature can influence atmospheric chemistry and pollutant dispersion. The model uses it as one of its weather inputs."
    if "season" in q: return "Season captures recurring weather patterns that can influence pollution concentration and dispersion. Choose Winter, Summer, Monsoon, or Post-Monsoon for prediction."
    if any(term in q for term in ["reduce pollution", "reduce exposure", "protect myself", "avoid pollution"]): return "Reducing vehicle emissions, avoiding unnecessary burning, improving industrial emission controls, increasing green spaces, and using cleaner energy can reduce pollution. For personal exposure, follow official local air-quality guidance."
    if any(term in q for term in ["driver", "what causes pollution", "pollution cause"]): return "The Pollution Drivers page shows correlations between available pollutants and AQI. Correlation describes a relationship in this dataset; it is different from model feature importance."
    if "map" in q: return "The India AQI Map displays actual CSV station coordinates with AQI, category, PM2.5, and PM10 information. Use its filters to explore records by state, city, or category."
    if "alert" in q or "warning" in q: return "Alerts are generated from the current predicted AQI category and elevated PM2.5 or PM10 input values. They provide general, non-diagnostic air-quality guidance."
    if "report" in q: return "The Reports page uses the current prediction to create a downloadable CSV report with location, inputs, weather values, predicted AQI, category, and timestamp."
    if "dataset" in q or "data" in q: return "The application uses a prepared India air-quality dataset containing 509 records with pollutant, location, and weather information, including PM2.5, PM10, NO2, SO2, CO, NH3, OZONE, temperature, humidity, wind speed, and season."
    if any(term in q for term in ["purpose", "objective", "project"]): return "This project is an interactive machine-learning application that predicts AQI from pollutant and weather measurements and presents results through a dashboard, map, alerts, reports, and local assistant."
    if "category" in q or "moderate" in q or "good" in q or "satisfactory" in q or "severe" in q: return "AQI categories are: Good (0–50), Satisfactory (51–100), Moderate (101–200), Poor (201–300), Very Poor (301–400), and Severe (401–500)."
    if "aqi" in q: return "AQI stands for Air Quality Index. It is a numerical indicator of air pollution; a higher AQI generally indicates poorer air quality."
    if any(term in q for term in ["help", "what can you", "capabilities"]): return "I can help with AQI, pollutants, weather conditions, the prediction model, model performance, pollution drivers, alerts, the dataset, reports, the map, or your current prediction."
    return "I can help you with Air Quality and this project. You can ask me about AQI, PM2.5, PM10, CO, NH3, NO2, OZONE, SO2, weather conditions, the prediction model, model performance, pollution drivers, alerts, the dataset, or your current prediction."

def assistant_page(p):
    st.title("💬 AI Air Quality Assistant"); st.caption("A local, rule-based guide using your current prediction. No API key required.")
    for role,msg in st.session_state.chat_history: st.chat_message(role).write(msg)
    if q:=st.chat_input("Ask about AQI, pollutants, or your prediction"):
        st.session_state.chat_history.append(("user",q))
        st.session_state.chat_history.append(("assistant",get_ai_response(q,p)))
        st.session_state.chat = st.session_state.chat_history
        st.rerun()

def about(df):
    st.title("⚙️ About Air Quality Level Prediction")
    st.subheader("Project Overview")
    st.write("Air Quality Level Prediction is a machine-learning application designed to estimate the Air Quality Index (AQI) using pollutant concentrations and weather conditions. It provides a simple, interactive way to understand how environmental conditions can influence air quality.")
    st.subheader("Project Objective")
    st.write("The project develops an interactive ML application that predicts AQI from environmental parameters. It supports AQI prediction, air-quality understanding, pollution-driver analysis, India-map visualization, alerts, reports, and AQI learning through the assistant.")
    st.subheader("Input Parameters")
    st.write("**Pollutants:** CO, NH3, NO2, OZONE, PM2.5, PM10, and SO2  ")
    st.write("**Weather:** Temperature, Humidity, and Wind Speed  ")
    st.write("**Additional:** Season  ")
    st.write("**Location:** Country is fixed as India; State and City identify the requested location only. They are not machine-learning prediction features.")
    st.subheader("Machine Learning")
    st.write("The target variable is **AQI**. The trained model learns relationships between pollutant, weather, and season inputs and AQI from the prepared dataset. It is loaded from the model file when Predict AQI is selected.")
    st.subheader("Model Performance")
    st.write("**MAE:** 1.74  |  **RMSE:** 4.51  |  **R²:** 0.9916  |  **R² %:** 99.16%")
    st.caption("These evaluation values represent the trained model's performance on the test dataset. Performance may vary when the model is retrained with new data; the model is not 100% accurate.")
    st.subheader("AQI Classification")
    st.markdown("0–50 → 🟢 Good  \n51–100 → 🟢 Satisfactory  \n101–200 → 🟡 Moderate  \n201–300 → 🟠 Poor  \n301–400 → 🔴 Very Poor  \n401–500 → 🟣 Severe")
    st.subheader("Dataset")
    st.write(f"The prepared India air-quality dataset contains **{len(df)} records** with pollutant, location, and weather information, including CO, NH3, NO2, OZONE, PM2.5, PM10, SO2, temperature, humidity, wind speed, and season.")
    st.subheader("Application Workflow")
    st.markdown("User Input  →  Data Validation  →  Feature Preparation  →  Machine Learning Model  →  AQI Prediction  →  AQI Category  →  Visualization & Alerts")
    st.subheader("Project Features")
    st.write("AQI Prediction · Current Air Quality Dashboard · Pollution Driver Analysis · Interactive India AQI Map · AQI Alerts & Warnings · Prediction Reports · AI Air Quality Assistant")
    st.subheader("Live Data Capabilities")
    st.write("Live location can locate the nearest OpenAQ monitoring station and show its reported measurements. Live AQI Prediction sends compatible station values to the existing trained model, using clearly labelled dataset-median fallbacks only where the model needs unavailable inputs. AQI Trends shows only retrieved station history, while AQI Explanation labels analytical/model indicators without claiming causation. Manual sidebar prediction remains available whenever live data is unavailable.")
    st.caption("The OpenAQ API key is read only from Streamlit Secrets and is never shown in the application or stored in source code.")
    st.subheader("Disclaimer")
    st.caption("This application is developed as an academic machine-learning project for air-quality analysis and prediction. Predictions are estimates generated by the trained model and are not a substitute for official air-quality monitoring or professional health advice.")

df=load_data()
if df.empty: st.error("Dataset missing or empty. Place the CSV in `data/` (or beside app.py)."); st.stop()
state_defaults(df); page=input_sidebar(df); p=current()
if page==PAGES[0]: dashboard(df,p)
elif page==PAGES[1]: current_page(p)
elif page==PAGES[2]: drivers(df)
elif page==PAGES[3]: map_page(df)
elif page==PAGES[4]: alerts(p)
elif page==PAGES[5]: reports(p)
elif page==PAGES[6]: assistant_page(p)
elif page==PAGES[7]: about(df)
elif page==PAGES[8]: live_air_quality_page()
elif page==PAGES[9]: live_prediction_page(df)
elif page==PAGES[10]: aqi_trends_page()
else: aqi_explanation_page(df)
