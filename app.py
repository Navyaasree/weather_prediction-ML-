import requests
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load models
temp_model = pickle.load(open("weather_model.pkl", "rb"))
rain_model = pickle.load(open("rain_model.pkl", "rb"))

# Page config
st.set_page_config(page_title="Weather ML App", layout="centered")

# Title
st.title("🌦️ AI Weather Prediction System")
st.markdown("### Predict Temperature & Rainfall using Machine Learning")

# Sidebar Inputs
st.sidebar.header("Input Parameters")

precipitation = st.sidebar.slider("Precipitation", 0.0, 50.0, 0.0)
temp_min = st.sidebar.slider("Minimum Temp (°C)", -10.0, 40.0, 10.0)
wind = st.sidebar.slider("Wind Speed", 0.0, 20.0, 3.0)

# Button
if st.sidebar.button("Predict Weather"):

    features = np.array([[precipitation, temp_min, wind]])

    # Predictions
    temp_prediction = temp_model.predict(features)[0]
    rain_prediction = rain_model.predict(features)[0]

    # 🌡️ KPI Cards
    col1, col2 = st.columns(2)

    with col1:
        st.metric("🌡️ Temperature", f"{round(temp_prediction,2)} °C")

    with col2:
        rain_text = "🌧️ Rain" if rain_prediction == 1 else "☀️ No Rain"
        st.metric("Rain Prediction", rain_text)

    # 🌤️ Weather Condition
    if temp_prediction > 30:
        st.warning("🔥 Hot Weather")
    elif temp_prediction < 10:
        st.info("❄️ Cold Weather")
    else:
        st.success("🌤️ Moderate Weather")

    # 📊 Feature Analysis (Smaller Chart)
    st.subheader("📊 Input Features")

    data = pd.DataFrame({
        "Feature": ["Precipitation", "Min Temp", "Wind"],
        "Values": [precipitation, temp_min, wind]
    })

    st.bar_chart(data.set_index("Feature"), height=250)

    # 📈 Prediction Graph (Smaller)
    st.subheader("📈 Prediction")

    fig, ax = plt.subplots(figsize=(4,3))  # smaller size
    ax.bar(["Temp"], [temp_prediction])
    ax.set_ylabel("°C")

    st.pyplot(fig)

    # 💡 Smart Suggestion
    st.subheader("💡 Smart Suggestion")

    if rain_prediction == 1:
        st.info("🌂 Carry an umbrella!")
    elif temp_prediction > 30:
        st.warning("🥵 Stay hydrated!")
    else:
        st.success("👍 Weather looks good!")