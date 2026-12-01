
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------
# 1. Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="Smart Public Transport Demand Prediction",
    page_icon="🚌",
    layout="wide"
)

st.title("🚌 Smart Public Transport Demand Prediction")
st.write(
    "A Machine Learning application to predict public transport "
    "passenger demand."
)

# ---------------------------------
# 2. Generate Sample Dataset
# ---------------------------------
@st.cache_data
def generate_data():

    np.random.seed(42)
    n = 2000

    data = pd.DataFrame({
        "Day": np.random.randint(0, 7, n),
        "Hour": np.random.randint(5, 24, n),
        "Temperature": np.random.randint(10, 42, n),
        "Weather": np.random.randint(0, 3, n),
        "Holiday": np.random.randint(0, 2, n),
        "Previous_Demand": np.random.randint(50, 500, n)
    })

    # Morning and evening peak hours
    morning_peak = np.exp(-((data["Hour"] - 8) / 2.5) ** 2)
    evening_peak = np.exp(-((data["Hour"] - 18) / 3) ** 2)

    weekend_factor = np.where(data["Day"] >= 5, -50, 0)
    holiday_factor = data["Holiday"] * -100
    weather_factor = data["Weather"] * -25

    demand = (
        100
        + 170 * morning_peak
        + 200 * evening_peak
        + 0.30 * data["Previous_Demand"]
        + weekend_factor
        + holiday_factor
        + weather_factor
        + np.random.normal(0, 25, n)
    )

    data["Passenger_Demand"] = np.maximum(
        demand, 10
    ).astype(int)

    return data


df = generate_data()

# ---------------------------------
# 3. Prepare Machine Learning Data
# ---------------------------------
features = [
    "Day",
    "Hour",
    "Temperature",
    "Weather",
    "Holiday",
    "Previous_Demand"
]

X = df[features]
y = df["Passenger_Demand"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# ---------------------------------
# 4. Train Random Forest Model
# ---------------------------------
@st.cache_resource
def train_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        max_depth=12
    )

    model.fit(X_train, y_train)
    return model


model = train_model(X_train, y_train)

# ---------------------------------
# 5. Model Evaluation
# ---------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

col1, col2 = st.columns(2)

col1.metric("Mean Absolute Error", f"{mae:.2f} passengers")
col2.metric("Model R² Score", f"{r2:.2f}")

# ---------------------------------
# 6. User Input Section
# ---------------------------------
st.subheader("Enter Transport Details")

col1, col2 = st.columns(2)

with col1:

    day = st.selectbox(
        "Select Day",
        options=list(range(7)),
        format_func=lambda x: [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ][x]
    )

    hour = st.slider(
        "Select Travel Hour",
        5, 23, 8
    )

    temperature = st.slider(
        "Temperature (°C)",
        10, 45, 28
    )

with col2:

    weather_name = st.selectbox(
        "Weather Condition",
        ["Sunny", "Cloudy", "Rainy"]
    )

    holiday = st.selectbox(
        "Is it a Holiday?",
        ["No", "Yes"]
    )

    previous_demand = st.number_input(
        "Previous Passenger Demand",
        min_value=0,
        max_value=2000,
        value=200
    )

weather_mapping = {
    "Sunny": 0,
    "Cloudy": 1,
    "Rainy": 2
}

# ---------------------------------
# 7. Predict Passenger Demand
# ---------------------------------
if st.button("Predict Passenger Demand"):

    input_data = pd.DataFrame([{
        "Day": day,
        "Hour": hour,
        "Temperature": temperature,
        "Weather": weather_mapping[weather_name],
        "Holiday": 1 if holiday == "Yes" else 0,
        "Previous_Demand": previous_demand
    }])

    prediction = model.predict(input_data)[0]
    prediction = max(0, round(prediction))

    st.success(
        f"Predicted Passenger Demand: {prediction} passengers"
    )

    if prediction >= 350:
        st.warning(
            "High demand! Consider increasing the number of buses."
        )

    elif prediction >= 200:
        st.info(
            "Moderate demand. Maintain regular bus services."
        )

    else:
        st.info(
            "Low demand. Regular or reduced services may be sufficient."
        )

# ---------------------------------
# 8. Passenger Demand Graph
# ---------------------------------
st.subheader("Passenger Demand Analysis")

hourly_demand = df.groupby("Hour")[
    "Passenger_Demand"
].mean()

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    hourly_demand.index,
    hourly_demand.values,
    marker="o"
)

ax.set_title("Average Passenger Demand by Hour")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Average Passengers")
ax.grid(True)

st.pyplot(fig)

# ---------------------------------
# 9. Feature Importance
# ---------------------------------
st.subheader("Machine Learning Feature Importance")

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

st.bar_chart(
    importance.set_index("Feature")
)

# ---------------------------------
# 10. Display Dataset
# ---------------------------------
st.subheader("Sample Transport Dataset")

st.dataframe(df.head(20), use_container_width=True)

st.write("Total Records:", len(df))

st.success("Smart Public Transport Demand Prediction System is Running!")
