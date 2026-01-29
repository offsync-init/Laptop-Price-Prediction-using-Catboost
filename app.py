# app.py
import streamlit as st
import pandas as pd
import joblib

from hardware_details import (
    GPU,
    Ram_types,
    brands,
    CPU,
    processors,
    Rom_type
)

# ----------------------
# Load model + MAE
# ----------------------
bundle = joblib.load("model/Laptop_price_pred.joblib")
model = bundle["model"]
mae = bundle["mae"]

# ----------------------
# App Configuration
# ----------------------
st.set_page_config(
    page_title="Laptop Price Predictor",
    layout="wide"
)

st.title("💻 Laptop Price Prediction System")
st.markdown(
    "Predict laptop price and view an estimated range using **Mean Absolute Error (MAE)**."
)

# ----------------------
# Sidebar Inputs
# ----------------------
st.sidebar.header("Laptop Specifications")

brand = st.sidebar.selectbox("Brand", brands)

processor = st.sidebar.selectbox("Processor", processors)

cpu_name = st.sidebar.selectbox("CPU", CPU)

cpu_cores = st.sidebar.number_input(
    "CPU Cores", min_value=1, max_value=16, value=4
)

ram = st.sidebar.number_input(
    "RAM (GB)", min_value=2, max_value=128, value=8
)

ram_type = st.sidebar.selectbox("RAM Type", Ram_types)

rom = st.sidebar.number_input(
    "Storage (GB)", min_value=128, max_value=4096, value=512
)

rom_type_selected = st.sidebar.selectbox(
    "Storage Type", Rom_type
)

gpu = st.sidebar.selectbox("GPU", GPU)

warranty = st.sidebar.number_input(
    "Warranty (years)", min_value=0, max_value=5, value=1
)

market_hype = st.sidebar.number_input(
    "Spec / Market Rating", min_value=0, max_value=100, value=50
)

# ----------------------
# Prediction Button
# ----------------------
if st.sidebar.button("Predict Price"):
    # Feature dictionary (must match training columns)
    features = {
        "brand": brand,
        "spec_rating": market_hype,
        "processor": processor,
        "CPU": cpu_name,
        "Ram": ram,
        "Ram_type": ram_type,
        "ROM": rom,
        "ROM_type": rom_type_selected,
        "GPU": gpu,
        "warranty": warranty
    }

    input_df = pd.DataFrame([features])

    # Prediction
    predicted_price = model.predict(input_df)[0]

    lower_bound = predicted_price - mae
    upper_bound = predicted_price + mae

    # ----------------------
    # Output
    # ----------------------
    st.success(f"💰 Predicted Price: NPR {predicted_price:,.0f}")

    st.info(
        f"📊 Your desired laptop is ranged from "
        f"**NPR {lower_bound:,.0f}** to **NPR {upper_bound:,.0f}** "
        f"(±{mae:,.0f}, ~68% confidence)"
    )

    with st.expander("🔍 View Model Input"):
        st.dataframe(input_df, use_container_width=True)
