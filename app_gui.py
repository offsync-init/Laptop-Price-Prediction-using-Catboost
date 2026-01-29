import tkinter as tk
from tkinter import ttk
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
# App Window
# ----------------------
root = tk.Tk()
root.title("Laptop Price Predictor")
root.geometry("520x680")
root.resizable(False, False)

# ----------------------
# Variables
# ----------------------
brand_var = tk.StringVar(value=brands[0])
processor_var = tk.StringVar(value=processors[0])
cpu_var = tk.StringVar(value=CPU[0])
ram_type_var = tk.StringVar(value=Ram_types[0])
rom_type_var = tk.StringVar(value=Rom_type[0])
gpu_var = tk.StringVar(value=GPU[0])

ram_var = tk.IntVar(value=8)
rom_var = tk.IntVar(value=512)
warranty_var = tk.IntVar(value=1)
hype_var = tk.IntVar(value=50)

# ----------------------
# Prediction Function
# ----------------------
def predict_price():
    try:
        features = {
            "brand": brand_var.get(),
            "spec_rating": hype_var.get(),
            "processor": processor_var.get(),
            "CPU": cpu_var.get(),
            "Ram": ram_var.get(),
            "Ram_type": ram_type_var.get(),
            "ROM": rom_var.get(),
            "ROM_type": rom_type_var.get(),
            "GPU": gpu_var.get(),
            "warranty": warranty_var.get()
        }

        input_df = pd.DataFrame([features])

        # DEBUG (uncomment if needed)
        # print(input_df)

        price = model.predict(input_df)[0]

        lower = price - mae
        upper = price + mae

        result_label.config(
            text=(
                f"Predicted Price: NPR {price:,.0f}\n"
                f"Range: NPR {lower:,.0f} – {upper:,.0f}\n"
                f"(±{mae:,.0f})"
            ),
            foreground="green"
        )

    except Exception as e:
        result_label.config(
            text=f"ERROR:\n{str(e)}",
            foreground="red"
        )

# ----------------------
# UI Layout
# ----------------------
title = ttk.Label(root, text="Laptop Price Prediction", font=("Arial", 16, "bold"))
title.pack(pady=15)

frame = ttk.Frame(root, padding=15)
frame.pack(fill="both", expand=True)

def dropdown(label, var, values):
    ttk.Label(frame, text=label).pack(anchor="w")
    ttk.Combobox(frame, textvariable=var, values=values, state="readonly")\
        .pack(fill="x", pady=5)

def spinbox(label, var, frm, to):
    ttk.Label(frame, text=label).pack(anchor="w")
    tk.Spinbox(frame, from_=frm, to=to, textvariable=var)\
        .pack(fill="x", pady=5)

dropdown("Brand", brand_var, brands)
dropdown("Processor", processor_var, processors)
dropdown("CPU", cpu_var, CPU)

spinbox("RAM (GB)", ram_var, 2, 128)
dropdown("RAM Type", ram_type_var, Ram_types)

spinbox("Storage (GB)", rom_var, 128, 4096)
dropdown("Storage Type", rom_type_var, Rom_type)

dropdown("GPU", gpu_var, GPU)
spinbox("Warranty (years)", warranty_var, 0, 5)
spinbox("Spec / Market Rating", hype_var, 0, 100)

ttk.Button(frame, text="Predict Price", command=predict_price).pack(pady=20)

result_label = ttk.Label(
    frame,
    text="",
    font=("Arial", 12),
    justify="center"
)
result_label.pack(pady=10)

root.mainloop()
