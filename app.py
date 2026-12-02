import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from pathlib import Path

st.set_page_config(
    page_title="1D CNN Signal Parameter Estimator",
    page_icon="〰️",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "sine_cnn_model.keras"
N_POINTS = 101
TRAIN_TIME_START = 0.0
TRAIN_TIME_END = 10.0
TRAIN_DURATION = TRAIN_TIME_END - TRAIN_TIME_START
TARGET_TIME = np.linspace(TRAIN_TIME_START, TRAIN_TIME_END, N_POINTS)

st.title("1D CNN Signal Parameter Estimator")
st.write(
    "Upload a CSV containing only time (t) and signal (y) measurements. "
    "The trained 1D CNN predicts amplitude (a) and angular frequency (ω). "
    "You do not need to provide either parameter. No FFT is used."
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

model = load_model()
if model is None:
    st.error(
        "Model file not found. Place your trained 'sine_cnn_model.keras' "
        "in the same folder as app.py."
    )
    st.stop()

st.subheader("Upload your signal")
st.caption(
    "CSV format: two columns, t and y. The current model was trained on "
    "signals spanning 0–10 seconds with 101 samples (0.1-second spacing)."
)
uploaded = st.file_uploader("Upload CSV file", type=["csv"])

with st.expander("Example CSV format"):
    st.code("t,y\n0.0,0.00\n0.1,0.45\n0.2,0.89\n0.3,1.28", language="csv")

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        lower = {str(c).strip().lower(): c for c in df.columns}

        if "t" in lower and "y" in lower:
            t = pd.to_numeric(df[lower["t"]], errors="coerce").to_numpy()
            y = pd.to_numeric(df[lower["y"]], errors="coerce").to_numpy()
        elif df.shape[1] >= 2:
            t = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
            y = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()
        else:
            raise ValueError("CSV must contain two columns: time and signal.")

        valid = np.isfinite(t) & np.isfinite(y)
        t, y = t[valid], y[valid]

        if len(t) < 30:
            raise ValueError("Please provide at least 30 valid time-signal rows.")

        order = np.argsort(t)
        t, y = t[order], y[order]
        t_unique, unique_idx = np.unique(t, return_index=True)
        t, y = t_unique, y[unique_idx]

        if len(t) < 30 or t[-1] <= t[0]:
            raise ValueError("Time values must contain at least 30 distinct points.")

        duration = float(t[-1] - t[0])
        if not np.isclose(duration, TRAIN_DURATION, atol=0.15):
            raise ValueError(
                f"This model expects a 10-second signal. Your uploaded signal "
                f"spans {duration:.3f} seconds. Please use data covering 0–10 seconds."
            )

        # Resample to the same 101-point time grid used during model training.
        t_relative = t - t[0]
        y_resampled = np.interp(TARGET_TIME, t_relative, y).astype(np.float32)

        st.subheader("Uploaded signal")
        st.write(f"Valid data points: {len(t)} | Duration: {duration:.3f} seconds")

        fig_input, ax_input = plt.subplots(figsize=(11, 3.5))
        ax_input.plot(t_relative, y, label="Uploaded y vs t", linewidth=1.4)
        ax_input.set_xlabel("Time (seconds)")
        ax_input.set_ylabel("y")
        ax_input.grid(True, alpha=0.3)
        ax_input.legend()
        st.pyplot(fig_input)
        plt.close(fig_input)

        if st.button("Predict amplitude and frequency", type="primary"):
            model_input = y_resampled.reshape(1, N_POINTS, 1)
            normalized = model.predict(model_input, verbose=0)[0]

            # The Colab training notebook normalized both labels by dividing by 10.
            predicted_a = float(normalized[0] * 10.0)
            predicted_w = float(normalized[1] * 10.0)

            # Estimate phase in the time domain for waveform reconstruction.
            # Fit c1*sin(wt) + c2*cos(wt) + offset to the uploaded samples.
            # This does not use FFT and does not change the CNN's a/w predictions.
            design = np.column_stack([
                np.sin(predicted_w * t_relative),
                np.cos(predicted_w * t_relative),
                np.ones_like(t_relative)
            ])
            coeff, *_ = np.linalg.lstsq(design, y, rcond=None)
            phase_est = float(np.arctan2(coeff[1], coeff[0]))

            predicted_curve = predicted_a * np.sin(
                predicted_w * TARGET_TIME + phase_est
            )

            st.subheader("CNN predictions")
            col1, col2 = st.columns(2)
            col1.metric("Predicted amplitude (a)", f"{predicted_a:.4f}")
            col2.metric("Predicted angular frequency (ω)", f"{predicted_w:.4f} rad/s")

            st.subheader("Uploaded signal vs reconstructed prediction")
            fig, ax = plt.subplots(figsize=(11, 4.5))
            ax.plot(t_relative, y, label="Uploaded signal", linewidth=1.5)
            ax.plot(TARGET_TIME, predicted_curve, "--",
                    label="CNN reconstructed signal", linewidth=2)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("y")
            ax.set_title("Actual input y vs t and CNN-predicted y vs t")
            ax.grid(True, alpha=0.3)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "The CNN predicts only amplitude and angular frequency from the "
                "uploaded y samples. Phase is estimated separately by a time-domain "
                "least-squares fit only to draw the reconstructed waveform. No FFT is used."
            )

    except Exception as e:
        st.error(f"Could not process the uploaded file: {e}")
else:
    st.info("Upload your professor's CSV file to begin. No a or ω input is required.")
