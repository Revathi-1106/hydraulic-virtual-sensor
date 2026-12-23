import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from src.predict import predict_pressure, predict_batch


# Page configuration
st.set_page_config(
    page_title="Hydraulic Virtual Sensor",
    page_icon="⚙️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

st.title("Hydraulic Virtual Sensor")

st.caption(
    "Machine learning-based hydraulic pressure estimation"
)


# Sidebar
with st.sidebar:

    st.header("Model Information")

    st.write("Algorithm: Random Forest Regressor")
    st.write("Decision Trees: 200")
    st.write("Maximum Depth: 10")
    st.write("Input Features: 4")
    st.write("Training Cycles: 1764")

    st.divider()

    st.subheader("Exploratory Evaluation")

    st.metric("MAE", "0.232 bar")
    st.metric("RMSE", "0.270 bar")
    st.metric("R² Score", "0.354")

    st.caption(
        "Results obtained after retraining. "
        "Independent validation is still required."
    )

    st.divider()

    st.info(
        "Research prototype. Not intended for "
        "industrial safety or automatic control."
    )


# Dashboard tabs
manual_tab, batch_tab, monitoring_tab = st.tabs([
    "Manual Prediction",
    "Batch Prediction",
    "Sensor Monitoring"
])


# =====================================================
# TAB 1: MANUAL PREDICTION
# =====================================================

with manual_tab:

    st.header("Sensor Inputs")

    st.write(
        "Enter average sensor readings for one operating cycle."
    )

    with st.form("sensor_form"):

        col1, col2 = st.columns(2)

        with col1:

            temperature = st.number_input(
                "Temperature (°C)",
                value=None,
                placeholder="Enter temperature"
            )

            vibration = st.number_input(
                "Vibration (mm/s)",
                value=None,
                format="%.3f",
                placeholder="Enter vibration"
            )

        with col2:

            flow = st.number_input(
                "Flow Rate (L/min)",
                value=None,
                placeholder="Enter flow rate"
            )

            power = st.number_input(
                "Motor Power (W)",
                value=None,
                placeholder="Enter motor power"
            )

        submitted = st.form_submit_button(
            "Predict Pressure"
        )

    if submitted:

        if None in [temperature, vibration, flow, power]:

            st.error("Please enter all sensor readings.")

        else:

            try:

                prediction, warnings = predict_pressure(
                    temperature,
                    vibration,
                    flow,
                    power
                )

                st.metric(
                    "Estimated Hydraulic Pressure",
                    f"{prediction:.3f} bar"
                )

                if warnings:

                    st.warning(
                        "Prediction reliability not established.\n\n"
                        + "\n".join(
                            "- " + w for w in warnings
                        )
                    )

                else:

                    st.success(
                        "All inputs are within observed training ranges."
                    )

            except ValueError as error:

                st.error(str(error))


# =====================================================
# TAB 2: BATCH PREDICTION
# =====================================================

with batch_tab:

    st.header("Batch Pressure Prediction")

    st.write(
        "Upload a CSV containing Temperature, "
        "Vibration, Flow and Power columns."
    )

    uploaded_file = st.file_uploader(
        "Upload sensor dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(uploaded_file)

            st.subheader("Input Dataset")

            st.dataframe(
                uploaded_data.head(10)
            )

            results = predict_batch(uploaded_data)

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Operating Cycles",
                len(results)
            )

            col2.metric(
                "Average Estimated Pressure",
                f"{results['Predicted_Pressure'].mean():.3f} bar"
            )

            col3.metric(
                "Outside Training Range",
                int(
                    (
                        results["Range_Status"]
                        == "Outside training range"
                    ).sum()
                )
            )

            st.subheader("Prediction Results")

            st.dataframe(results)

            st.subheader("Estimated Pressure by Record")

            # Improved graph scaling
            with plt.style.context("dark_background"):

                fig, ax = plt.subplots(figsize=(12, 4))

                ax.plot(
                    results.index,
                    results["Predicted_Pressure"],
                    color="deepskyblue",
                    marker="o",
                    markersize=4,
                    linewidth=1.5
                )

                ax.set_xlabel("Record Index")
                ax.set_ylabel("Predicted Pressure (bar)")

                ax.ticklabel_format(
                    axis="y",
                    style="plain",
                    useOffset=False
                )

                ax.grid(alpha=0.2)

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

            st.caption(
                "Pressure axis is automatically scaled "
                "to show variations clearly."
            )

            st.download_button(
                label="Download Predictions",
                data=results.to_csv(index=False),
                file_name="pressure_predictions.csv",
                mime="text/csv"
            )

        except (ValueError, pd.errors.ParserError) as error:

            st.error(str(error))


# =====================================================
# TAB 3: SIMULATED SENSOR MONITORING
# =====================================================

with monitoring_tab:

    st.header("Simulated Sensor Monitoring")

    st.info(
        "Recorded sensor data replay — not live hardware data."
    )

    data_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "sensor_features.csv"
    )

    if not data_path.exists():

        st.error("Sensor dataset could not be found.")

    else:

        try:

            sensor_data = pd.read_csv(data_path)

            # Previously evaluated test cycles
            replay_data = sensor_data.iloc[1764:].copy()

            replay_data = predict_batch(replay_data)

            cycle = st.slider(
                "Select Operating Cycle",
                min_value=0,
                max_value=len(replay_data) - 1,
                value=min(100, len(replay_data) - 1)
            )

            current = replay_data.iloc[cycle]

            st.caption(
                f"Dataset cycle index: {replay_data.index[cycle]}"
            )

            # Sensor readings
            st.subheader("Recorded Sensor Readings")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Temperature",
                f"{current['Temperature']:.2f} °C"
            )

            col2.metric(
                "Vibration",
                f"{current['Vibration']:.3f} mm/s"
            )

            col3.metric(
                "Flow Rate",
                f"{current['Flow']:.3f} L/min"
            )

            col4.metric(
                "Motor Power",
                f"{current['Power']:.2f} W"
            )

            st.divider()

            # Pressure readings
            st.subheader("Pressure Monitoring")

            col5, col6, col7 = st.columns(3)

            col5.metric(
                "Actual Pressure",
                f"{current['Pressure']:.3f} bar"
            )

            col6.metric(
                "Virtual Sensor",
                f"{current['Predicted_Pressure']:.3f} bar"
            )

            error = abs(
                current["Pressure"]
                - current["Predicted_Pressure"]
            )

            col7.metric(
                "Absolute Error",
                f"{error:.3f} bar"
            )

            if current["Range_Status"] == "Outside training range":

                st.warning(
                    "Prediction reliability not established."
                )

            else:

                st.success(
                    "Inputs within observed training ranges."
                )

            # Historical pressure comparison
            st.subheader("Actual vs Estimated Pressure")

            history = replay_data.iloc[:cycle + 1]

            with plt.style.context("dark_background"):

                fig, ax = plt.subplots(figsize=(12, 4))

                ax.plot(
                    history.index,
                    history["Pressure"],
                    label="Actual Pressure",
                    color="deepskyblue",
                    marker=".",
                    markersize=3,
                    linewidth=1.5
                )

                ax.plot(
                    history.index,
                    history["Predicted_Pressure"],
                    label="Virtual Sensor",
                    color="orange",
                    linestyle="--",
                    marker=".",
                    markersize=3,
                    linewidth=1.5
                )

                ax.set_xlabel("Operating Cycle")
                ax.set_ylabel("Pressure (bar)")

                ax.ticklabel_format(
                    axis="y",
                    style="plain",
                    useOffset=False
                )

                ax.legend()
                ax.grid(alpha=0.2)

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

            st.caption(
                "Actual pressure is used only for comparison "
                "and is not an input to the model."
            )

        except (ValueError, KeyError) as error:

            st.error(str(error))