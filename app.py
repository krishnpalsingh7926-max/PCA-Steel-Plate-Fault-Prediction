from pathlib import Path
from datetime import datetime
import streamlit as st
import pandas as pd
import joblib

# Keep app.py, model bundle, and dataset in the same project folder.
BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "steel_fault_bundle.pkl"
DATASET_PATH = BASE_DIR / "steel_plates_faults_original_dataset.csv"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"
MAX_HISTORY = 20

st.set_page_config(page_title="Steel Fault Prediction", layout="wide")
st.title("Steel Plate Fault Prediction")
st.write("The trained model and original dataset load automatically when the app starts.")

# -------------------- Load trained model --------------------
@st.cache_resource
def load_bundle(path):
    return joblib.load(path)

try:
    bundle = load_bundle(BUNDLE_PATH)
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    default_values = bundle["default_values"]
except FileNotFoundError:
    st.error(
        f"Model file not found: {BUNDLE_PATH.name}. "
        "Place steel_fault_bundle.pkl in the same folder as app.py."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not load the model bundle: {exc}")
    st.stop()

# -------------------- Automatically load dataset --------------------
@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)

try:
    df = load_dataset(DATASET_PATH)
except FileNotFoundError:
    st.error(
        f"Dataset not found: {DATASET_PATH.name}. "
        "Place steel_plates_faults_original_dataset.csv in the same folder as app.py."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

missing_features = [name for name in feature_names if name not in df.columns]
if missing_features:
    st.error(f"Dataset is missing model features: {missing_features}")
    st.stop()

if len(df.columns) < 7:
    st.error("The dataset does not contain the expected seven target columns.")
    st.stop()

target_columns = list(df.columns[-7:])

# -------------------- Persistent prediction history --------------------
def read_history():
    if HISTORY_PATH.exists():
        try:
            history_df = pd.read_csv(HISTORY_PATH)
            return history_df.tail(MAX_HISTORY)
        except Exception:
            st.warning("The saved history file could not be read. A new history will be started.")
    return pd.DataFrame()

def save_history(record):
    old_history = read_history()
    new_history = pd.concat([old_history, pd.DataFrame([record])], ignore_index=True)
    new_history = new_history.tail(MAX_HISTORY)
    new_history.to_csv(HISTORY_PATH, index=False)
    return new_history

def add_prediction_to_history(prediction, source, input_values, actual_fault=None):
    record = {
        "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source": source,
        "Actual Fault": actual_fault if actual_fault is not None else "",
        "Predicted Fault": str(prediction),
    }
    for feature in feature_names:
        record[feature] = input_values[feature]
    save_history(record)

# -------------------- Automatic row navigation state --------------------
if "row_idx" not in st.session_state:
    st.session_state.row_idx = 0

def apply_row_to_inputs(idx):
    idx = max(0, min(idx, len(df) - 1))
    st.session_state.row_idx = idx
    row_series = df[feature_names].iloc[idx]
    for feature in feature_names:
        st.session_state[f"manual_{feature}"] = float(row_series[feature])

# Initialize input keys once with row 0 values
for feature in feature_names:
    key = f"manual_{feature}"
    if key not in st.session_state:
        if len(df) > 0:
            st.session_state[key] = float(df[feature_names].iloc[0][feature])
        else:
            st.session_state[key] = float(default_values[feature])

# -------------------- Dataset verification --------------------
st.subheader("Automatic Dataset Loading")
st.success("Dataset loaded automatically.")
st.write(f"**Dataset rows:** {len(df)}  |  **Total columns:** {len(df.columns)}")
st.write(f"**Model input features:** {len(feature_names)}")

st.subheader("Dataset Verification")

if st.button("Test First Dataset Row"):
    idx = 0
    apply_row_to_inputs(idx)
    row = df[feature_names].iloc[[idx]]
    actual = df[target_columns].iloc[idx].idxmax()
    predicted = model.predict(row)[0]

    st.write(f"Actual Fault: **{actual}**")
    st.write(f"Predicted Fault: **{predicted}**")
    if predicted == actual:
        st.success("MATCH: Prediction matches the actual label.")
    else:
        st.error("MISMATCH: Prediction does not match the actual label.")

    add_prediction_to_history(
        predicted, "First dataset row", row.iloc[0].to_dict(), actual
    )

st.subheader("Second Dataset Row Verification")

# Keep the existing Z_Scratch example row index (158), with a safety check.
if len(df) > 158:
    if st.button("Test Z_Scratch Row"):
        idx = 158
        apply_row_to_inputs(idx)
        row = df[feature_names].iloc[[idx]]
        actual = df[target_columns].iloc[idx].idxmax()
        predicted = model.predict(row)[0]

        st.write(f"Actual Fault: **{actual}**")
        st.write(f"Predicted Fault: **{predicted}**")
        if predicted == actual:
            st.success("MATCH: Prediction matches the actual label.")
        else:
            st.error("MISMATCH: Prediction does not match the actual label.")

        add_prediction_to_history(
            predicted, "Z_Scratch dataset row (index 158)", row.iloc[0].to_dict(), actual
        )
else:
    st.info("The dataset has fewer than 159 rows, so the saved Z_Scratch example row is unavailable.")

# -------------------- Automatic Next / Back row loader --------------------
st.divider()
st.subheader("Automatic Dataset Row Loader (Next / Back)")

if len(df) > 0:
    nav_col1, nav_col2, nav_col3 = st.columns([1, 1, 2])
    with nav_col1:
        if st.button("Back (Previous Row)", disabled=(st.session_state.row_idx <= 0)):
            apply_row_to_inputs(st.session_state.row_idx - 1)
            st.rerun()
    with nav_col2:
        if st.button("Next (Next Row)", disabled=(st.session_state.row_idx >= len(df) - 1)):
            apply_row_to_inputs(st.session_state.row_idx + 1)
            st.rerun()
    with nav_col3:
        current_actual = df[target_columns].iloc[st.session_state.row_idx].idxmax()
        st.info(
            f"Loaded Row Index: **{st.session_state.row_idx}** / {len(df) - 1}  |  "
            f"Actual Fault: **{current_actual}**"
        )

# -------------------- Manual / Auto-filled prediction --------------------
st.divider()
st.subheader("Prediction Form (Auto-Filled from Dataset or Manual)")
st.write("Use Next/Back above to auto-fill all feature values from the dataset, or edit manually, then click Predict Fault.")

inputs = {}
with st.form("prediction_form"):
    columns = st.columns(2)
    for i, feature in enumerate(feature_names):
        with columns[i % 2]:
            inputs[feature] = st.number_input(
                feature,
                key=f"manual_{feature}"
            )
    submitted = st.form_submit_button("Predict Fault")

if submitted:
    input_data = pd.DataFrame([inputs], columns=feature_names)
    prediction = model.predict(input_data)[0]
    actual_label = (
        df[target_columns].iloc[st.session_state.row_idx].idxmax()
        if len(df) > 0 else None
    )
    st.success(f"Predicted Fault: **{prediction}**")
    add_prediction_to_history(
        prediction,
        f"Dataset row {st.session_state.row_idx} (Next/Back)",
        inputs,
        actual_label
    )

# -------------------- Show last 20 predictions --------------------
st.divider()
st.subheader("Prediction History")
history_df = read_history()

if not history_df.empty:
    st.caption(f"Showing the latest {len(history_df)} predictions. The history is saved in prediction_history.csv.")
    st.dataframe(history_df, use_container_width=True, hide_index=True)
    csv_data = history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Prediction History (CSV)",
        data=csv_data,
        file_name="prediction_history.csv",
        mime="text/csv"
    )
else:
    st.info("No predictions yet. Run a dataset test or make a manual prediction to create history.")