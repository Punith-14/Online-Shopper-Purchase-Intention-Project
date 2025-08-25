import streamlit as st
import pandas as pd
import pickle

# --- Page Configuration ---
st.set_page_config(
    page_title="Purchase Intention Predictor",
    page_icon="🛒",
    layout="wide"
)

# --- Load Model, Scaler, and Columns ---


@st.cache_resource
def load_artifacts():
    with open('purchase_model.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    with open('scaler.pkl', 'rb') as f_scaler:
        scaler = pickle.load(f_scaler)
    with open('model_columns.pkl', 'rb') as f_cols:
        model_columns = pickle.load(f_cols)
    with open('numerical_cols.pkl', 'rb') as f_num_cols:
        numerical_cols = pickle.load(f_num_cols)
    return model, scaler, model_columns, numerical_cols


model, scaler, model_columns, numerical_cols = load_artifacts()

# --- App Title and Description ---
st.title("🛒 Online Shopper Purchase Intention Predictor")
st.markdown(
    "Enter the user's browsing session data to predict if they will make a purchase.")
st.markdown("---")

# --- User Input ---
st.sidebar.header("Session Information")

# Create columns for a cleaner layout
col1, col2, col3 = st.columns(3)

# Dictionary to hold user inputs
input_data = {}

with col1:
    st.subheader("Page Type Metrics")
    input_data['Administrative'] = st.number_input(
        "Administrative Pages Visited", min_value=0, value=2)
    input_data['Administrative_Duration'] = st.number_input(
        "Time on Administrative Pages (sec)", min_value=0.0, value=60.0, format="%.2f")
    input_data['Informational'] = st.number_input(
        "Informational Pages Visited", min_value=0, value=1)
    input_data['Informational_Duration'] = st.number_input(
        "Time on Informational Pages (sec)", min_value=0.0, value=20.0, format="%.2f")
    input_data['ProductRelated'] = st.number_input(
        "Product Pages Visited", min_value=0, value=25)
    input_data['ProductRelated_Duration'] = st.number_input(
        "Time on Product Pages (sec)", min_value=0.0, value=1000.0, format="%.2f")

with col2:
    st.subheader("Website Engagement Metrics")
    input_data['BounceRates'] = st.slider("Bounce Rate", 0.0, 0.2, 0.01)
    input_data['ExitRates'] = st.slider("Exit Rate", 0.0, 0.2, 0.02)
    input_data['PageValues'] = st.number_input(
        "Page Value", min_value=0.0, value=15.0, format="%.2f")
    input_data['SpecialDay'] = st.slider(
        "Closeness to Special Day", 0.0, 1.0, 0.0)

with col3:
    st.subheader("Visitor & Session Info")
    month = st.selectbox(
        "Month", ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    visitor_type = st.selectbox(
        "Visitor Type", ['Returning_Visitor', 'New_Visitor', 'Other'])
    input_data['Weekend'] = st.checkbox("Was it a Weekend?", value=True)


# --- Prediction Logic ---
if st.button("Predict Purchase Intention", type="primary"):

    # 1. Create a DataFrame for the input, initialized with zeros
    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0

    # 2. Populate the numerical and boolean features
    for key, value in input_data.items():
        input_df.loc[0, key] = value

    # 3. One-hot encode the categorical features
    if f"Month_{month}" in model_columns:
        input_df.loc[0, f"Month_{month}"] = 1
    if f"VisitorType_{visitor_type}" in model_columns:
        input_df.loc[0, f"VisitorType_{visitor_type}"] = 1

    # 4. Scale the numerical features using the loaded scaler
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # 5. Make a prediction
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0]

    # --- Display the result ---
    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("### Prediction: HIGH likelihood of Purchase ✅")
        st.write(f"Confidence: **{prediction_proba[1]*100:.2f}%**")
    else:
        st.error("### Prediction: LOW likelihood of Purchase ❌")
        st.write(f"Confidence: **{prediction_proba[0]*100:.2f}%**")

st.markdown("---")
st.info("This tool is for informational and educational purposes only")
