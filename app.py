import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import os

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Dry Bean Classifier",
    page_icon="🌱",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}

.stButton button {
    width:100%;
    height:50px;
    font-size:18px;
    font-weight:bold;
}

.feature-box {
    padding:10px;
    border-radius:10px;
    background-color:#f8f9fa;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# TITLE
# --------------------------------------------------
st.title("🌱 Dry Bean Classification System")

st.write("""
Predict the type of Dry Bean using machine learning.

Enter bean measurements below and click **Predict Bean Type**.
""")

# --------------------------------------------------
# LOAD MODEL FILES
# --------------------------------------------------
@st.cache_resource
def load_artifacts():

    model = joblib.load("bean_classifier_model.pkl")
    scaler = joblib.load("bean_scaler.pkl")
    label_encoder = joblib.load("bean_label_encoder.pkl")
    feature_info = joblib.load("bean_feature_info.pkl")

    return model, scaler, label_encoder, feature_info


model, scaler, label_encoder, feature_info = load_artifacts()

feature_columns = feature_info["columns"]
feature_min = feature_info["min"]
feature_max = feature_info["max"]
feature_mean = feature_info["mean"]

# --------------------------------------------------
# FEATURE DESCRIPTIONS
# --------------------------------------------------
feature_descriptions = {
    "Area": "Number of pixels inside the bean boundary",
    "Perimeter": "Length of the bean border",
    "MajorAxisLength": "Longest dimension of bean",
    "MinorAxisLength": "Shortest dimension of bean",
    "AspectRation": "Major axis divided by minor axis",
    "Eccentricity": "Ellipse eccentricity",
    "ConvexArea": "Area of convex hull",
    "EquivDiameter": "Diameter of equivalent circle",
    "Extent": "Area / Bounding Box Area",
    "Solidity": "Area / Convex Area",
    "roundness": "How circular the bean is",
    "Compactness": "Shape compactness",
    "ShapeFactor1": "Shape descriptor 1",
    "ShapeFactor2": "Shape descriptor 2",
    "ShapeFactor3": "Shape descriptor 3",
    "ShapeFactor4": "Shape descriptor 4",
}

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:

    st.header("ℹ Information")

    st.success("Model : Support Vector Machine")

    st.write("Classes:")
    st.write("""
    - BARBUNYA
    - BOMBAY
    - CALI
    - DERMASON
    - HOROZ
    - SEKER
    - SIRA
    """)

    if st.button("Reset to Mean Values"):

        for col in feature_columns:
            st.session_state[f"num_{col}"] = float(feature_mean[col])

        st.rerun()

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("Bean Measurements")

input_values = {}

col1, col2 = st.columns(2)

for i, col_name in enumerate(feature_columns):

    container = col1 if i % 2 == 0 else col2

    min_val = float(feature_min[col_name])
    max_val = float(feature_max[col_name])
    mean_val = float(feature_mean[col_name])

    with container:

        with st.expander(f"📌 {col_name}", expanded=False):

            st.info(feature_descriptions.get(col_name, "No Description"))

            st.write(
                f"""
                **Minimum Value:** {min_val:.4f}

                **Maximum Value:** {max_val:.4f}

                **Mean Value:** {mean_val:.4f}
                """
            )

            slider_val = st.slider(
                f"{col_name} Slider",
                min_value=min_val,
                max_value=max_val,
                value=mean_val,
                key=f"slider_{col_name}"
            )

            number_val = st.number_input(
                f"{col_name} Value",
                min_value=min_val,
                max_value=max_val,
                value=float(slider_val),
                format="%.4f",
                help=feature_descriptions.get(col_name, ""),
                key=f"num_{col_name}"
            )

            input_values[col_name] = number_val

# --------------------------------------------------
# PREDICT BUTTON
# --------------------------------------------------

st.write("")
st.write("")

if st.button("🔍 Predict Bean Type"):

    input_df = pd.DataFrame([input_values])

    input_df = input_df[feature_columns]

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)

    predicted_class = label_encoder.inverse_transform(prediction)[0]

    st.success(
        f"### 🌱 Predicted Bean Type : {predicted_class}"
    )

    # --------------------------------------------------
    # DISPLAY IMAGE
    # --------------------------------------------------

    image_path = f"images/{predicted_class}.jpg"

    if os.path.exists(image_path):

        image = Image.open(image_path)

        st.image(
            image,
            caption=f"{predicted_class} Bean",
            width=400
        )

    # --------------------------------------------------
    # CONFIDENCE SCORES
    # --------------------------------------------------

    if hasattr(model, "predict_proba"):

        st.subheader("Prediction Confidence")

        probs = model.predict_proba(scaled_input)[0]

        prob_df = pd.DataFrame({
            "Bean Type": label_encoder.classes_,
            "Confidence": probs
        })

        prob_df = prob_df.sort_values(
            by="Confidence",
            ascending=False
        )

        for _, row in prob_df.iterrows():

            bean = row["Bean Type"]
            conf = row["Confidence"]

            st.write(
                f"**{bean}** : {conf*100:.2f}%"
            )

            st.progress(float(conf))

        st.write("")

        display_df = prob_df.copy()

        display_df["Confidence"] = (
            display_df["Confidence"] * 100
        ).round(2)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Dry Bean Classification Project | Streamlit + Machine Learning"
)