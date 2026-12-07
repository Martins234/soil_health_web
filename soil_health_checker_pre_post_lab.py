from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime
from catboost import Pool
from sklearn.pipeline import Pipeline

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Soil-Health-Check Decision Support System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# DIRECTORIES & MODEL LOADING (CACHED)
# ============================================================
#RESULTS_DIR = Path("./soil_health_check_results")
#MODEL_DIR = RESULTS_DIR / "models"


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "soil_health_check_results"
MODEL_DIR = RESULTS_DIR / "models"


@st.cache_resource
def load_models():
    models = {}
    try:
        models["soil"] = joblib.load(MODEL_DIR / "SoilHealth_CatBoost.joblib")
        models["nitrogen"] = joblib.load(MODEL_DIR / "NitrogenStatus_CatBoost.joblib")
        models["phosphorus"] = joblib.load(MODEL_DIR / "PhosphorusStatus_CatBoost.joblib")
        models["potassium"] = joblib.load(MODEL_DIR / "PotassiumStatus_CatBoost.joblib")
        models["fertilizer"] = joblib.load(MODEL_DIR / "Fertilizer_CatBoost.joblib")
        models["crop"] = joblib.load(MODEL_DIR / "Crop_CatBoost.joblib")
    except Exception as e:
        st.error(f"Error loading models. Ensure files exist in {MODEL_DIR}. Details: {e}")
    return models

@st.cache_resource
def load_encoders():
    encoders = {}
    try:
        encoders["soil"] = joblib.load(MODEL_DIR / "SoilHealth_label_encoder.joblib")
        encoders["nitrogen"] = joblib.load(MODEL_DIR / "Nitrogen_status_label_encoder.joblib")
        encoders["phosphorus"] = joblib.load(MODEL_DIR / "Phosphorus_status_label_encoder.joblib")
        encoders["potassium"] = joblib.load(MODEL_DIR / "Potassium_status_label_encoder.joblib")
        encoders["fertilizer"] = joblib.load(MODEL_DIR / "Fertilizer_label_encoder.joblib")
        encoders["crop"] = joblib.load(MODEL_DIR / "Crop_label_encoder.joblib")
    except Exception as e:
        st.error(f"Error loading encoders. Ensure files exist in {MODEL_DIR}. Details: {e}")
    return encoders

models = load_models()
encoders = load_encoders()

# ============================================================
# DATAFRAME BUILDERS
# ============================================================
def make_soil_dataframe(values):
    return pd.DataFrame([{
        "Soil_Type": values["Soil_Type"],
        "Soil_pH": values["Soil_pH"],
        "Soil_Moisture": values["Soil_Moisture"],
        "Organic_Carbon": values["Organic_Carbon"],
        "Electrical_Conductivity": values["Electrical_Conductivity"],
        "Nitrogen_Level": values["N"],
        "Phosphorus_Level": values["P"],
        "Potassium_Level": values["K"],
        "Temperature": values["Temperature"],
        "Humidity": values["Humidity"],
        "Rainfall": values["Rainfall"]
    }])

def make_npk_dataframe(values):
    return pd.DataFrame([{
        "N": values["N"],
        "P": values["P"],
        "K": values["K"],
        "temperature": values["Temperature"],
        "humidity": values["Humidity"],
        "ph": values["Soil_pH"],
        "rainfall": values["Rainfall"]
    }])

def make_fertilizer_dataframe(values):
    return pd.DataFrame([{
        "Soil_Type": values["Soil_Type"],
        "Soil_pH": values["Soil_pH"],
        "Soil_Moisture": values["Soil_Moisture"],
        "Organic_Carbon": values["Organic_Carbon"],
        "Electrical_Conductivity": values["Electrical_Conductivity"],
        "Nitrogen_Level": values["N"],
        "Phosphorus_Level": values["P"],
        "Potassium_Level": values["K"],
        "Temperature": values["Temperature"],
        "Humidity": values["Humidity"],
        "Rainfall": values["Rainfall"],
        "Crop_Type": values["Crop_Type"],
        "Crop_Growth_Stage": values["Crop_Growth_Stage"],
        "Season": values["Season"],
        "Irrigation_Type": values["Irrigation_Type"],
        "Previous_Crop": values["Previous_Crop"],
        "Region": values["Region"],
        "Fertilizer_Type_Last_Season": values["Fertilizer_Type_Last_Season"],
        "Fertilizer_Quantity_Last_Season": values["Fertilizer_Quantity_Last_Season"],
        "Yield_Last_Season": values["Yield_Last_Season"]
    }])

def make_crop_dataframe(values):
    return pd.DataFrame([{
        "N": values["N"],
        "P": values["P"],
        "K": values["K"],
        "temperature": values["Temperature"],
        "humidity": values["Humidity"],
        "ph": values["Soil_pH"],
        "rainfall": values["Rainfall"]
    }])

# ============================================================
# PREDICTION & ROBUST SHAP EXPLAINABILITY HELPERS
# ============================================================
def predict_class(model, encoder, dataframe):
    prediction = model.predict(dataframe)
    prediction = np.asarray(prediction).reshape(-1)[0]
    try:
        prediction = int(prediction)
        label = encoder.inverse_transform([prediction])[0]
    except (ValueError, TypeError):
        label = str(prediction)

    probabilities = model.predict_proba(dataframe)[0]
    confidence = float(np.max(probabilities))
    return label, confidence


def get_catboost_shap_summary(model, dataframe, top_n=5):
    """
    Compute native CatBoost SHAP values and diagnose feature-name
    extraction problems when the model uses a preprocessing pipeline.
    """
    try:
        # ========================================================
        # 1. DETERMINE WHETHER THE MODEL USES A PIPELINE
        # ========================================================
        is_pipeline = (
            isinstance(model, Pipeline)
            or hasattr(model, "named_steps")
            or hasattr(model, "steps")
        )

        if is_pipeline:
            preprocessor = model[:-1]
            estimator = model[-1]

            # ====================================================
            # 2. TRANSFORM THE INPUT DATA
            # ====================================================
            X_transformed = preprocessor.transform(dataframe)

            

            # ====================================================
            # 4. RECOVER TRANSFORMED FEATURE NAMES
            # ====================================================
            feature_names = None

            if hasattr(preprocessor, "get_feature_names_out"):
                try:
                    # Let the fitted preprocessor use its own
                    # recorded input feature names.
                    feature_names = list(
                        preprocessor.get_feature_names_out()
                    )

                    #st.write(
                        #"**Preprocessor output names:**",
                        #feature_names
                    #)

                except Exception as ex:
                    st.warning(
                        f"Could not retrieve transformed feature names: {ex}"
                    )

            # Convert sparse matrix to dense if necessary.
            if hasattr(X_transformed, "toarray"):
                X_transformed = X_transformed.toarray()

            n_features = X_transformed.shape[1]

            # Use original names only if the feature count matches.
            if (
                feature_names is None
                or len(feature_names) != n_features
            ):
                if n_features == len(dataframe.columns):
                    feature_names = dataframe.columns.tolist()
                else:
                    feature_names = [
                        f"Transformed_Feature_{i}"
                        for i in range(n_features)
                    ]

                    st.warning(
                        "Feature names could not yet be mapped reliably. "
                        "Temporary labels are displayed. Inspect the "
                        "diagnostic output above."
                    )

            # ====================================================
            # 5. COMPUTE CATBOOST SHAP VALUES
            # ====================================================
            cat_indices = getattr(
                estimator,
                "get_cat_feature_indices",
                lambda: []
            )()

            pool = Pool(
                data=X_transformed,
                cat_features=cat_indices,
                feature_names=feature_names
            )

            shap_values = estimator.get_feature_importance(
                data=pool,
                type="ShapValues"
            )

        else:
            # ====================================================
            # 6. MODEL WITHOUT A PREPROCESSING PIPELINE
            # ====================================================
            estimator = model
            feature_names = dataframe.columns.tolist()

            cat_indices = getattr(
                estimator,
                "get_cat_feature_indices",
                lambda: []
            )()

            pool = Pool(
                data=dataframe,
                cat_features=cat_indices
            )

            shap_values = estimator.get_feature_importance(
                data=pool,
                type="ShapValues"
            )

        
        # ========================================================
        # 7. EXTRACT SHAP VALUES CORRECTLY
        # ========================================================
        if len(shap_values.shape) == 2:
            # Binary or single-output SHAP:
            # (samples, features + expected value)
            values = shap_values[0, :-1]

        elif len(shap_values.shape) == 3:
            # Multiclass CatBoost SHAP:
            # (samples, classes, features + expected value)
            n_classes = shap_values.shape[1]

            # Identify the class predicted by the model.
            predicted = np.asarray(
                estimator.predict(pool)
            ).reshape(-1)[0]

            classes = getattr(estimator, "classes_", None)

            class_idx = 0

            if classes is not None:
                classes = np.asarray(classes).reshape(-1)

                matching = np.where(classes == predicted)[0]

                if len(matching) > 0:
                    class_idx = int(matching[0])
                else:
                    st.warning(
                        "Could not match the predicted label to the "
                        "model classes. Explaining class index 0 instead."
                    )

            if class_idx >= n_classes:
                st.error("Predicted class index is outside the SHAP array.")
                return None

            # Exclude the final expected-value entry.
            values = shap_values[0, class_idx, :-1]

            st.caption(
                f"SHAP contributions for predicted class: {predicted}"
            )

        else:
            st.error(
                f"Unexpected SHAP array shape: {shap_values.shape}"
            )
            return None

        # ========================================================
        # 8. VALIDATE FEATURE-NAME ALIGNMENT
        # ========================================================
        if len(feature_names) != len(values):
            st.error(
                f"Feature-name mismatch: {len(feature_names)} names "
                f"but {len(values)} SHAP values. "
                f"SHAP array shape: {shap_values.shape}"
            )
            return None


        # ========================================================
        # 9. BUILD AND SORT THE SUMMARY TABLE
        # ========================================================
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP_Value": values
        })

        shap_df["Abs_SHAP"] = shap_df["SHAP_Value"].abs()

        shap_df = (
            shap_df.sort_values(
                by="Abs_SHAP",
                ascending=False
            )
            .head(top_n)
            .reset_index(drop=True)
        )

        return shap_df

    except Exception as ex:
        st.error(
            f"SHAP explanation unavailable: "
            f"{type(ex).__name__}: {ex}"
        )
        return None


# ============================================================
# INTERPRETATION & LIMITATIONS
# ============================================================
def interpret_ph(value):
    if value < 5.5: return "ACIDIC"
    elif value <= 7.5: return "SUITABLE"
    else: return "ALKALINE"

def interpret_moisture(value):
    if value < 30: return "LOW"
    elif value <= 70: return "ADEQUATE"
    else: return "HIGH"

def interpret_organic_carbon(value):
    if value < 1.0: return "LOW"
    elif value <= 2.0: return "MODERATE"
    else: return "ADEQUATE"

def interpret_ec(value):
    if value < 0.2: return "LOW"
    elif value <= 4.0: return "SUITABLE"
    else: return "HIGH"

def determine_main_limitation(values, n_status, p_status, k_status):
    statuses = {
        "Nitrogen": str(n_status).lower(),
        "Phosphorus": str(p_status).lower(),
        "Potassium": str(k_status).lower()
    }
    for nutrient, status in statuses.items():
        if "low" in status or "deficient" in status:
            return nutrient
    if values["Organic_Carbon"] < 1.0: return "Low organic carbon"
    if values["Soil_pH"] < 5.5: return "Low soil pH"
    if values["Soil_pH"] > 7.5: return "High soil pH"
    if values["Soil_Moisture"] < 30: return "Low soil moisture"
    return "No major limitation identified"

def recommended_action(limitation):
    actions = {
        "Nitrogen": "Improve nitrogen availability",
        "Phosphorus": "Improve phosphorus availability",
        "Potassium": "Improve potassium availability",
        "Low organic carbon": "Improve soil organic matter",
        "Low soil pH": "Consider appropriate soil pH correction",
        "High soil pH": "Consider appropriate pH management",
        "Low soil moisture": "Improve soil moisture availability",
        "No major limitation identified": "Maintain appropriate soil-management practices"
    }
    return actions.get(limitation, "Consult a soil scientist or agronomist")

def confidence_level(confidence):
    if confidence >= 0.80: return "HIGH"
    elif confidence >= 0.60: return "MODERATE"
    elif confidence >= 0.40: return "LOW"
    else: return "VERY LOW"

# ============================================================
# STREAMLIT USER INTERFACE
# ============================================================
st.title("🌱 Soil-Health-Check Decision Support System")

# Sidebar Mode Selection
st.sidebar.header("Navigation")
assessment_mode = st.sidebar.radio(
    "Select Assessment Type:",
    ("Pre-Planting Assessment", "Post-Planting / In-Season Assessment")
)

if assessment_mode == "Pre-Planting Assessment":
    st.subheader("Pre-Planting Assessment Mode")
    st.markdown("Assess soil conditions before planting, receive AI crop recommendations, and generate tailored fertilizer plans.")
else:
    st.subheader("Post-Planting / In-Season Assessment Mode")
    st.markdown("Assess current soil conditions and nutrient status for an established crop and get a custom fertilizer recommendation.")

with st.form("assessment_form"):
    st.markdown("### 1. Soil Measurements")
    col1, col2, col3 = st.columns(3)
    with col1:
        n_val = st.number_input("Nitrogen (N)", value=40.0)
        p_val = st.number_input("Phosphorus (P)", value=30.0)
        k_val = st.number_input("Potassium (K)", value=40.0)
    with col2:
        ph_val = st.number_input("Soil pH", value=6.5, min_value=0.0, max_value=14.0)
        moisture_val = st.number_input("Soil Moisture (%)", value=45.0)
        ec_val = st.number_input("Electrical Conductivity (EC)", value=1.2)
    with col3:
        oc_val = st.number_input("Organic Carbon (%)", value=1.5)

    st.markdown("### 2. Environmental Measurements")
    ecol1, ecol2, ecol3 = st.columns(3)
    with ecol1:
        temp_val = st.number_input("Temperature (°C)", value=26.0)
    with ecol2:
        humidity_val = st.number_input("Humidity (%)", value=70.0)
    with ecol3:
        rainfall_val = st.number_input("Rainfall (mm)", value=200.0)

    st.markdown("### 3. Agricultural Information")
    acol1, acol2, acol3 = st.columns(3)
    with acol1:
        soil_type = st.selectbox("Soil Type", ["Sandy","Loamy","Black","Red","Clayey","Clay","Silt"])
        #season = st.selectbox("Season", ["Kharif", "Rabi", "Zaid"])
        season = st.selectbox("Season", ["Rainy", "Dry", "Wet"])
        irrigation_type = st.selectbox("Irrigation Type", ["Rainfed", "Canal", "Sprinkler", "Drip"])
    with acol2:
        prev_crop = st.selectbox("Previous Crop", ["Rice", "Maize", "Cotton", "Wheat", 
                                                    "Sugarcane", "Potato", "Chickpea", "Tomato", 
                                                    "Kidneybeans", "Tobacco", "Pigeonpeas", "Paddy", 
                                                    "Mothbeans", "Barley", "Mungbean", "Blackgram", 
                                                    "Millets", "Lentil", "Oil seeds", "Pomegranate", "Pulses", 
                                                    "Banana", "Ground Nuts", "Mango", "Grapes", "Watermelon", 
                                                    "Muskmelon", "Apple", "Orange", "Papaya", "Coconut", "Jute", "Coffee"])
        region = st.selectbox("Region", ["North", "East", "West","Central", "South"])
        fert_last_season = st.selectbox("Fertilizer Type Last Season", ["MOP", "Urea", "Zinc Sulphate", "Compost", 
                                                                        "NPK", "DAP", "SSP", "Balanced NPK (14-14-14)",
                                                                        "Balanced NPK (10-26-26)", "14-35-14", "28-28", 
                                                                        "17-17-17", "20-20"])
    with acol3:
        fert_qty_last = st.number_input("Fertilizer Qty Last Season (kg/ha)", value=100.0)
        yield_last = st.number_input("Yield Last Season", value=3.5)

    st.markdown("### 4. Crop Information")
    pcol1, pcol2 = st.columns(2)
    if assessment_mode == "Pre-Planting Assessment":
        with pcol1:
            selected_crop = st.selectbox("Crop You Intend to Plant", ["Rice", "Maize", "Cotton", "Wheat", 
                                                    "Sugarcane", "Potato", "Chickpea", "Tomato", 
                                                    "Kidneybeans", "Tobacco", "Pigeonpeas", "Paddy", 
                                                    "Mothbeans", "Barley", "Mungbean", "Blackgram", 
                                                    "Millets", "Lentil", "Oil seeds", "Pomegranate", "Pulses", 
                                                    "Banana", "Ground Nuts", "Mango", "Grapes", "Watermelon", 
                                                    "Muskmelon", "Apple", "Orange", "Papaya", "Coconut", "Jute", "Coffee"])
        with pcol2:
            growth_stage = st.selectbox("Crop Growth Stage at Planting", ["Sowing", "Vegetative", "Flowering"])
    else:
        with pcol1:
            selected_crop = st.selectbox("Crop Currently Being Grown", ["Rice", "Maize", "Cotton", "Wheat", 
                                                    "Sugarcane", "Potato", "Chickpea", "Tomato", 
                                                    "Kidneybeans", "Tobacco", "Pigeonpeas", "Paddy", 
                                                    "Mothbeans", "Barley", "Mungbean", "Blackgram", 
                                                    "Millets", "Lentil", "Oil seeds", "Pomegranate", "Pulses", 
                                                    "Banana", "Ground Nuts", "Mango", "Grapes", "Watermelon", 
                                                    "Muskmelon", "Apple", "Orange", "Papaya", "Coconut", "Jute", "Coffee"])
        with pcol2:
            growth_stage = st.selectbox("Current Crop Growth Stage", ["Sowing", "Vegetative", "Flowering", "Harvest"])

    submitted = st.form_submit_button("Run Assessment")

if submitted:
    values = {
        "N": n_val, "P": p_val, "K": k_val,
        "Soil_pH": ph_val, "Soil_Moisture": moisture_val,
        "Organic_Carbon": oc_val, "Electrical_Conductivity": ec_val,
        "Temperature": temp_val, "Humidity": humidity_val, "Rainfall": rainfall_val,
        "Soil_Type": soil_type, "Season": season, "Irrigation_Type": irrigation_type,
        "Previous_Crop": prev_crop, "Region": region,
        "Fertilizer_Type_Last_Season": fert_last_season,
        "Fertilizer_Quantity_Last_Season": fert_qty_last,
        "Yield_Last_Season": yield_last,
        "Crop_Type": selected_crop,
        "Crop_Growth_Stage": growth_stage
    }

    with st.spinner(f"Running CatBoost {assessment_mode.lower()} models..."):
        # Soil Health Model
        X_soil = make_soil_dataframe(values)
        soil_health, soil_confidence = predict_class(models["soil"], encoders["soil"], X_soil)

        # NPK Status Models
        X_npk = make_npk_dataframe(values)
        n_status, n_confidence = predict_class(models["nitrogen"], encoders["nitrogen"], X_npk)
        p_status, p_confidence = predict_class(models["phosphorus"], encoders["phosphorus"], X_npk)
        k_status, k_confidence = predict_class(models["potassium"], encoders["potassium"], X_npk)

        # Fertilizer Model
        X_fertilizer = make_fertilizer_dataframe(values)
        fertilizer, fertilizer_confidence = predict_class(models["fertilizer"], encoders["fertilizer"], X_fertilizer)

        # Crop Model (Pre-Planting only)
        recommended_crop = None
        crop_confidence = 0.0
        if assessment_mode == "Pre-Planting Assessment":
            X_crop = make_crop_dataframe(values)
            recommended_crop, crop_confidence = predict_class(models["crop"], encoders["crop"], X_crop)

        # Explanations & SHAP
        limitation = determine_main_limitation(values, n_status, p_status, k_status)
        action = recommended_action(limitation)
        
        # Get SHAP contributions for Fertilizer model
        fert_shap_df = get_catboost_shap_summary(models["fertilizer"], X_fertilizer, top_n=5)

    # ============================================================
    # DISPLAY RESULTS
    # ============================================================
    st.success(f"{assessment_mode} Complete!")

    if assessment_mode == "Pre-Planting Assessment":
        st.markdown("---")
        st.subheader("🌾 Crop Suitability & Suggestions")
        ccol1, ccol2 = st.columns(2)
        with ccol1:
            st.metric("Model-Suggested Crop", str(recommended_crop).upper(), f"{crop_confidence * 100:.2f}% ({confidence_level(crop_confidence)})")
        with ccol2:
            st.metric("Intended Crop", str(selected_crop).upper())

    st.markdown("---")
    st.subheader("🧪 Soil Condition Status")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Soil Health", str(soil_health).upper())
    col_b.metric("Nitrogen Status", str(n_status).upper())
    col_c.metric("Phosphorus Status", str(p_status).upper())
    col_d.metric("Potassium Status", str(k_status).upper())

    col_e, col_f, col_g, col_h = st.columns(4)
    col_e.metric("Soil pH", f"{ph_val:.2f}", interpret_ph(ph_val))
    col_f.metric("Moisture", f"{moisture_val:.2f}%", interpret_moisture(moisture_val))
    col_g.metric("Organic Carbon", f"{oc_val:.2f}%", interpret_organic_carbon(oc_val))
    col_h.metric("Electrical Conductivity", f"{ec_val:.2f}", interpret_ec(ec_val))

    st.markdown("---")
    st.subheader("💡 Recommendations & Explanations")
    rcol1, rcol2 = st.columns(2)
    with rcol1:
        st.info(f"**Recommended Fertilizer:** {str(fertilizer)}")
    with rcol2:
        st.warning(f"**Main Limitation:** {limitation}")
        st.success(f"**Recommended Action:** {action}")

    # ============================================================
    # EXPLAINABILITY (SHAP VALUES) SECTION
    # ============================================================
    with st.expander("🔍 Model Explainability (SHAP Feature Contributions)"):
        st.markdown("The chart below highlights the key factor measurements driving the **Fertilizer Recommendation** model's decision for this specific assessment.")
        if fert_shap_df is not None and not fert_shap_df.empty:
            st.dataframe(fert_shap_df[["Feature", "SHAP_Value"]], use_container_width=True)
            st.bar_chart(fert_shap_df.set_index("Feature")["SHAP_Value"])
        else:
            st.info("SHAP values could not be computed for this model instance configuration.")

    with st.expander("📊 View Model Confidence Metrics"):
        confidences = {
            "Soil Health": soil_confidence,
            "Nitrogen Status": n_confidence,
            "Phosphorus Status": p_confidence,
            "Potassium Status": k_confidence,
            "Fertilizer": fertilizer_confidence
        }
        if assessment_mode == "Pre-Planting Assessment":
            confidences["Crop"] = crop_confidence

        for name, conf in confidences.items():
            st.write(f"**{name}**: {conf * 100:.2f}% ({confidence_level(conf)} Confidence)")
            st.progress(conf)

    # ============================================================
    # REPORT GENERATION & DOWNLOADS
    # ============================================================
    st.markdown("---")
    st.subheader("📥 Export & Share Assessment Report")
    
    # Compile CSV Summary Data (Including Crop Context based on assessment mode)
    report_dict = {
        "Timestamp": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        "Assessment_Mode": [assessment_mode],
        "Crop_Context_Type": ["Intended Crop" if assessment_mode == "Pre-Planting Assessment" else "Current Crop"],
        "Crop_Name": [selected_crop],
        "Soil_Health": [soil_health],
        "Nitrogen_Status": [n_status],
        "Phosphorus_Status": [p_status],
        "Potassium_Status": [k_status],
        "Recommended_Fertilizer": [fertilizer],
        "Main_Limitation": [limitation],
        "Recommended_Action": [action],
        "Soil_pH": [ph_val],
        "Soil_Moisture": [moisture_val],
        "Organic_Carbon": [oc_val]
    }
    if assessment_mode == "Pre-Planting Assessment":
        report_dict["Model_Suggested_Crop"] = [recommended_crop]

    report_df = pd.DataFrame(report_dict)
    csv_data = report_df.to_csv(index=False).encode('utf-8')

    # Compile Formatted Text Report (Including Crop Context explicitly)
    crop_label = "Intended Crop for Planting" if assessment_mode == "Pre-Planting Assessment" else "Current Crop Grown"
    txt_report = f"""SOIL HEALTH CHECK DECISION SUPPORT SYSTEM - ASSESSMENT REPORT
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Assessment Type: {assessment_mode}
------------------------------------------------------------
1. CROP INFORMATION
- {crop_label}: {str(selected_crop).upper()}
{"- Model-Suggested Crop: " + str(recommended_crop).upper() if assessment_mode == "Pre-Planting Assessment" else ""}

2. SOIL CONDITION SUMMARY
- Soil Health Classification: {str(soil_health).upper()}
- Nitrogen Status: {str(n_status).upper()}
- Phosphorus Status: {str(p_status).upper()}
- Potassium Status: {str(k_status).upper()}
- Soil pH: {ph_val:.2f} ({interpret_ph(ph_val)})
- Soil Moisture: {moisture_val:.2f}% ({interpret_moisture(moisture_val)})
- Organic Carbon: {oc_val:.2f}% ({interpret_organic_carbon(oc_val)})
- Electrical Conductivity: {ec_val:.2f} ({interpret_ec(ec_val)})

3. RECOMMENDATIONS
- Recommended Fertilizer: {str(fertilizer)}
- Main Agronomic Limitation: {limitation}
- Recommended Action: {action}
------------------------------------------------------------
End of Report
"""

    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.download_button(
            label="Download CSV Summary",
            data=csv_data,
            file_name=f"soil_assessment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    with dcol2:
        st.download_button(
            label="Download Text Report",
            data=txt_report,
            file_name=f"soil_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )