from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

try:
    import shap
except ImportError:
    shap = None

# ---------------------------------------------------------------- settings
BASE_DIR = Path(__file__).parent
MODEL_FILE = BASE_DIR / "breast_cancer_survival_model.pkl"
THRESHOLD_FILE = BASE_DIR / "best_threshold.pkl"
BACKGROUND_FILE = BASE_DIR / "shap_background.pkl"
DATA_FILES = [BASE_DIR /"data.csv", BASE_DIR / "data.csv"]

NUMERIC_COLS = ["Age", "Grade", "Tumor_Size", "Regional_Node_Examined", "Regional_Node_Positive"]
CATEGORICAL_COLS = [
    "Race", "Marital_Status", "T_Stage", "N_Stage", "A_Stage", "Estrogen_Status",
    "Progesterone_Status", "HER2_Status", "Breast_Subtype", "AJCC_Stage",
    "Surgery", "Radiation", "Chemotherapy",
]
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS

# Pre-selected dropdown values (used only if the model knows them)
DEFAULTS = {
    "Race": "White", "Marital_Status": "Married", "T_Stage": "T2", "N_Stage": "N1",
    "A_Stage": "Regional", "Estrogen_Status": "Positive", "Progesterone_Status": "Positive",
    "HER2_Status": "Negative", "Breast_Subtype": "HR+/HER2-", "AJCC_Stage": "IIB",
    "Surgery": "Mastectomy", "Radiation": "Yes", "Chemotherapy": "Yes",
}

BACKGROUND_SIZE = 40   # number of patients SHAP compares against
SHAP_EVALS = 300       # higher = smoother explanation, but slower

st.set_page_config(page_title="Survival prediction", layout="centered")


# ---------------------------------------------------------------- helper functions
@st.cache_resource
def load_model():
    """Load the saved model and the decision threshold."""
    model = joblib.load(MODEL_FILE)
    threshold = float(joblib.load(THRESHOLD_FILE)) if THRESHOLD_FILE.exists() else 0.5
    return model, threshold


def get_options(model):
    """Read the list of allowed values for every categorical column from the model."""
    estimator = model
    if hasattr(model, "calibrated_classifiers_"):  # calibrated model -> get the inner pipeline
        first = model.calibrated_classifiers_[0]
        estimator = getattr(first, "estimator", None) or getattr(first, "base_estimator")
    preprocessor = estimator.named_steps["preprocessor"]

    options = {}
    for name, transformer, columns in preprocessor.transformers_:
        if name == "cat":
            encoder = transformer.named_steps["onehot"]
            for col, categories in zip(columns, encoder.categories_):
                options[col] = [c for c in categories.tolist() if not pd.isna(c)]
    return options


def predict_survival(model, patient_df):
    """Probability that the patient survives (class 1)."""
    survive_index = list(model.classes_).index(1)
    return float(model.predict_proba(patient_df)[0, survive_index])


def pick(col, container, label=None, as_radio=False):
    """Dropdown (or radio buttons) for one categorical column."""
    label = label or col.replace("_", " ")
    choices = options[col]
    default = choices.index(DEFAULTS[col]) if DEFAULTS.get(col) in choices else 0
    if as_radio:
        return container.radio(label, choices, index=default, horizontal=True)
    return container.selectbox(label, choices, index=default)


# ---------------------------------------------------------------- SHAP helpers
def encode(df):
    """SHAP needs numbers, so each category is replaced by its position in the option list."""
    out = df[FEATURES].copy()
    for col in CATEGORICAL_COLS:
        out[col] = out[col].map({value: i for i, value in enumerate(options[col])})
    return out.astype(float)



def load_background():
    """Load training patients for SHAP explanations."""

    if BACKGROUND_FILE.exists():
        return joblib.load(BACKGROUND_FILE)

    for path in DATA_FILES:

        if not path.exists():
            continue

        if path.stat().st_size == 0:
            raise ValueError(f"The file {path.name} is empty.")

        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            raise ValueError(f"{path.name} contains no readable columns.")

        if df.empty:
            raise ValueError(f"{path.name} contains no patient records.")

        missing_cols = [c for c in FEATURES if c not in df.columns]

        if missing_cols:
            raise ValueError(
                f"Missing columns in {path.name}: {missing_cols}"
            )

        df = df.drop_duplicates()

        df = df[
            df["Age"].between(18, 100)
            & df["Grade"].between(1, 4)
            & df["Tumor_Size"].between(1, 200)
            & (
                df["Regional_Node_Positive"]
                <= df["Regional_Node_Examined"]
            )
        ]

        if df.empty:
            raise ValueError("No valid patient records remain for SHAP.")

        return df

    raise FileNotFoundError(
        "Could not find data.csv or shap_background.pkl."
    )


@st.cache_resource
def get_masker():
    """The background sample, prepared once and reused for every prediction."""
    background = load_background()
    if not set(FEATURES).issubset(background.columns):
        raise ValueError("The background data does not have the same columns as the model.")

    sample = background[FEATURES].sample(n=min(BACKGROUND_SIZE, len(background)), random_state=42)
    numbers = encode(sample).to_numpy()
    return shap.maskers.Independent(numbers, max_samples=len(numbers))


def explain_patient(model, patient_df):
    """Run SHAP for one patient and return a standard shap.Explanation (in percentage points)."""
    survive_index = list(model.classes_).index(1)

    def predict(numbers):
        # SHAP sends numbers, so turn the category codes back into text before calling the model
        df = pd.DataFrame(numbers, columns=FEATURES)
        for col in CATEGORICAL_COLS:
            df[col] = [options[col][int(c)] if pd.notna(c) else None for c in df[col]]
        return model.predict_proba(df)[:, survive_index]

    # a new explainer with a fixed seed, so the same patient always gives the same result
    explainer = shap.explainers.Permutation(predict, get_masker(), feature_names=FEATURES, seed=0)
    result = explainer(encode(patient_df).to_numpy(), max_evals=SHAP_EVALS, silent=True)

    # rebuild the explanation with readable values (Race = White) and percentage units
    return shap.Explanation(
        values=result.values[0] * 100,
        base_values=float(result.base_values[0]) * 100,
        data=patient_df.iloc[0].to_numpy(dtype=object),
        feature_names=[col.replace("_", " ") for col in FEATURES],
    )


# ---------------------------------------------------------------- page header
st.title("Survival prediction")
st.write("A prognosis desk for breast cancer patient records.")

# ---------------------------------------------------------------- load model
if not MODEL_FILE.exists():
    st.error(
        "Could not find breast_cancer_survival_model.pkl. Run the notebook to create it "
        f"and place it in the same folder as this file ({BASE_DIR})."
    )
    st.stop()

try:
    model, threshold = load_model()
    options = get_options(model)
except Exception as error:
    st.error(f"The saved model could not be loaded: {error}")
    st.stop()

missing = [c for c in CATEGORICAL_COLS if not options.get(c)]
if missing:
    st.error(f"The saved model has no options for: {', '.join(missing)}")
    st.stop()

# ---------------------------------------------------------------- input form
with st.form("patient_form"):

    st.header("Patient")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 18, 100, 58, 1)
    race = pick("Race", c2)
    c1, c2 = st.columns(2)
    marital = pick("Marital_Status", c1)

    st.header("Tumor")
    c1, c2 = st.columns(2)
    t_stage = pick("T_Stage", c1, "T stage")
    n_stage = pick("N_Stage", c2, "N stage")
    c1, c2 = st.columns(2)
    ajcc = pick("AJCC_Stage", c1, "AJCC stage")
    a_stage = pick("A_Stage", c2, "Summary stage")
    c1, c2 = st.columns(2)
    grade = c1.radio("Grade", [1, 2, 3, 4], index=1, horizontal=True)
    tumor_size = c2.number_input("Tumor size (mm)", 1, 200, 30, 1)

    st.header("Receptors and lymph nodes")
    c1, c2 = st.columns(2)
    estrogen = pick("Estrogen_Status", c1, "Estrogen receptor")
    progesterone = pick("Progesterone_Status", c2, "Progesterone receptor")
    c1, c2 = st.columns(2)
    her2 = pick("HER2_Status", c1, "HER2")
    subtype = pick("Breast_Subtype", c2, "Subtype")
    c1, c2 = st.columns(2)
    nodes_examined = c1.number_input("Lymph nodes examined", 0, 100, 12, 1)
    nodes_positive = c2.number_input("Lymph nodes positive", 0, 100, 2, 1)

    st.header("Treatment")
    c1, c2 = st.columns(2)
    radiation = pick("Radiation", c1, as_radio=True)
    chemo = pick("Chemotherapy", c2, as_radio=True)
    c1, c2 = st.columns(2)
    surgery = pick("Surgery", c1)

    submitted = st.form_submit_button("Run prediction", type="primary")

# ---------------------------------------------------------------- result
if submitted:
    if nodes_positive > nodes_examined:
        st.error("Positive nodes cannot be more than the nodes examined.")
        st.stop()

    patient = {
        "Age": age, "Grade": grade, "Tumor_Size": tumor_size,
        "Regional_Node_Examined": nodes_examined, "Regional_Node_Positive": nodes_positive,
        "Race": race, "Marital_Status": marital, "T_Stage": t_stage, "N_Stage": n_stage,
        "A_Stage": a_stage, "Estrogen_Status": estrogen, "Progesterone_Status": progesterone,
        "HER2_Status": her2, "Breast_Subtype": subtype, "AJCC_Stage": ajcc,
        "Surgery": surgery, "Radiation": radiation, "Chemotherapy": chemo,
    }
    patient_df = pd.DataFrame([patient])[FEATURES]

    try:
        probability = predict_survival(model, patient_df)
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    st.header("Result")
    st.metric("Probability of survival", f"{probability:.1%}")
    st.progress(probability)

    if probability >= threshold:
        st.success("Predicted: survived")
    else:
        st.error("Predicted: died")
    st.caption(f"Death probability {1 - probability:.1%} | Decision threshold {threshold:.2f}")

    # ---- SHAP explanation
    st.header("Why this prediction (SHAP)")
    if shap is None:
        st.info("The shap package is not installed. Run: pip install shap")
    else:
        try:
            with st.spinner("Calculating SHAP values..."):
                explanation = explain_patient(model, patient_df)

            st.write(
                f"The average reference patient has a {explanation.base_values:.1f}% chance of "
                "survival. Each bar shows how much one detail of this patient moves that number "
                "(in percentage points): red bars push toward survival, blue bars toward death."
            )
            shap.plots.waterfall(explanation, max_display=10, show=False)
            fig = plt.gcf()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as error:
            st.warning(f"Could not calculate SHAP values: {error}")
