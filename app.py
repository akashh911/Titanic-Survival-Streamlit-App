import os
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = "model.joblib"

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)


@st.cache_resource
def load_model(path: str = MODEL_PATH):
    """Load the serialized scikit-learn model once and cache it across reruns.

    If model.joblib was serialized with a different scikit-learn version (e.g. from Colab),
    automatically re-export it using the local environment's scikit-learn version.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    try:
        return joblib.load(path)
    except (TypeError, ValueError, AttributeError, ModuleNotFoundError):
        from train_model import train_and_save

        train_and_save(path)
        return joblib.load(path)


def validate_inputs(pclass: int, sex: str, age: float, fare: float) -> str | None:
    """Return a friendly validation message if any input falls outside expected limits."""
    if pclass not in (1, 2, 3):
        return "Ticket class must be 1, 2, or 3."
    if sex not in ("female", "male"):
        return "Sex must be either 'female' or 'male'."
    if not (0 < age <= 100):
        return "Age must be between 1 and 100 years."
    if not (0 <= fare <= 600):
        return "Fare must be between 0 and 600."
    return None


def main() -> None:
    st.title("Titanic Survival Predictor")
    st.write(
        "An interactive educational ML web app powered by a Scikit-Learn "
        "`DecisionTreeClassifier` trained on the historical Titanic passenger dataset."
    )

    with st.sidebar:
        st.header("About This App")
        st.write(
            "- **Model:** `DecisionTreeClassifier(max_depth=4)`\n"
            "- **Features:** `pclass`, `sex`, `age`, `fare`\n"
            "- **Privacy:** No personal data is collected or stored."
        )
        if not os.path.exists(MODEL_PATH):
            st.warning("`model.joblib` was not found in the app directory.")
            if st.button("Train & save model.joblib now"):
                try:
                    from train_model import train_and_save

                    with st.spinner("Training model on Titanic dataset..."):
                        train_and_save(MODEL_PATH)
                    st.cache_resource.clear()
                    st.success("Saved `model.joblib`. You can run predictions now!")
                except Exception as exc:
                    st.error(f"Could not build model automatically: {exc}")

    st.subheader("Passenger Details")
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox(
            "Ticket Class",
            options=[1, 2, 3],
            index=1,
            format_func=lambda c: {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}[c],
        )
        age = st.slider("Age (years)", min_value=1, max_value=80, value=28)

    with col2:
        sex = st.radio("Sex", options=["female", "male"], horizontal=True)
        fare = st.slider("Fare Paid", min_value=0.0, max_value=520.0, value=32.0, step=1.0)

    if st.button("Predict Survival", type="primary", use_container_width=True):
        err = validate_inputs(pclass, sex, age, fare)
        if err:
            st.warning(err)
            st.stop()

        try:
            model = load_model(MODEL_PATH)
        except FileNotFoundError:
            st.error(
                "The model file (`model.joblib`) is missing. "
                "Run `train_model.py` or use the setup button in the sidebar to create it."
            )
            st.stop()
        except Exception as exc:
            st.error(f"Unable to load `model.joblib` cleanly: {exc}")
            st.stop()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "female" else 0, age, fare]],
            columns=FEATURES,
        )

        try:
            chance = float(model.predict_proba(row)[0][1])
            pred = int(model.predict(row)[0])
        except Exception as exc:
            st.error(f"Prediction failed due to an unexpected input/model issue: {exc}")
            st.stop()

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric("Estimated Chance of Survival", f"{chance:.1%}")
        with res_col2:
            st.metric("Predicted Outcome", "Likely Survived" if pred == 1 else "Likely Did Not Survive")

        st.progress(min(max(chance, 0.0), 1.0))
        st.caption(
            "Model: DecisionTreeClassifier (max_depth=4) trained on Seaborn's historical 1912 Titanic "
            "passenger dataset (`pclass`, `sex`, `age`, `fare`). This is an educational exercise "
            "describing historical patterns and is not real-world advice."
        )


if __name__ == "__main__":
    main()
