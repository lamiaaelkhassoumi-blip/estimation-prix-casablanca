import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Estimation Prix Appartements - Casablanca",
    page_icon="🏠",
    layout="centered",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_model.joblib"
META_PATH = BASE_DIR / "model_metadata.json"


@st.cache_resource
def load_artifacts():
  model = joblib.load(MODEL_PATH)
  with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)
  return model, meta


st.title("🏠 Estimation du prix d'un appartement à Casablanca")
st.write(
    "Renseignez les caractéristiques du bien pour obtenir une estimation en"
    " dirhams (MAD)."
)

try:
  model, meta = load_artifacts()
except Exception as e:
  st.error(f"Erreur lors du chargement du modèle ou des métadonnées : {e}")
  st.stop()

bounds = meta.get("bounds", {})
categories = meta.get("categories", {})
unit = meta.get("unit", "MAD")

with st.form("prediction_form"):
  col1, col2 = st.columns(2)

  with col1:
    surface_m2 = st.number_input(
        "Surface (m²)",
        min_value=float(bounds.get("surface_m2", {}).get("min", 20.0)),
        max_value=float(bounds.get("surface_m2", {}).get("max", 300.0)),
        value=90.0,
        step=1.0,
    )
    chambres = st.number_input(
        "Nombre de chambres",
        min_value=int(bounds.get("chambres", {}).get("min", 1)),
        max_value=int(bounds.get("chambres", {}).get("max", 8)),
        value=3,
        step=1,
    )
    age_annees = st.number_input(
        "Âge du bien (années)",
        min_value=float(bounds.get("age_annees", {}).get("min", 0.0)),
        max_value=float(bounds.get("age_annees", {}).get("max", 60.0)),
        value=10.0,
        step=1.0,
    )
    etage = st.number_input(
        "Étage",
        min_value=int(bounds.get("etage", {}).get("min", 0)),
        max_value=int(bounds.get("etage", {}).get("max", 20)),
        value=3,
        step=1,
    )

  with col2:
    quartier = st.selectbox(
        "Quartier",
        options=categories.get(
            "quartier",
            [
                "Maarif",
                "Bourgogne",
                "Sidi Maarouf",
                "Hay Hassani",
                "Californie",
                "Ain Sebaa",
            ],
        ),
    )
    ascenseur = st.selectbox(
        "Ascenseur",
        options=categories.get("ascenseur", ["Non", "Oui"]),
    )
    parking = st.selectbox(
        "Parking",
        options=categories.get("parking", ["Non", "Oui"]),
    )

  submitted = st.form_submit_button("Estimer le prix")

if submitted:
  input_df = pd.DataFrame([{
      "surface_m2": float(surface_m2),
      "chambres": int(chambres),
      "age_annees": float(age_annees),
      "etage": int(etage),
      "quartier": quartier,
      "ascenseur": ascenseur,
      "parking": parking,
  }])

  prediction = float(model.predict(input_df)[0])
  st.success(f"Prix estimé : **{prediction:,.0f} {unit}**")
  st.caption(
      "Note : estimation indicative issue d'un modèle de régression"
      " entraîné sur les données disponibles."
  )
