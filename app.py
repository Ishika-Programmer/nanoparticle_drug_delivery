import streamlit as st
from predict import BOUNDS, load_pipeline_artifact, score_formulation

st.set_page_config(
    page_title="Nanoparticle Drug Delivery Pre-Screener",
    page_icon="🧪",
    layout="centered",
)


@st.cache_resource
def get_model():
  return load_pipeline_artifact()


st.title("Nanoparticle Cancer Drug Delivery Pre-Screener")
st.caption(
    "HistGradientBoostingClassifier • Benchmark ROC-AUC: ~0.856 • Accuracy: ~0.809"
)

try:
  model, feature_cols = get_model()
except Exception as exc:
  st.error(f"Could not load 'nanoparticle_hgb_pipeline.joblib': {exc}")
  st.stop()

with st.form("formulation_form"):
  col1, col2 = st.columns(2)

  with col1:
    particle_size_nm = st.number_input(
        "Particle Size (nm)",
        min_value=0.0,
        max_value=1000.0,
        value=95.0,
        step=1.0,
        help=f"Typical training range: {BOUNDS['particle_size_nm']}",
    )
    zeta_potential_mv = st.number_input(
        "Zeta Potential (mV)",
        min_value=-100.0,
        max_value=100.0,
        value=-8.0,
        step=0.5,
        help=f"Typical training range: {BOUNDS['zeta_potential_mv']}",
    )
    drug_loading_pct = st.number_input(
        "Drug Loading (%)",
        min_value=0.0,
        max_value=100.0,
        value=24.0,
        step=0.5,
        help=f"Typical training range: {BOUNDS['drug_loading_pct']}",
    )
    encapsulation_efficiency_pct = st.number_input(
        "Encapsulation Efficiency (%)",
        min_value=0.0,
        max_value=100.0,
        value=85.0,
        step=0.5,
        help=f"Typical training range: {BOUNDS['encapsulation_efficiency_pct']}",
    )

  with col2:
    folate_coating = st.selectbox(
        "Folate Coating",
        options=[1, 0],
        index=0,
        format_func=lambda x: "1 — Coated (Folate Active)" if x == 1 else "0 — Uncoated",
    )
    peg_density_pct = st.number_input(
        "PEG Density (%)",
        min_value=0.0,
        max_value=50.0,
        value=4.0,
        step=0.5,
        help=f"Typical training range: {BOUNDS['peg_density_pct']}",
    )
    tumor_ph = st.number_input(
        "Tumor Microenvironment pH",
        min_value=4.0,
        max_value=9.0,
        value=6.4,
        step=0.1,
        help=f"Typical training range: {BOUNDS['tumor_ph']}",
    )
    release_rate_24h_pct = st.number_input(
        "24h Drug Release Rate (%)",
        min_value=0.0,
        max_value=100.0,
        value=54.0,
        step=1.0,
        help=f"Typical training range: {BOUNDS['release_rate_24h_pct']}",
    )

  threshold = st.slider(
      "Screening Probability Threshold",
      min_value=0.10,
      max_value=0.90,
      value=0.50,
      step=0.05,
  )

  submitted = st.form_submit_button("Predict Delivery Efficiency", type="primary")

if submitted:
  result = score_formulation(
      model=model,
      feature_columns=feature_cols,
      particle_size_nm=particle_size_nm,
      zeta_potential_mv=zeta_potential_mv,
      drug_loading_pct=drug_loading_pct,
      encapsulation_efficiency_pct=encapsulation_efficiency_pct,
      folate_coating=folate_coating,
      peg_density_pct=peg_density_pct,
      tumor_ph=tumor_ph,
      release_rate_24h_pct=release_rate_24h_pct,
      threshold=threshold,
  )

  for warn in result["warnings"]:
    st.warning(warn)

  m1, m2, m3 = st.columns(3)
  m1.metric("Predicted Class", str(result["predicted_class"]))
  m2.metric("High-Efficiency Prob.", f"{result['probability'] * 100:.1f}%")
  m3.metric("Raw Score", f"{result['probability']:.4f}")

  if result["predicted_class"] == 1:
    st.success(f"**{result['status']}**")
  else:
    st.info(f"**{result['status']}**")

  with st.expander("View Engineered Features Sent to Model"):
    st.json({
        k: round(float(v), 6) if isinstance(v, (float, int)) else v
        for k, v in result["engineered_features"].items()
    })

st.divider()
st.caption(
    "Note: This app is an in silico pre-screening prototype trained on simulated "
    "formulation data (~12% label noise) and is not a substitute for wet-lab validation."
)