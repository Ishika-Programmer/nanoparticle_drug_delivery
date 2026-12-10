from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parent / "nanoparticle_hgb_pipeline.joblib"

BOUNDS: dict[str, tuple[float, float]] = {
    "particle_size_nm": (15.0, 260.0),
    "zeta_potential_mv": (-45.0, 35.0),
    "drug_loading_pct": (2.0, 45.0),
    "encapsulation_efficiency_pct": (30.0, 99.0),
    "peg_density_pct": (0.0, 15.0),
    "tumor_ph": (5.8, 7.2),
    "release_rate_24h_pct": (10.0, 95.0),
}


def load_pipeline_artifact(artifact_path: Path = ARTIFACT_PATH) -> tuple[Any, list[str]]:
  bundle = joblib.load(artifact_path)
  if isinstance(bundle, dict):
    model = bundle["model"]
    feature_columns = list(bundle["feature_columns"])
  else:
    model = bundle
    feature_columns = list(getattr(model, "feature_names_in_", []))
  return model, feature_columns


def clamp_with_warnings(
    particle_size_nm: float,
    zeta_potential_mv: float,
    drug_loading_pct: float,
    encapsulation_efficiency_pct: float,
    folate_coating: int,
    peg_density_pct: float,
    tumor_ph: float,
    release_rate_24h_pct: float,
) -> tuple[dict[str, float | int], list[str]]:
  raw_values = {
      "particle_size_nm": float(particle_size_nm),
      "zeta_potential_mv": float(zeta_potential_mv),
      "drug_loading_pct": float(drug_loading_pct),
      "encapsulation_efficiency_pct": float(encapsulation_efficiency_pct),
      "peg_density_pct": float(peg_density_pct),
      "tumor_ph": float(tumor_ph),
      "release_rate_24h_pct": float(release_rate_24h_pct),
  }
  cleaned: dict[str, float | int] = {}
  warnings: list[str] = []

  for col, (low, high) in BOUNDS.items():
    val = raw_values[col]
    if not np.isfinite(val):
      mid = round((low + high) / 2.0, 2)
      warnings.append(f"Non-finite value for '{col}' replaced with {mid}.")
      val = mid
    elif val < low or val > high:
      clamped = float(np.clip(val, low, high))
      warnings.append(
          f"'{col}' ({val}) was outside [{low}, {high}] and clamped to {clamped}."
      )
      val = clamped
    cleaned[col] = val

  cleaned["folate_coating"] = 1 if int(folate_coating) == 1 else 0
  return cleaned, warnings


def build_features(
    cleaned_inputs: dict[str, float | int], feature_columns: list[str]
) -> pd.DataFrame:
  df = pd.DataFrame([cleaned_inputs])
  df["charge_size_ratio"] = df["zeta_potential_mv"] / (df["particle_size_nm"] + 1e-5)
  df["targeting_shield_balance"] = df["folate_coating"] * (
      1.0 - (df["peg_density_pct"] / 15.0)
  )
  df["payload_delivery_index"] = (df["drug_loading_pct"] / 100.0) * (
      df["encapsulation_efficiency_pct"] / 100.0
  )

  if feature_columns:
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
      raise ValueError(f"Missing engineered/raw columns required by model: {missing}")
    return df[feature_columns]
  return df


def score_formulation(
    model: Any,
    feature_columns: list[str],
    particle_size_nm: float,
    zeta_potential_mv: float,
    drug_loading_pct: float,
    encapsulation_efficiency_pct: float,
    folate_coating: int,
    peg_density_pct: float,
    tumor_ph: float,
    release_rate_24h_pct: float,
    threshold: float = 0.50,
) -> dict[str, Any]:
  cleaned, warnings = clamp_with_warnings(
      particle_size_nm=particle_size_nm,
      zeta_potential_mv=zeta_potential_mv,
      drug_loading_pct=drug_loading_pct,
      encapsulation_efficiency_pct=encapsulation_efficiency_pct,
      folate_coating=folate_coating,
      peg_density_pct=peg_density_pct,
      tumor_ph=tumor_ph,
      release_rate_24h_pct=release_rate_24h_pct,
  )
  X_ready = build_features(cleaned, feature_columns)
  prob = float(model.predict_proba(X_ready)[:, 1][0])
  pred_class = int(prob >= threshold)

  return {
      "predicted_class": pred_class,
      "probability": prob,
      "status": (
          "Promising Candidate (Prioritize)"
          if pred_class == 1
          else "Lower Priority (Deprioritize)"
      ),
      "warnings": warnings,
      "engineered_features": X_ready.iloc[0].to_dict(),
  }