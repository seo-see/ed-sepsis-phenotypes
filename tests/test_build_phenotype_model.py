"""Checks for build_phenotype_model.py on synthetic data. Run with: python -m pytest tests/"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import assign_phenotype as ap  # noqa: E402
import build_phenotype_model as bm  # noqa: E402


def synthetic_registry(n_per_cluster: int = 60, seed: int = 0) -> pd.DataFrame:
    """Registry-like rows drawn around the published centroids (registry coding)."""
    rng = np.random.default_rng(seed)
    m = ap.load_model()
    mean = np.asarray(m["standardization"]["mean"]).copy()
    mean[bm.SEX_INDEX] += 1.0  # back to registry coding 1/2
    scale = np.asarray(m["standardization"]["scale"])
    rows = []
    for c in np.asarray(m["cluster_centers_standardized"]):
        z = c + rng.normal(0, 0.15, size=(n_per_cluster, len(c)))
        rows.append(z * scale + mean)
    x = np.vstack(rows)
    df = pd.DataFrame(x, columns=bm.REGISTRY_FEATURES)
    df["SEX"] = df["SEX"].round().clip(1, 2)
    df["CFScore"] = df["CFScore"].round().clip(1, 9)
    df["SCR02_2c"] = df.pop("MentalChange").round().clip(0, 1)
    df["SCR01"] = 1
    df["SubjectNo"] = np.arange(len(df))
    return df


def test_cohort_flow():
    df = synthetic_registry(5)
    df.loc[0, "SCR01"] = 2          # ward-onset sepsis
    df.loc[1, "Lactate"] = np.nan   # no lactate
    df.loc[2, "IVS_RR"] = np.nan    # incomplete vital signs
    cohort, flow = bm.select_cohort(df)
    assert [n for _, n in flow] == [35, 34, 33, 32]
    assert len(cohort) == 32


def test_mental_status_coding():
    df = synthetic_registry(1).head(3).copy()
    df["SCR02_2c"] = [0, 1, 2]  # 2 = not assessable, counted as altered
    assert bm.derive_features(df)["MentalChange"].tolist() == [0, 1, 1]


def test_build_and_assign_roundtrip():
    registry = synthetic_registry()
    cohort, feats, z, mean, scale, km, flow = bm.build(registry)
    model = bm.model_dict(mean, scale, km, len(feats))
    assert bm.compare_models(model, model) == []
    assert np.asarray(model["cluster_centers_standardized"]).shape == (7, 9)

    # assign_phenotype must reproduce the k-means labels from the exported file
    paper = feats.rename(columns=dict(zip(bm.REGISTRY_FEATURES,
                                          [f["name"] for f in bm.FEATURES])))
    paper["sex"] = paper["sex"] - 1
    out = ap.assign(paper.reset_index(drop=True), model)
    assert (out["cluster"].to_numpy() == km.labels_ + 1).all()
