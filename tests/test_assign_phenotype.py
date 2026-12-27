"""Basic checks for assign_phenotype.py. Run with: python -m pytest tests/"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import assign_phenotype as ap  # noqa: E402


def test_model_structure():
    m = ap.load_model()
    assert len(m["features"]) == 9
    assert np.asarray(m["cluster_centers_standardized"]).shape == (7, 9)
    assert sorted(set(m["cluster_to_phenotype"].values())) == list("ABCDEF")
    assert sum(c["n_development"] for c in m["clusters"]) == 9430


def test_synthetic_examples():
    df = pd.read_csv(ROOT / "examples" / "synthetic_patients.csv")
    out = ap.assign(df)
    assert out["cluster"].tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert out["phenotype"].tolist() == ["A", "B", "B", "C", "D", "E", "F"]


def test_missing_input_not_assigned():
    df = pd.read_csv(ROOT / "examples" / "synthetic_patients.csv").head(2)
    df.loc[0, "lactate"] = np.nan
    out = ap.assign(df)
    assert pd.isna(out.loc[0, "phenotype"])
    assert pd.isna(out.loc[0, "cluster"])
    assert out.loc[1, "phenotype"] == "B"


def test_coding_warnings():
    df = pd.read_csv(ROOT / "examples" / "synthetic_patients.csv").head(1)
    df.loc[0, "sex"] = 2
    assert any("sex" in w for w in ap.check_inputs(df, ap.load_model()))


def test_soft_assignment_worked_examples():
    """Supplementary Methods worked examples (probabilities printed to 4 dp)."""
    m = ap.load_model()
    for inputs, expected in ap.WORKED_EXAMPLES:
        p = ap.soft_assign(pd.DataFrame([inputs]), m).iloc[0]
        for ph, v in expected.items():
            assert abs(p[f"p_{ph}"] - v) <= 2e-4
