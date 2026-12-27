#!/usr/bin/env python3
"""Build the ED sepsis phenotype model from the KSA 3 registry export.

This is the model-building path of the paper, end to end:

1. Development cohort. Patients whose sepsis was recognized in the emergency
   department (registry field SCR01 == 1), with a recorded lactate and complete
   initial vital signs (systolic blood pressure, respiratory rate, heart rate,
   body temperature). In the KSA 3 export this gives
   11,981 -> 9,808 -> 9,511 -> 9,430 patients.
2. Nine features (registry fields in parentheses): age (Age), sex (SEX,
   1 = male, 2 = female), Clinical Frailty Scale (CFScore), SBP (IVS_SBP),
   RR (IVS_RR), HR (IVS_HR), BT (IVS_BT), mental status (SCR02_2c > 0, i.e.
   altered or not assessable), and lactate (Lactate).
3. Standardization to z-scores (population standard deviation) and k-means
   with k = 7 (k-means++ initialization, n_init = 10, random_state = 42) on
   the rows in registry order.
4. Number of clusters (--diagnostics): k-means for k = 2..15. The elbow is the
   k whose within-cluster sum of squares lies farthest from the straight line
   joining k = 2 and k = 15. Silhouette, Calinski-Harabasz, and Davies-Bouldin
   indices are reported alongside.
5. Clusters 2 and 3, which differ mainly by sex, form phenotype B. Clusters are
   numbered 1-7 as in the paper; scikit-learn labels are 0-6.

The output is the model file used by assign_phenotype.py. It holds model
parameters and cluster sizes only. Patient-level assignments are written only
when --assignments-out is given; keep that file with the source data.

Usage:
    python build_phenotype_model.py --registry KSA3.xlsx --out model.json \
        [--check model/phenotype_model.json] [--diagnostics]

An encrypted .xlsx export is opened with msoffcrypto-tool, using the password
in the environment variable named by --password-env (default
KSA_REGISTRY_PASSWORD). The registry can also be given as .csv or .parquet.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REGISTRY_FEATURES = ["Age", "SEX", "CFScore", "IVS_SBP", "IVS_RR", "IVS_HR",
                     "IVS_BT", "MentalChange", "Lactate"]
VITALS = ["IVS_SBP", "IVS_RR", "IVS_HR", "IVS_BT"]
FEATURES = [
    {"name": "age", "label": "Age", "unit": "years"},
    {"name": "sex", "label": "Sex", "unit": "0 = male, 1 = female"},
    {"name": "cfs", "label": "Clinical Frailty Scale", "unit": "points (1-9)"},
    {"name": "sbp", "label": "Systolic blood pressure", "unit": "mmHg"},
    {"name": "rr", "label": "Respiratory rate", "unit": "breaths/min"},
    {"name": "hr", "label": "Heart rate", "unit": "beats/min"},
    {"name": "bt", "label": "Body temperature", "unit": "degrees Celsius"},
    {"name": "mental_status", "label": "Mental status",
     "unit": "0 = usual, 1 = altered or unconscious"},
    {"name": "lactate", "label": "Lactate", "unit": "mmol/L"},
]
SEX_INDEX = 1  # registry codes sex 1/2; the published model uses 0/1
N_CLUSTERS = 7
KMEANS_PARAMS = {"n_clusters": N_CLUSTERS, "init": "k-means++", "n_init": 10,
                 "random_state": 42}
CLUSTER_TO_PHENOTYPE = {"1": "A", "2": "B", "3": "B", "4": "C", "5": "D",
                        "6": "E", "7": "F"}


def read_registry(path: str | Path, password_env: str = "KSA_REGISTRY_PASSWORD",
                  sheet: str | None = None) -> pd.DataFrame:
    """Read a registry export (.xlsx, optionally encrypted; .csv; .parquet)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix not in (".xlsx", ".xlsm"):
        raise ValueError(f"unsupported registry format: {path.suffix}")
    data = path.read_bytes()
    try:
        import msoffcrypto
    except ImportError:
        msoffcrypto = None
    if msoffcrypto is not None:
        office = msoffcrypto.OfficeFile(io.BytesIO(data))
        if office.is_encrypted():
            password = os.environ.get(password_env)
            if not password:
                raise SystemExit(f"{path.name} is encrypted; set {password_env}")
            buf = io.BytesIO()
            office.load_key(password=password)
            office.decrypt(buf)
            data = buf.getvalue()
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=sheet)
    if isinstance(sheets, dict):  # no sheet given: use the largest sheet
        return max(sheets.values(), key=len)
    return sheets


def select_cohort(registry: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Apply the development-cohort criteria. Returns the cohort (registry row
    order kept) and the patient count after each step."""
    needed = ["SCR01", "Lactate", "SCR02_2c", "Age", "SEX", "CFScore", *VITALS]
    missing = [c for c in needed if c not in registry.columns]
    if missing:
        raise ValueError(f"registry is missing columns: {', '.join(missing)}")
    df = registry.copy()
    for col in needed:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    flow = [("registry export", len(df))]
    df = df[df["SCR01"] == 1]
    flow.append(("sepsis recognized in the ED (SCR01 = 1)", len(df)))
    df = df.dropna(subset=["Lactate"])
    flow.append(("lactate recorded", len(df)))
    df = df.dropna(subset=VITALS)
    flow.append(("initial SBP, RR, HR, and BT recorded", len(df)))
    incomplete = df[["Age", "SEX", "CFScore", "SCR02_2c"]].isna().any(axis=1)
    if incomplete.any():
        raise ValueError(f"{int(incomplete.sum())} cohort rows lack age, sex, CFS, "
                         "or mental status; the published cohort had none")
    return df, flow


def derive_features(cohort: pd.DataFrame) -> pd.DataFrame:
    """Return the nine model features in registry units and coding."""
    out = cohort.copy()
    # SCR02_2c: 0 = no, 1 = altered, 2 = not assessable; 1 and 2 count as altered.
    out["MentalChange"] = (out["SCR02_2c"] > 0).astype(int)
    return out[REGISTRY_FEATURES].astype(float)


def standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-scores with the population standard deviation (as StandardScaler)."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    return (x - mean) / scale, mean, scale


def fit_kmeans(z: np.ndarray, k: int = N_CLUSTERS):
    from sklearn.cluster import KMeans

    params = dict(KMEANS_PARAMS, n_clusters=k)
    return KMeans(**params).fit(z)


def k_diagnostics(z: np.ndarray, k_values=range(2, 16)) -> pd.DataFrame:
    """Within-cluster sum of squares and internal indices for each k, with the
    elbow (largest distance from the chord joining the first and last k)."""
    from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                                 silhouette_score)

    rows = []
    for k in k_values:
        km = fit_kmeans(z, k)
        rows.append({"k": k, "wcss": km.inertia_,
                     "silhouette": silhouette_score(z, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(z, km.labels_),
                     "davies_bouldin": davies_bouldin_score(z, km.labels_)})
    table = pd.DataFrame(rows)
    k = table["k"].to_numpy(float)
    w = table["wcss"].to_numpy(float)
    chord = np.array([k[-1] - k[0], w[-1] - w[0]])
    table["distance_to_chord"] = (np.abs(chord[1] * (k - k[0]) - chord[0] * (w - w[0]))
                                  / np.hypot(*chord))
    table["elbow"] = table["distance_to_chord"] == table["distance_to_chord"].max()
    return table


def model_dict(mean: np.ndarray, scale: np.ndarray, kmeans, n: int) -> dict:
    """Model file in the format read by assign_phenotype.py."""
    import sklearn

    mean = mean.astype(float).copy()
    mean[SEX_INDEX] -= 1.0  # shift the sex mean so 0/1 input gives the same z-scores
    sizes = np.bincount(kmeans.labels_, minlength=kmeans.n_clusters).tolist()
    return {
        "name": "ED sepsis phenotype model (k-means, KSA 3 development cohort)",
        "reference": "Seo J, Oh N, Suh GY, Lim CM, Cha WC, Ko RE. Shock. 2027;67(1):64-77. "
                     "doi:10.1097/SHK.0000000000002921",
        "development_cohort": {"source": "Korean Sepsis Alliance (KSA) 3, 2019-2021", "n": int(n)},
        "algorithm": {"method": "k-means", "n_clusters": int(kmeans.n_clusters),
                      "init": KMEANS_PARAMS["init"], "n_init": KMEANS_PARAMS["n_init"],
                      "random_state": KMEANS_PARAMS["random_state"],
                      "distance": "Euclidean on standardized features",
                      "fitted_with": f"scikit-learn {sklearn.__version__}"},
        "features": FEATURES,
        "standardization": {"mean": mean.tolist(), "scale": scale.astype(float).tolist()},
        "cluster_centers_standardized": kmeans.cluster_centers_.astype(float).tolist(),
        "clusters": [{"cluster": i + 1, "phenotype": CLUSTER_TO_PHENOTYPE[str(i + 1)],
                      "n_development": sizes[i]} for i in range(kmeans.n_clusters)],
        "cluster_to_phenotype": CLUSTER_TO_PHENOTYPE,
        "notes": "Clusters are numbered 1-7 as in the paper. Clusters 2 (all male) and "
                 "3 (all female) were merged into phenotype B.",
    }


def compare_models(new: dict, ref: dict, tol: float = 1e-8) -> list[str]:
    """Differences between two model files beyond numerical tolerance."""
    diffs = []
    for key in ("mean", "scale"):
        d = np.abs(np.subtract(new["standardization"][key], ref["standardization"][key])).max()
        if d > tol:
            diffs.append(f"standardization {key}: max difference {d:.3g}")
    d = np.abs(np.subtract(new["cluster_centers_standardized"],
                           ref["cluster_centers_standardized"])).max()
    if d > tol:
        diffs.append(f"cluster centers: max difference {d:.3g}")
    sizes_new = [c["n_development"] for c in new["clusters"]]
    sizes_ref = [c["n_development"] for c in ref["clusters"]]
    if sizes_new != sizes_ref:
        diffs.append(f"cluster sizes {sizes_new} vs {sizes_ref}")
    if new["cluster_to_phenotype"] != ref["cluster_to_phenotype"]:
        diffs.append("cluster-to-phenotype mapping differs")
    return diffs


def build(registry: pd.DataFrame):
    """Cohort, features, standardization, and k-means. Returns
    (cohort, features, z, mean, scale, kmeans, flow)."""
    cohort, flow = select_cohort(registry)
    feats = derive_features(cohort)
    z, mean, scale = standardize(feats.to_numpy())
    kmeans = fit_kmeans(z)
    return cohort, feats, z, mean, scale, kmeans, flow


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True, help="KSA 3 registry export (.xlsx, .csv, .parquet)")
    ap.add_argument("--sheet", help="worksheet name (default: the largest sheet)")
    ap.add_argument("--password-env", default="KSA_REGISTRY_PASSWORD",
                    help="environment variable holding the .xlsx password")
    ap.add_argument("--out", help="write the model file here")
    ap.add_argument("--check", help="compare with an existing model file; exit 1 on a difference")
    ap.add_argument("--diagnostics", action="store_true",
                    help="also fit k = 2..15 and print the cluster-number diagnostics")
    ap.add_argument("--assignments-out",
                    help="write patient-level cluster and phenotype assignments (patient data)")
    a = ap.parse_args(argv)

    registry = read_registry(a.registry, a.password_env, a.sheet)
    cohort, feats, z, mean, scale, kmeans, flow = build(registry)
    for step, n in flow:
        print(f"{n:>7,}  {step}")
    model = model_dict(mean, scale, kmeans, len(feats))
    print("cluster sizes (1-7):", [c["n_development"] for c in model["clusters"]])

    if a.diagnostics:
        table = k_diagnostics(z)
        print(table.round(4).to_string(index=False))
        print("elbow at k =", int(table.loc[table["elbow"], "k"].iloc[0]))

    if a.out:
        Path(a.out).write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
        print("wrote", a.out)

    if a.assignments_out:
        clusters = kmeans.labels_ + 1
        out = pd.DataFrame({"cluster": clusters,
                            "phenotype": [CLUSTER_TO_PHENOTYPE[str(c)] for c in clusters]},
                           index=cohort.index)
        if "SubjectNo" in cohort.columns:
            out.insert(0, "SubjectNo", cohort["SubjectNo"].to_numpy())
        out.join(feats).to_csv(a.assignments_out, index=False)
        print("wrote patient-level assignments to", a.assignments_out)

    if a.check:
        ref = json.loads(Path(a.check).read_text(encoding="utf-8"))
        diffs = compare_models(model, ref)
        if diffs:
            print("differs from", a.check)
            for d in diffs:
                print("  " + d)
            return 1
        print("matches", a.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
