#!/usr/bin/env python3
"""Assign ED sepsis phenotypes (A-F) using the published k-means model.

The model standardizes nine ED-presentation variables, assigns each patient to
the nearest of seven cluster centroids (Euclidean distance), and maps the
seven clusters to six phenotypes (clusters 2 and 3 form phenotype B).

Optionally (--soft) it also reports the centroid-based soft assignment from the
Supplementary Methods: P(k | x) = softmax_k(-beta * ||x - c_k||^2) over the six
phenotype centroids c_A..c_F (beta = 1 by default), plus the assignment entropy
H(x) = -sum_k P(k | x) log P(k | x) (natural log). The phenotype B centroid is
the size-weighted mean of the cluster 2 and cluster 3 centroids. The hard
assignment (cluster, phenotype) is always the 7-centroid k-means rule; near the
B/C boundary the soft argmax can differ from it, because merging clusters 2
and 3 moves the B centroid away from either sex-specific cluster centroid.

Usage:
    python assign_phenotype.py input.csv -o output.csv [--soft] [--beta 1.0]

The input CSV needs these columns (units and coding in docs/variables.md):
    age, sex, cfs, sbp, rr, hr, bt, mental_status, lactate

Rows with a missing value in any of the nine variables are not assigned; the
model was developed on complete cases.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL = Path(__file__).resolve().parent / "model" / "phenotype_model.json"


def load_model(path: str | Path = DEFAULT_MODEL) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def feature_names(model: dict) -> list[str]:
    return [f["name"] for f in model["features"]]


def check_inputs(df: pd.DataFrame, model: dict) -> list[str]:
    """Return warnings for values outside the coding described in the paper."""
    warnings = []
    missing = [c for c in feature_names(model) if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    for col in ("sex", "mental_status"):
        bad = df[col].notna() & ~df[col].isin([0, 1])
        if bad.any():
            warnings.append(f"{col}: {int(bad.sum())} row(s) not coded 0/1")
    bad = df["cfs"].notna() & ~df["cfs"].between(1, 9)
    if bad.any():
        warnings.append(f"cfs: {int(bad.sum())} row(s) outside 1-9")
    return warnings


def assign(df: pd.DataFrame, model: dict | None = None) -> pd.DataFrame:
    """Return a DataFrame with columns cluster (1-7), phenotype (A-F) and
    distance (Euclidean distance to the assigned centroid, standardized units).
    Rows with missing inputs are left empty (NA)."""
    model = model or load_model()
    cols = feature_names(model)
    x = df[cols].astype(float).to_numpy()
    mean = np.asarray(model["standardization"]["mean"])
    scale = np.asarray(model["standardization"]["scale"])
    centers = np.asarray(model["cluster_centers_standardized"])

    z = (x - mean) / scale
    dist = np.sqrt(((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
    complete = ~np.isnan(x).any(axis=1)

    nearest = np.full(len(df), np.nan)
    nearest_dist = np.full(len(df), np.nan)
    nearest[complete] = dist[complete].argmin(axis=1) + 1
    nearest_dist[complete] = dist[complete].min(axis=1)

    mapping = model["cluster_to_phenotype"]
    phenotype = [mapping[str(int(c))] if not np.isnan(c) else None for c in nearest]
    return pd.DataFrame(
        {"cluster": pd.array(nearest, dtype="Int64"), "phenotype": phenotype, "distance": nearest_dist},
        index=df.index,
    )


PHENOTYPES = ("A", "B", "C", "D", "E", "F")


def phenotype_centroids(model: dict) -> np.ndarray:
    """Six phenotype centroids (rows A-F) in standardized space.

    Each phenotype centroid is the size-weighted mean of the k-means cluster
    centroids mapped to it (only phenotype B has two clusters, 2 and 3); the
    weights are the development-cohort cluster sizes stored in the model JSON.
    """
    centers = np.asarray(model["cluster_centers_standardized"], dtype=float)
    sizes = {int(c["cluster"]): float(c["n_development"]) for c in model["clusters"]}
    mapping = model["cluster_to_phenotype"]
    rows = []
    for ph in PHENOTYPES:
        clusters = sorted(int(c) for c, p in mapping.items() if p == ph)
        w = np.array([sizes[c] for c in clusters])
        rows.append((centers[[c - 1 for c in clusters]] * w[:, None]).sum(axis=0) / w.sum())
    return np.vstack(rows)


def soft_assign(df: pd.DataFrame, model: dict | None = None, beta: float = 1.0) -> pd.DataFrame:
    """Return P(A)..P(F) and the assignment entropy for each row.

    P(k | x) = exp(-beta * ||z - c_k||^2) / sum_j exp(-beta * ||z - c_j||^2),
    with z the standardized input and c_k the phenotype centroids from
    phenotype_centroids(). Rows with missing inputs are left empty (NaN).
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    model = model or load_model()
    cols = feature_names(model)
    x = df[cols].astype(float).to_numpy()
    mean = np.asarray(model["standardization"]["mean"])
    scale = np.asarray(model["standardization"]["scale"])
    z = (x - mean) / scale
    c = phenotype_centroids(model)

    d2 = ((z[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
    logits = -beta * d2
    logits -= np.nanmax(logits, axis=1, keepdims=True)  # numerical stability
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    complete = ~np.isnan(x).any(axis=1)
    p[~complete] = np.nan
    entropy[~complete] = np.nan

    out = pd.DataFrame(p, columns=[f"p_{ph}" for ph in PHENOTYPES], index=df.index)
    out["entropy"] = entropy
    return out


# Worked examples from the Supplementary Methods (sex in 0/1 coding:
# registry SEX - 1). The supplement prints probabilities rounded to 4 dp; the
# tolerance only absorbs that rounding.
WORKED_EXAMPLES = [
    ({"age": 75, "sex": 0, "cfs": 7, "sbp": 136, "rr": 22, "hr": 87, "bt": 36.6,
      "mental_status": 1, "lactate": 0.3},
     {"A": 0.0000, "B": 0.4991, "C": 0.5003, "D": 0.0000, "E": 0.0000, "F": 0.0006}),
    ({"age": 71, "sex": 0, "cfs": 7, "sbp": 90, "rr": 24, "hr": 121, "bt": 36.9,
      "mental_status": 1, "lactate": 12.4},
     {"A": 0.0000, "B": 0.0001, "C": 0.0000, "D": 0.0002, "E": 0.9997, "F": 0.0000}),
]


def check_worked_examples(model: dict | None = None, tol: float = 0.0001) -> pd.DataFrame:
    """Compare soft_assign() with the supplement's worked examples (beta = 1)."""
    model = model or load_model()
    inputs = pd.DataFrame([ex for ex, _ in WORKED_EXAMPLES])
    got = soft_assign(inputs, model, beta=1.0)
    hard = assign(inputs, model)
    rows = []
    for i, (_, expected) in enumerate(WORKED_EXAMPLES):
        for ph in PHENOTYPES:
            rows.append({"example": i + 1, "phenotype": ph, "published": expected[ph],
                         "computed": round(float(got.iloc[i][f"p_{ph}"]), 4),
                         "kmeans_hard": hard.iloc[i]["phenotype"]})
    res = pd.DataFrame(rows)
    res["abs_diff"] = (res["published"] - res["computed"]).abs().round(4)
    res["ok"] = res["abs_diff"] <= tol
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", nargs="?", help="CSV with the nine input variables")
    p.add_argument("-o", "--output", help="output CSV (default: print to stdout)")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="model parameter JSON")
    p.add_argument("--soft", action="store_true",
                   help="also output soft-assignment probabilities p_A..p_F and entropy")
    p.add_argument("--beta", type=float, default=1.0, help="soft-assignment bandwidth (default 1)")
    p.add_argument("--check-examples", action="store_true",
                   help="compare against the Supplementary Methods worked examples and exit")
    args = p.parse_args(argv)

    model = load_model(args.model)
    if args.check_examples:
        res = check_worked_examples(model)
        print(res.to_string(index=False))
        return 0 if res["ok"].all() else 1
    if args.input is None:
        p.error("input is required unless --check-examples is given")
    df = pd.read_csv(args.input)
    for w in check_inputs(df, model):
        print(f"warning: {w}", file=sys.stderr)
    parts = [df, assign(df, model)]
    if args.soft:
        parts.append(soft_assign(df, model, beta=args.beta))
    out = pd.concat(parts, axis=1)
    n_missing = int(out["phenotype"].isna().sum())
    if n_missing:
        print(f"warning: {n_missing} row(s) not assigned because of missing inputs", file=sys.stderr)
    if args.output:
        out.to_csv(args.output, index=False)
    else:
        out.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
