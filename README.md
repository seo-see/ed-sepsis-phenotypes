# ED sepsis phenotypes

[![Paper](https://img.shields.io/badge/Paper-Shock-blue)](https://doi.org/10.1097/SHK.0000000000002921)

Phenotype model and code for:

> Seo J, Oh N, Suh GY, Lim CM, Cha WC, Ko RE. Phenotyping Sepsis at Emergency Department Presentation Using Early Clinical Data: A Multicenter Cohort Study. *Shock*. 2027;67(1):64–77. doi:[10.1097/SHK.0000000000002921](https://doi.org/10.1097/SHK.0000000000002921)
>
> PubMed: [42551418](https://pubmed.ncbi.nlm.nih.gov/42551418/) · PMC: [PMC13860749](https://pmc.ncbi.nlm.nih.gov/articles/PMC13860749/) · Supplementary material: <https://links.lww.com/SHK/C950>

The model assigns patients who meet Sepsis-3 criteria at emergency department (ED) evaluation to one of six phenotypes (A–F). It uses nine routinely collected variables: age, sex, Clinical Frailty Scale, systolic blood pressure, respiratory rate, heart rate, body temperature, mental status, and lactate. It was developed by k-means clustering in the Korean Sepsis Alliance (KSA) 3 cohort (2019–2021, n = 9,430) and evaluated for temporal reproducibility in KSA 5 (2022–2023, n = 7,184).

## Contents

| Path | Description |
|---|---|
| `model/phenotype_model.json` | Model parameters: standardization means and scales, seven cluster centroids, and the cluster-to-phenotype mapping |
| `build_phenotype_model.py` | Builds the model from the KSA 3 registry export: cohort selection, the nine features, standardization, k-means (k = 7), and the cluster-number diagnostics. `--check` compares the result with `model/phenotype_model.json` |
| `assign_phenotype.py` | Assigns phenotypes to new patients from a CSV file; `--soft` adds the soft-assignment probabilities from the Supplementary Methods |
| `docs/variables.md` | Input variables, units, coding, and the corresponding KSA registry fields |
| `examples/synthetic_patients.csv` | Seven synthetic patients, one near each cluster centroid (not real patient data) |
| `tests/` | Checks of the model-building and assignment code on synthetic data (`python -m pytest tests/`) |

## Quick start

```bash
pip install -r requirements.txt
python assign_phenotype.py examples/synthetic_patients.csv
```

The output adds three columns to the input: `cluster` (1–7), `phenotype` (A–F), and `distance` (Euclidean distance to the assigned centroid in standardized units). Rows with a missing input are not assigned.

From Python:

```python
import pandas as pd
from assign_phenotype import assign

result = assign(pd.read_csv("my_patients.csv"))
```

## How the model was built

`build_phenotype_model.py` reproduces the model from the KSA 3 registry export (data access required; see Data availability):

```bash
pip install -r requirements-build.txt
KSA_REGISTRY_PASSWORD=... python build_phenotype_model.py --registry KSA3.xlsx \
    --check model/phenotype_model.json --diagnostics
```

1. Development cohort: sepsis recognized in the ED (`SCR01` = 1), lactate recorded, and initial SBP, RR, HR, and BT recorded (11,981 → 9,808 → 9,511 → 9,430 patients).
2. Mental status is altered when `SCR02_2c` > 0 (altered or not assessable). Other variables are used as recorded; registry field names are in `docs/variables.md`.
3. The nine variables are standardized, and k-means is fitted with k = 7 (k-means++, 10 initializations, random state 42).
4. With `--diagnostics`, k-means is also fitted for k = 2–15. The elbow of the within-cluster sum of squares, taken as the k farthest from the line joining k = 2 and k = 15, is at k = 7.

Run on the KSA 3 export, the script reproduces `model/phenotype_model.json` (standardization, centroids, and cluster sizes) and the original cluster assignment of all 9,430 patients. Outcomes are not used in building the model.

## How assignment works

1. Each variable is standardized with the development-cohort mean and standard deviation.
2. The patient is assigned to the nearest of the seven k-means centroids (Euclidean distance).
3. Clusters map to phenotypes; clusters 2 and 3, which differed mainly by sex, together form phenotype B.

This reproduces the cluster assignments of the original scikit-learn model for all 9,430 development-cohort patients.

With `--soft`, the script also returns the probability of each phenotype, P(k | x) = softmax(−β‖x − c_k‖²) over the six phenotype centroids (β = 1), and the assignment entropy, as described in the Supplementary Methods. `python assign_phenotype.py --check-examples` checks the two worked examples in the supplement. The hard assignment always uses the seven k-means centroids. Near the B/C boundary the most probable phenotype can differ from it, because the merged phenotype B centroid lies between the two sex-specific cluster centroids.

## Phenotypes

Presenting characteristics in the KSA 3 development cohort (medians), as reported in the paper.

| Phenotype | Share of cohort | Presenting profile |
|---|---|---|
| A | 12.7% | Younger (56 years), low frailty (CFS 3), high heart rate (122/min), elevated temperature (38.3 °C) |
| B | 38.8% | Altered mental status in all patients, high frailty (CFS 7) |
| C | 14.0% | Highest systolic blood pressure (148 mmHg) |
| D | 8.2% | High respiratory rate (35/min) and heart rate (130/min) |
| E | 6.2% | Hypotension (SBP 80 mmHg), severe hyperlactatemia (12.3 mmol/L), hypothermia (36.1 °C) |
| F | 20.1% | Alert, CFS 5; vital signs and lactate similar to B |

## Intended use and limitations

- The phenotypes are a prognostic staging signal for patients already recognized as septic at ED evaluation. They are not a triage-screening tool and do not replace clinical sepsis recognition.
- The paper interprets the phenotypes as cross-sectional signatures along a continuous severity spectrum, not as discrete biological subtypes. The intermediate phenotypes (B, D) were less stable on bootstrap resampling than the extreme-severity phenotypes (A, E, F).
- The model was developed in a Korean registry and has not been validated in other healthcare systems. It has not been evaluated prospectively and is not intended for clinical decision-making.

## Data availability

The KSA dataset is not publicly available because of privacy and ethical restrictions. It is available from the Korean Sepsis Alliance upon reasonable request; see the Availability of Data and Material statement in the paper. This repository contains no patient-level data.

## Citation

If you use this model or code, please cite the paper above. Citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)).
