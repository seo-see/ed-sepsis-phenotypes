# Input variables

All nine variables are taken at the initial ED assessment. The model was developed on complete cases, so every variable is required.

| Column | Variable (as in the paper) | Unit / coding | KSA registry field |
|---|---|---|---|
| `age` | Age | years | `Age` |
| `sex` | Sex | 0 = male, 1 = female | `SEX` (1 = male, 2 = female) |
| `cfs` | Clinical Frailty Scale (CFS) | points, 1–9 | `CFScore` |
| `sbp` | Systolic blood pressure (SBP) | mmHg | `IVS_SBP` |
| `rr` | Respiratory rate (RR) | breaths/min | `IVS_RR` |
| `hr` | Heart rate (HR) | beats/min | `IVS_HR` |
| `bt` | Body temperature (BT) | °C | `IVS_BT` |
| `mental_status` | Mental status | 0 = usual, 1 = altered or unconscious | `MentalChange` (derived: `SCR02_2c` > 0, where `SCR02_2c` is 0 = no, 1 = altered, 2 = not assessable) |
| `lactate` | Lactate | mmol/L | `Lactate` |

The KSA registry codes sex as 1/2. The model parameters in `model/phenotype_model.json` use the 0/1 coding shown in Figure 3 of the paper. Standardization removes the offset, so the standardized values and the assignments are the same under either coding.

## Clusters and phenotypes

k-means produced seven clusters, numbered 1–7 as in the paper. Clusters 2 (all male) and 3 (all female) had comparable clinical features and 7-day mortality, so they were merged into phenotype B.

| Cluster | Phenotype | Development cohort n |
|---|---|---|
| 1 | A | 1,202 |
| 2 | B | 1,827 |
| 3 | B | 1,834 |
| 4 | C | 1,322 |
| 5 | D | 769 |
| 6 | E | 584 |
| 7 | F | 1,892 |
