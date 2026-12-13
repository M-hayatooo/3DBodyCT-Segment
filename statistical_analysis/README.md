# Statistical analysis code: CT-derived visceral fat volume and waist circumference in a Japanese health-screening cohort

This directory contains the statistical analysis scripts for the manuscript
"Age-related differences in CT-derived visceral fat volume and its association with
waist circumference in a Japanese health-screening cohort".

The scripts start from the analysis dataset (examination–CT pairs after linkage of
health-checkup records and CT-derived measurements) and produce the tables and figures
reported in the manuscript.

Code for the segmentation model, participant-grouped five-fold cross-validation
(Table 2, Figure 1), training, and inference is in the root of this repository
(see the top-level README).

## Data availability

The individual-level data are not included because they contain sensitive health-checkup
and CT imaging data and are subject to privacy, ethical, and institutional restrictions
(see the Data availability statement of the manuscript). The expected input files and
columns are described below so that the code can be inspected and run on data with the
same structure.

## Requirements

- Python 3.13.1
- Packages listed in `requirements.txt`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Copy `config.example.toml` to `config.toml` and set the paths to the input files.

| Config key | Content | Used by |
|---|---|---|
| `analysis_dataset` | One row per examination–CT pair (3,608 rows): participant ID, sex, age, health-checkup variables, CT date, CT-derived VAT and SAT volumes, umbilical-level visceral fat area, institution | all scripts |
| `slice_measurements` | Single-slice VAT areas at L1–L5 for each CT | 02 |
| `all_ct_measurements` | CT-derived fat volumes for all processed 2023 CT examinations | 07 |
| `scan_parameters` | DICOM-derived acquisition and reconstruction parameters (one record per series) | 06 |
| `scan_parameters_private` | Updated DICOM extract including private reconstruction tags | 06 |

Each script documents the columns it requires in its header docstring.

## Scripts and manuscript items

| Script | Manuscript items |
|---|---|
| `01_age_sex_descriptives.py` | Table 1, Figure 2, Supplementary Tables S9 and S10 |
| `02_correlations_bootstrap.py` | Tables 3, 4, and 5; Supplementary Table S3 |
| `03_discordance_figures.py` | Figures 3 and 4; Supplementary Figures S2 and S4 |
| `04_discordance_thresholds.py` | Supplementary Tables S4 and S5; Supplementary Figure S3 |
| `05_age_vat_regression.py` | Supplementary Table S2; Supplementary Figure S1 |
| `06_scan_parameters.py` | Supplementary Table S1 |
| `07_selection_bias.py` | Supplementary Tables S6, S7, and S8 |
| `common.py` | Shared helpers (configuration, ID/date handling, cluster bootstrap, discordance score) |

Run each script from this directory (`statistical_analysis/`):

```bash
python 02_correlations_bootstrap.py --config config.toml
```

Outputs (CSV tables, PNG/PDF figures) are written to `outputs/<script name>/`
unless `--out-dir` is given. Output tables contain aggregate values only.

## Notes

- **Unit of analysis.** Each row of the analysis dataset is an examination–CT pair.
  Some participants contributed more than one pair; repeated pairs are retained.
- **Confidence intervals for correlations.** Participant-level cluster bootstrap
  (5,000 replicates, percentile method). A single random generator with seed 20261127 is
  used in a fixed order (Table 3, Supplementary Table S3, Table 4), which reproduces the
  published intervals.
- **VAT–WC discordance.** Within each sex, VAT volume and WC are z-standardized,
  D = zVAT − zWC is standardized again, and scores beyond ±1.5 (±1.0 and ±2.0 in the
  sensitivity analysis) define the discordant groups; boundary values are concordant.
- **Table 4.** Examinations without an umbilical-level measurement (health-check CT not
  performed) are excluded from all levels so that every level uses the same examinations.
