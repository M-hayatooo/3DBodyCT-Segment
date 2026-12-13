"""Assessment of potential selection bias (Supplementary Tables S6-S8).

Outputs
-------
- Supplementary Table S6: included vs unselected CT examinations in the 2023 source dataset
  (examination level; mean +/- SD and absolute standardized mean differences, no tests).
- Supplementary Table S7: included vs excluded women in the 2023 CT population (participant level).
- Supplementary Table S8: included vs excluded men in the 2023 CT population (participant level).
  Participant-level comparisons report mean +/- SD, unadjusted Welch t-test p values, and |SMD|.
- Detailed numeric CSVs (group summaries and comparisons) for the tables above.

Inputs (config.toml, [paths])
-----------------------------
- all_ct_measurements: all processed CT examinations, one row per CT.
  Columns: PatientID, StudyDate (CT date), Sex (男/女), Age (e.g. "056Y"), Visceral_Volume, Subcutaneous_Volume (mm^3).
- analysis_dataset: examination-CT pairs in the final analysis.
  Columns: PatientID, StudyDate (health-checkup date), StudyDate_fat (CT date), date_diff_days,
  Visceral_Volume, Subcutaneous_Volume.

Definitions
-----------
The source population is restricted to CT examinations acquired in 2023 (by CT date).
- Examination level: a CT is "included" if its (PatientID, CT date) appears in the analysis dataset;
  all other 2023 CTs are "unselected" (this may include other CTs of included participants).
- Participant level: a participant is "included" if they appear in the analysis dataset, otherwise
  "excluded". Fat volumes and age are averaged within participant over 2023 CTs only; sex is taken
  from the 2023 CTs (participants with inconsistent or unknown sex are not assigned to a sex stratum).
Fat volumes are converted from mm^3 to liters (divided by 10^6). SD is the sample SD (ddof=1).
SMD = (mean_included - mean_other) / sqrt((var_included + var_other) / 2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import common

CT_YEAR = 2023
MAX_INTERVAL_DAYS = 180
KEY = ["PatientID", "CT_date"]
SEX_MAP = {"M": "Male", "F": "Female", "男": "Male", "女": "Female", "MALE": "Male", "FEMALE": "Female"}
# column: (label, divisor)
METRICS = {
    "Visceral_Volume": ("Visceral fat volume (L)", 1e6),
    "Subcutaneous_Volume": ("Subcutaneous fat volume (L)", 1e6),
    "Total_Fat_Volume": ("Total fat volume (L)", 1e6),
    "Age_num": ("Age at CT (years)", 1),
}


def load_inputs(cfg):
    """Load the CT source data and the analysis dataset and check their linkage."""
    fat = pd.read_csv(cfg["all_ct_measurements"], encoding="utf-8-sig", dtype={"PatientID": str}, low_memory=False,
                      usecols=["PatientID", "StudyDate", "Sex", "Age", "Visceral_Volume", "Subcutaneous_Volume"])
    fat["PatientID"] = common.norm_id(fat["PatientID"])
    fat["CT_date"] = common.to_date(fat["StudyDate"])

    cohort = common.load_analysis_dataset(
        cfg, usecols=["PatientID", "StudyDate", "StudyDate_fat", "date_diff_days", "Visceral_Volume", "Subcutaneous_Volume"])
    checkup_date = common.to_date(cohort["StudyDate"])
    if fat["CT_date"].isna().any() or cohort["CT_date"].isna().any() or checkup_date.isna().any():
        raise ValueError("Missing or invalid CT/health-checkup dates.")
    if fat.duplicated(KEY).any():
        raise ValueError("Duplicate (PatientID, CT date) keys in the CT source data.")
    interval = (cohort["CT_date"] - checkup_date).abs().dt.days
    if not interval.eq(pd.to_numeric(cohort["date_diff_days"], errors="coerce")).all():
        raise ValueError("date_diff_days does not match the recomputed CT-checkup interval.")
    if not interval.le(MAX_INTERVAL_DAYS).all():
        raise ValueError(f"Analysis dataset contains pairs more than {MAX_INTERVAL_DAYS} days apart.")

    # Every CT in the analysis dataset must be present in the source with identical fat volumes.
    cov = cohort.merge(fat[KEY + ["Visceral_Volume", "Subcutaneous_Volume"]], on=KEY, how="left",
                       validate="many_to_one", indicator=True, suffixes=("_cohort", "_source"))
    if cov["_merge"].ne("both").any():
        raise ValueError("Some analysis-dataset CTs are absent from the CT source data.")
    for c in ["Visceral_Volume", "Subcutaneous_Volume"]:
        if not np.isclose(pd.to_numeric(cov[f"{c}_cohort"], errors="coerce"),
                          pd.to_numeric(cov[f"{c}_source"], errors="coerce"),
                          rtol=1e-8, atol=1e-6, equal_nan=True).all():
            raise ValueError(f"{c} differs between the analysis dataset and the CT source data.")

    fat["Sex_EN"] = fat["Sex"].astype("string").str.strip().str.upper().map(SEX_MAP).fillna("Unknown")
    age = pd.to_numeric(fat["Age"].astype("string").str.strip().str.upper().str.replace(r"Y$", "", regex=True),
                        errors="coerce")
    fat["Age_num"] = age.where(age.between(0, 120))
    for c in ["Visceral_Volume", "Subcutaneous_Volume"]:
        v = pd.to_numeric(fat[c], errors="coerce")
        fat[c] = v.where(np.isfinite(v) & v.ge(0))  # negative or non-finite values treated as missing
    fat["Total_Fat_Volume"] = fat["Visceral_Volume"] + fat["Subcutaneous_Volume"]

    # Restrict the source population to CTs acquired in 2023.
    if not cohort["CT_date"].dt.year.eq(CT_YEAR).all():
        raise ValueError(f"Analysis dataset contains CTs outside {CT_YEAR}.")
    fat = fat.loc[fat["CT_date"].dt.year.eq(CT_YEAR)].copy()
    selected_ct = pd.MultiIndex.from_frame(cohort[KEY].drop_duplicates())
    keys = pd.MultiIndex.from_frame(fat[KEY])
    if not selected_ct.isin(keys).all():
        raise ValueError(f"Some analysis-dataset CTs are absent from the {CT_YEAR} source population.")
    fat["CT_selected"] = keys.isin(selected_ct)
    fat["Group"] = np.where(fat["PatientID"].isin(set(cohort["PatientID"])), "Included", "Excluded")
    return fat, cohort


def smd(x: pd.Series, y: pd.Series) -> float:
    diff = x.mean() - y.mean()
    sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return diff / sd if sd > 0 else (0.0 if diff == 0 else np.nan)


def welch(x: pd.Series, y: pd.Series) -> dict:
    """Mean difference with Welch 95% CI and two-sided p value (unadjusted)."""
    x, y = x.dropna().to_numpy(), y.dropna().to_numpy()
    diff = x.mean() - y.mean()
    sx, sy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(sx + sy)
    df = (sx + sy) ** 2 / (sx ** 2 / (len(x) - 1) + sy ** 2 / (len(y) - 1))
    half = stats.t.ppf(0.975, df) * se
    return {"Mean_difference": diff, "CI95_lower": diff - half, "CI95_upper": diff + half,
            "P_Welch": 2 * stats.t.sf(abs(diff / se), df)}


def fmt_mean_sd(v: pd.Series) -> str:
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f} (n={len(v):,})"


def exam_level_table(fat: pd.DataFrame):
    """Supplementary Table S6: included vs unselected 2023 CT examinations (all participants)."""
    groups = {"Included CT": fat.loc[fat["CT_selected"]], "Unselected CT": fat.loc[~fat["CT_selected"]]}
    rows, detail = [], []
    for col, (label, scale) in METRICS.items():
        vals = {g: d[col].dropna() / scale for g, d in groups.items()}
        s = smd(*vals.values())
        rows.append([label, *[fmt_mean_sd(v) for v in vals.values()], f"{abs(s):.3f}"])
        for g, v in vals.items():
            detail.append({"Metric": col, "Group": g, "N_CT": len(groups[g]), "N_valid_CT": len(v),
                           "Mean": v.mean(), "SD": v.std(ddof=1), "Median": v.median(),
                           "Q1": v.quantile(0.25), "Q3": v.quantile(0.75), "SMD": s})
    # Proportion of men among CTs with known sex.
    props, cells = [], []
    for g, d in groups.items():
        known = int(d["Sex_EN"].isin(["Male", "Female"]).sum())
        male = int(d["Sex_EN"].eq("Male").sum())
        props.append(male / known)
        cells.append(f"{male:,} / {known:,} ({male / known * 100:.1f}%)")
    p1, p2 = props
    s = (p1 - p2) / np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    rows.append(["Male CT examinations, n / known-sex CTs (%)", *cells, f"{abs(s):.3f}"])
    detail.append({"Metric": "Male_proportion", "Group": "Included CT - Unselected CT", "Mean": p1 - p2, "SMD": s})
    n = {g: len(d) for g, d in groups.items()}
    table = pd.DataFrame(rows, columns=["Characteristic", f"Included CT (n={n['Included CT']:,})",
                                        f"Unselected CT (n={n['Unselected CT']:,})", "|SMD|"])
    return table, pd.DataFrame(detail)


def participant_level_tables(fat: pd.DataFrame):
    """Supplementary Tables S7 (women) and S8 (men): included vs excluded participants."""
    pdata = fat.groupby("PatientID", sort=False)[list(METRICS)].mean()
    pdata["Group"] = fat.groupby("PatientID", sort=False)["Group"].first()
    pdata["Sex_EN"] = fat.groupby("PatientID", sort=False)["Sex_EN"].agg(
        lambda v: v.iloc[0] if v.nunique() == 1 else "Unknown")
    tables, detail = {}, []
    for sex in ["Female", "Male"]:
        sub = pdata.loc[pdata["Sex_EN"].eq(sex)]
        inc, exc = sub.loc[sub["Group"].eq("Included")], sub.loc[sub["Group"].eq("Excluded")]
        rows = []
        for col, (label, scale) in METRICS.items():
            x, y = inc[col].dropna() / scale, exc[col].dropna() / scale
            if col == "Age_num":
                label = "Age at CT (participant mean, years)"
            w, s = welch(x, y), smd(x, y)
            rows.append([label, fmt_mean_sd(x), fmt_mean_sd(y), w["P_Welch"], abs(s)])
            detail.append({"Sex": sex, "Metric": col, "N_included": len(x), "N_excluded": len(y),
                           "Mean_included": x.mean(), "SD_included": x.std(ddof=1),
                           "Mean_excluded": y.mean(), "SD_excluded": y.std(ddof=1), **w, "SMD": s})
        word = "women" if sex == "Female" else "men"
        tables[sex] = pd.DataFrame(rows, columns=["Characteristic", f"Included {word} (n={len(inc):,})",
                                                  f"Excluded {word} (n={len(exc):,})", "p value (Welch, unadjusted)", "|SMD|"])
    counts = pd.crosstab(pdata["Sex_EN"], pdata["Group"]).reindex(columns=["Included", "Excluded"], fill_value=0)
    return tables, pd.DataFrame(detail), counts


def main():
    args = common.parse_args(__doc__.splitlines()[0], __file__)
    cfg = common.load_config(args.config)
    out = args.out_dir
    fat, cohort = load_inputs(cfg)
    print(f"{CT_YEAR} CT source population: {len(fat):,} CTs from {fat['PatientID'].nunique():,} participants; "
          f"analysis dataset: {len(cohort):,} pairs from {cohort['PatientID'].nunique():,} participants")

    s6, s6_detail = exam_level_table(fat)
    common.save_table(s6, out / "Supplementary_Table_S6_exam_included_vs_unselected.csv")
    common.save_table(s6_detail, out / "Supplementary_Table_S6_detail.csv")

    tables, detail, counts = participant_level_tables(fat)
    common.save_table(tables["Female"], out / "Supplementary_Table_S7_participants_women.csv")
    common.save_table(tables["Male"], out / "Supplementary_Table_S8_participants_men.csv")
    common.save_table(detail, out / "Supplementary_Tables_S7_S8_detail.csv")
    common.save_table(counts.rename_axis("Sex").reset_index(), out / "participant_counts_by_sex_group.csv")


if __name__ == "__main__":
    main()
