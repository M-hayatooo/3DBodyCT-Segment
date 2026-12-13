"""Pearson correlations with participant-level cluster bootstrap 95% CIs.

Manuscript items
----------------
- Table 3: WC, BMI, and BFP versus SAT, VAT, and SAT+VAT volumes (by sex).
- Table 4: single-slice VAT area (umbilical level, L1-L5) versus VAT volume (by sex).
- Supplementary Table S3: VAT volume and WC versus SBP, DBP, fasting glucose, and
  triglycerides in the full cohort and the combined discordant subgroup (by sex).
- Table 5: the combined-discordant-subgroup columns of Supplementary Table S3.

Methods
-------
- 95% CIs: 5,000 participant-level cluster bootstrap replicates (percentile method).
  Participants are resampled with replacement and all examination-CT pairs of each
  sampled participant are included together. Missing values are deleted pairwise.
- Discordance (Table 5, Supplementary Table S3): within each sex, VAT volume and WC are
  z-standardized, D = zVAT - zWC is standardized again, and |score| > 1.5 defines the
  combined discordant subgroup. Membership is determined once in the full cohort and
  held fixed across bootstrap replicates.
- Table 4: umbilical-level visceral fat area comes from the health-checkup system;
  L1-L5 areas were measured on the axial slice through the centroid of each
  TotalSegmentator vertebral mask. Examinations without an umbilical-level value
  (health-check CT not performed) are excluded from all levels so that every level uses
  the same examinations.
- A single random generator (seed 20261127) is used in the order Table 3 -> Supplementary
  Table S3 -> Table 4, so that the published CIs are reproduced exactly.

Inputs (config keys)
--------------------
- analysis_dataset: PatientID, StudyDate_fat (CT date), Sex (男/女), WC, BMI, BFP,
  Subcutaneous_Volume, Visceral_Volume (mm^3), 2DAbdomenCT (umbilical-level area),
  最高血圧 (SBP), 最低血圧 (DBP), 血糖 (fasting glucose), 中性脂肪 (triglycerides).
- slice_measurements: PatientID, StudyDate (YYYYMMDD), Visceral_Volume_l01 ... Visceral_Volume_l05.

Usage
-----
    python 02_correlations_bootstrap.py --config config.toml [--out-dir DIR]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (METABOLIC, SAT, SEXES, TOTAL, UMBILICAL_AREA, VAT, cluster_bootstrap_r, discordance_score,
                    load_analysis_dataset, load_config, norm_id, parse_args, save_table, to_date, to_numeric)

N_BOOT = 5000
SEED = 20261127
THRESHOLD = 1.5

T3_X = {"WC": "WC", "BMI": "BMI", "BFP": "BFP"}
T3_Y = {"SAT": SAT, "VAT": VAT, "SAT+VAT": TOTAL}
S3_PRED = {"VAT": VAT, "WC": "WC"}
T4_LEVELS = {"Umbilical": UMBILICAL_AREA, **{f"L{i}": f"Visceral_Volume_l{i:02d}" for i in range(1, 6)}}
T4_SLICE_COLS = [c for c in T4_LEVELS.values() if c != UMBILICAL_AREA]


def fmt(r: float, lo: float, hi: float) -> str:
    """'r (lower, upper)' with a typographic minus sign, as in the manuscript."""
    return f"{r:.3f} ({lo:.3f}, {hi:.3f})".replace("-", "−")


def add_fmt(df: pd.DataFrame) -> pd.DataFrame:
    df["r (95% CI)"] = [fmt(r, lo, hi) for r, lo, hi in df[["r", "CI95_lower", "CI95_upper"]].to_numpy()]
    return df


def table3(main: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    inv_x, inv_y = {v: k for k, v in T3_X.items()}, {v: k for k, v in T3_Y.items()}
    rows = []
    for sex_jp, sex in SEXES:
        d = main.loc[main["Sex"].eq(sex_jp)]
        res = cluster_bootstrap_r(d, [(x, y) for y in T3_Y.values() for x in T3_X.values()], rng, N_BOOT)
        res.insert(0, "Sex", sex)
        res["Fat"] = res["y"].map(inv_y)
        res["Anthropometric"] = res["x"].map(inv_x)
        rows.append(res)
    return add_fmt(pd.concat(rows, ignore_index=True))


def table_s3(main: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    inv_pred = {v: k for k, v in S3_PRED.items()}
    rows = []
    for sex_jp, sex in SEXES:
        d = main.loc[main["Sex"].eq(sex_jp)].dropna(subset=["WC", VAT]).copy()
        d["Discordant"] = discordance_score(d).abs().gt(THRESHOLD)
        for pop, sub in [("Full cohort", d), ("Discordant subgroup", d.loc[d["Discordant"]])]:
            res = cluster_bootstrap_r(sub, [(x, y) for y in METABOLIC for x in S3_PRED.values()], rng, N_BOOT)
            res.insert(0, "Sex", sex)
            res.insert(1, "Population", pop)
            res["Predictor"] = res["x"].map(inv_pred)
            res["Outcome"] = res["y"].map(METABOLIC)
            rows.append(res)
    return add_fmt(pd.concat(rows, ignore_index=True))


def load_table4_data(cfg, main: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    sl = main[["PatientID", "CT_date", "Sex", VAT, UMBILICAL_AREA]].copy()
    slices = pd.read_csv(cfg["slice_measurements"], usecols=["PatientID", "StudyDate", *T4_SLICE_COLS])
    slices["PatientID"] = norm_id(slices["PatientID"])
    slices["CT_date"] = to_date(slices["StudyDate"], "%Y%m%d")
    sl = sl.merge(slices.drop(columns="StudyDate"), on=["PatientID", "CT_date"], how="left",
                  validate="one_to_one", indicator=True)
    if not sl["_merge"].eq("both").all():
        raise ValueError("Some examinations in the analysis dataset have no single-slice measurements.")
    sl = to_numeric(sl.drop(columns="_merge"), T4_SLICE_COLS)
    incomplete = sl[list(T4_LEVELS.values())].isna().any(axis=1)
    return sl.loc[~incomplete], int(incomplete.sum())


def table4(sl: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    inv_lv = {v: k for k, v in T4_LEVELS.items()}
    rows = []
    for sex_jp, sex in SEXES:
        res = cluster_bootstrap_r(sl.loc[sl["Sex"].eq(sex_jp)], [(c, VAT) for c in T4_LEVELS.values()], rng, N_BOOT)
        res.insert(0, "Sex", sex)
        res["Level"] = res["x"].map(inv_lv)
        rows.append(res)
    return add_fmt(pd.concat(rows, ignore_index=True))


def main() -> None:
    args = parse_args(__doc__.splitlines()[0], __file__)
    cfg = load_config(args.config)
    out = args.out_dir
    rng = np.random.default_rng(SEED)

    data = load_analysis_dataset(cfg, usecols=["PatientID", "StudyDate_fat", "Sex", "WC", "BMI", "BFP",
                                               SAT, VAT, UMBILICAL_AREA, *METABOLIC])
    data = to_numeric(data, ["WC", "BMI", "BFP", SAT, VAT, UMBILICAL_AREA, *METABOLIC])
    data[TOTAL] = data[SAT] + data[VAT]
    if not data["Sex"].isin([s for s, _ in SEXES]).all():
        raise ValueError("Unexpected sex codes in the analysis dataset.")
    print(f"Analysis dataset: {len(data):,} examination-CT pairs from {data['PatientID'].nunique():,} participants")

    # Table 3
    t3 = table3(data, rng)
    save_table(t3.drop(columns="r (95% CI)"), out / "Table3_long.csv")
    t3_wide = (t3.pivot(index=["Fat", "Sex"], columns="Anthropometric", values="r (95% CI)")
                 .reindex(pd.MultiIndex.from_product([list(T3_Y), [s for _, s in SEXES]]))[list(T3_X)])
    save_table(t3_wide, out / "Table3.csv", index=True)

    # Supplementary Table S3 and Table 5
    s3 = table_s3(data, rng)
    save_table(s3.drop(columns="r (95% CI)"), out / "TableS3_long.csv")
    s3["Column"] = s3["Population"] + ": " + s3["Predictor"]
    outcomes = list(METABOLIC.values())
    s3_wide = (s3.pivot(index=["Sex", "Outcome"], columns="Column", values="r (95% CI)")
                 .reindex(pd.MultiIndex.from_product([[s for _, s in SEXES], outcomes]))
                 [["Full cohort: VAT", "Full cohort: WC", "Discordant subgroup: VAT", "Discordant subgroup: WC"]])
    save_table(s3_wide, out / "TableS3.csv", index=True)
    disc = s3.loc[s3["Population"].eq("Discordant subgroup")]
    t5_wide = (disc.pivot(index=["Predictor", "Sex"], columns="Outcome", values="r (95% CI)")
                   .reindex(pd.MultiIndex.from_product([list(S3_PRED), [s for _, s in SEXES]]))[outcomes])
    save_table(t5_wide, out / "Table5.csv", index=True)

    # Table 4
    sl, n_excluded = load_table4_data(cfg, data)
    print(f"Table 4: excluded {n_excluded} examination(s) without an umbilical-level value; "
          f"{len(sl):,} pairs from {sl['PatientID'].nunique():,} participants")
    t4 = table4(sl, rng)
    save_table(t4.drop(columns="r (95% CI)"), out / "Table4_long.csv")
    t4_wide = t4.pivot(index="Sex", columns="Level", values="r (95% CI)").reindex([s for _, s in SEXES])[list(T4_LEVELS)]
    save_table(t4_wide, out / "Table4.csv", index=True)

    # Sample sizes used in the table footnotes
    sizes = pd.concat([
        t3.groupby("Sex")[["n_pairs", "n_participants"]].max().assign(Analysis="Table 3 (maximum over cells)"),
        s3.groupby(["Population", "Sex"])[["n_pairs", "n_participants"]].max().reset_index("Population")
          .assign(Analysis=lambda d: "Supplementary Table S3 / Table 5: " + d.pop("Population")),
        t4.groupby("Sex")[["n_pairs", "n_participants"]].max().assign(Analysis="Table 4"),
    ]).reset_index()[["Analysis", "Sex", "n_pairs", "n_participants"]]
    save_table(sizes, out / "sample_sizes.csv")


if __name__ == "__main__":
    main()
