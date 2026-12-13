"""Sensitivity of the VAT-WC discordance analysis to alternative thresholds.

Produces
--------
- Supplementary Table S4: group sizes (pairs and participants) at thresholds of +/-1.0, 1.5 and 2.0 SD.
- Supplementary Table S5: unadjusted differences in SBP, DBP, glucose and triglycerides between the
  high-VAT/low-WC and low-VAT/high-WC groups (high minus low), with 95% CIs from participant-clustered
  robust standard errors.
- Supplementary Figure S3: the mean differences with 95% CIs by sex and threshold.

Input (config key ``analysis_dataset``)
---------------------------------------
Columns: PatientID, Sex (男/女), WC, Visceral_Volume, 最高血圧 (SBP), 最低血圧 (DBP), 血糖 (glucose),
中性脂肪 (triglycerides). One row per examination-CT pair.

Method
------
Within each sex, VAT and WC are z-standardized, D = zVAT - zWC is standardized again, and pairs with
scores strictly above +k (high VAT / low WC) or strictly below -k (low VAT / high WC) are discordant;
boundary values are concordant. The score is computed once per sex and is not recomputed per threshold.
Mean differences are the coefficient of a group indicator in an OLS model with participant-clustered
robust standard errors (finite-sample correction; t distribution with participants - 1 df).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import (SEXES, VAT, discordance_group, discordance_score, load_analysis_dataset, load_config,
                    parse_args, save_figure, save_table, to_numeric)

THRESHOLDS = [1.0, 1.5, 2.0]
HIGH, LOW, CONCORDANT = "High VAT / Low WC", "Low VAT / High WC", "Concordant"
OUTCOMES = {
    "最高血圧": "Systolic BP (mmHg)",
    "最低血圧": "Diastolic BP (mmHg)",
    "血糖": "Glucose (mg/dL)",
    "中性脂肪": "Triglycerides (mg/dL)",
}
SEX_LABEL = {"男": "Male", "女": "Female"}  # labels used in the published figure
SEX_COLOR = {"Male": "#0069E0", "Female": "#FF6A14"}


def load_data(cfg) -> pd.DataFrame:
    d = load_analysis_dataset(cfg, usecols=["PatientID", "Sex", "WC", VAT, *OUTCOMES])
    d = to_numeric(d, ["WC", VAT])
    d["Sex_EN"] = d["Sex"].map(SEX_LABEL)
    d = d.dropna(subset=["PatientID", "Sex_EN", "WC", VAT])
    return d.loc[d["PatientID"].str.strip().ne("") & d["PatientID"].ne("nan")].copy()


def group_sizes(scored: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Supplementary Table S4."""
    rows = []
    for sex, d in scored.items():
        for k in THRESHOLDS:
            g = discordance_group(d["score"], k)
            n = {grp: (int(g.eq(grp).sum()), d.loc[g.eq(grp), "PatientID"].nunique())
                 for grp in (HIGH, LOW, CONCORDANT)}
            rows.append({
                "Sex": sex, "Threshold_SD": k,
                "High_VAT_Low_WC_pairs": n[HIGH][0], "High_VAT_Low_WC_participants": n[HIGH][1],
                "Low_VAT_High_WC_pairs": n[LOW][0], "Low_VAT_High_WC_participants": n[LOW][1],
                "Concordant_pairs": n[CONCORDANT][0], "Concordant_participants": n[CONCORDANT][1],
                "Discordant_pairs": n[HIGH][0] + n[LOW][0],
                "Discordant_participants": d.loc[g.ne(CONCORDANT), "PatientID"].nunique(),
                "Discordant_percent": (n[HIGH][0] + n[LOW][0]) / len(d) * 100,
            })
    return pd.DataFrame(rows)


def outcome_differences(scored: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Supplementary Table S5."""
    rows = []
    for sex, d in scored.items():
        for k in THRESHOLDS:
            g = discordance_group(d["score"], k)
            disc = d.loc[g.isin([HIGH, LOW])].assign(group=g)
            for col, label in OUTCOMES.items():
                a = disc[["PatientID", "group"]].copy()
                a["outcome"] = pd.to_numeric(disc[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                a = a.dropna(subset=["outcome"])
                high, low = a.loc[a["group"].eq(HIGH)], a.loc[a["group"].eq(LOW)]
                X = pd.DataFrame({"const": 1.0, "High_group": a["group"].eq(HIGH).astype(float)})
                fit = sm.OLS(a["outcome"], X).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": pd.factorize(a["PatientID"])[0],
                              "use_correction": True, "df_correction": True},
                    use_t=True)
                lo, hi = fit.conf_int().loc["High_group"]
                rows.append({
                    "Sex": sex, "Threshold_SD": k, "Outcome": label,
                    "High_pairs": len(high), "Low_pairs": len(low),
                    "Missing_outcome_pairs": len(disc) - len(a),
                    "High_mean": high["outcome"].mean(), "Low_mean": low["outcome"].mean(),
                    "Mean_difference": fit.params["High_group"], "CI95_lower": lo, "CI95_upper": hi,
                })
    return pd.DataFrame(rows)


def plot_differences(res: pd.DataFrame):
    """Supplementary Figure S3."""
    ncols = 2
    nrows = (len(OUTCOMES) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.8 * nrows), squeeze=False)
    for ax, label in zip(axes.ravel(), OUTCOMES.values()):
        sub = res.loc[res["Outcome"].eq(label)].reset_index(drop=True)
        for i, row in sub.iterrows():
            ax.plot([row["CI95_lower"], row["CI95_upper"]], [i, i], color="black", linewidth=1.2)
            ax.plot(row["Mean_difference"], i, "o", color=SEX_COLOR[row["Sex"]])
        ax.set_yticks(range(len(sub)), [f"{r.Sex}: ±{r.Threshold_SD:g} SD" for r in sub.itertuples(index=False)])
        ax.invert_yaxis()
        ax.axvline(0, color="gray", linestyle="--")
        ax.set(title=label, xlabel="Mean difference: High VAT / Low WC − Low VAT / High WC")
        ax.grid(axis="x", alpha=0.2)
    for ax in axes.ravel()[len(OUTCOMES):]:
        ax.set_visible(False)
    fig.suptitle("Threshold sensitivity: unadjusted mean differences with 95% CI", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def main() -> None:
    args = parse_args(__doc__.splitlines()[0], __file__)
    cfg = load_config(args.config)
    data = load_data(cfg)
    scored = {}
    for s, _ in SEXES:
        d = data.loc[data["Sex"].eq(s)].copy()
        d["score"] = discordance_score(d)
        scored[SEX_LABEL[s]] = d

    s4 = group_sizes(scored)
    s5 = outcome_differences(scored)
    save_table(s4, args.out_dir / "Supplementary_Table_S4_threshold_group_sizes.csv")
    save_table(s5, args.out_dir / "Supplementary_Table_S5_threshold_outcome_differences.csv")
    fig = plot_differences(s5)
    save_figure(fig, args.out_dir / "Supplementary_Figure_S3_threshold_outcome_differences")
    plt.close(fig)


if __name__ == "__main__":
    main()
