"""VAT-WC discordance classification and related figures.

Manuscript items produced
-------------------------
- Figure 3: sex-specific discordance classification between WC and VAT
  (standardized WC vs standardized VAT; +/-1.5 SD discordance thresholds).
- Figure 4: VAT volume and WC vs SBP, DBP, fasting glucose, and triglycerides
  in the combined discordant subgroup (4 x 4 panels, OLS fit to the combined subgroup).
- Supplementary Figure S2: the same 4 x 4 panels in the full eligible cohort,
  with OLS fits for the full cohort and for the combined discordant subgroup.
- Supplementary Figure S4: heat maps of Pearson correlations of VAT and WC with the
  metabolic variables in the full cohort, concordant group, combined discordant group,
  and each discordant subgroup.

Summary tables (CSV, aggregate values only)
-------------------------------------------
- discordance_group_counts.csv: group sizes (pairs and participants) by sex.
- discordance_group_summary.csv: group sizes, SDs of WC and VAT, and WC-VAT correlation by group.
- discordance_group_correlations.csv: Pearson r of VAT and WC with each metabolic variable by
  sex and group (values shown in Supplementary Figure S4; the combined discordant group
  corresponds to Table 5 and the full cohort to Supplementary Table S3).
- full_cohort_panel_correlations.csv: n and Pearson r for each panel of Supplementary Figure S2.

Bootstrap confidence intervals for Table 5 and Supplementary Table S3 are computed by
02_correlations_bootstrap.py.

Inputs (config key ``analysis_dataset``)
----------------------------------------
Columns: PatientID, Sex (男/女), WC (cm), Visceral_Volume (mm^3),
最高血圧 (SBP, mmHg), 最低血圧 (DBP, mmHg), 血糖 (fasting glucose, mg/dL),
中性脂肪 (triglycerides, mg/dL).

Classification (within each sex): VAT and WC are z-standardized (sample SD),
D = zVAT - zWC is standardized again, and scores > +1.5 / < -1.5 define the
high-VAT/low-WC and low-VAT/high-WC groups; observations on the boundary are concordant.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import linregress

import common

THRESHOLD = 1.5
HIGH, LOW, CONC = "High VAT / Low WC", "Low VAT / High WC", "Concordant"
GROUP_COLORS = {HIGH: "red", LOW: "blue", CONC: "gray"}
GROUP_ORDER = ["Full cohort", "Concordant", "Discordant combined", HIGH, LOW]
OUTCOME_LABELS = {
    "最高血圧": "Systolic BP (mmHg)",
    "最低血圧": "Diastolic BP (mmHg)",
    "血糖": "Glucose (mg/dL)",
    "中性脂肪": "Triglycerides (mg/dL)",
}
PREDICTORS = {"VAT": common.VAT, "WC": "WC"}
# Columns of the 4 x 4 panels: (sex code, display label, x column)
PANEL_COLUMNS = [("男", "Men", common.VAT), ("男", "Men", "WC"), ("女", "Women", common.VAT), ("女", "Women", "WC")]
X_LABEL = {common.VAT: r"VAT volume ($\times 10^{6}$)", "WC": "WC (cm)"}


def load_data(cfg) -> pd.DataFrame:
    """Analysis dataset restricted to pairs with WC and VAT; adds z-scores and discordance groups."""
    cols = ["PatientID", "Sex", "WC", common.VAT, *OUTCOME_LABELS]
    d = common.load_analysis_dataset(cfg, usecols=cols)
    d = common.to_numeric(d, ["WC", common.VAT, *OUTCOME_LABELS])
    d = d.loc[d["Sex"].isin(common.SEX_EN)].dropna(subset=["PatientID", "WC", common.VAT])
    parts = []
    for sex in common.SEX_EN:
        s = d.loc[d["Sex"].eq(sex)].copy()
        s["z_VAT"] = (s[common.VAT] - s[common.VAT].mean()) / s[common.VAT].std(ddof=1)
        s["z_WC"] = (s["WC"] - s["WC"].mean()) / s["WC"].std(ddof=1)
        s["diff_z"] = s["z_VAT"] - s["z_WC"]
        s["score"] = common.discordance_score(s)
        s["group"] = common.discordance_group(s["score"], THRESHOLD)
        parts.append(s)
    return pd.concat(parts).sort_index()


def group_masks(s: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "Full cohort": pd.Series(True, index=s.index),
        "Concordant": s["group"].eq(CONC),
        "Discordant combined": s["group"].isin([HIGH, LOW]),
        HIGH: s["group"].eq(HIGH),
        LOW: s["group"].eq(LOW),
    }


def summary_tables(d: pd.DataFrame):
    counts, summary, corr = [], [], []
    for sex, sex_en in common.SEXES:
        s = d.loc[d["Sex"].eq(sex)]
        row = {"Sex": sex_en, "Threshold_SD": THRESHOLD, "N_pairs": len(s), "N_participants": s["PatientID"].nunique()}
        for g in (HIGH, LOW, CONC):
            sub = s.loc[s["group"].eq(g)]
            row[f"{g}: pairs"] = len(sub)
            row[f"{g}: participants"] = sub["PatientID"].nunique()
        counts.append(row)
        for g, mask in group_masks(s).items():
            sub = s.loc[mask]
            summary.append({"Sex": sex_en, "Group": g, "N_pairs": len(sub), "N_participants": sub["PatientID"].nunique(),
                            "Percent_pairs": len(sub) / len(s) * 100, "WC_SD_cm": sub["WC"].std(ddof=1),
                            "VAT_SD_L": sub[common.VAT].std(ddof=1) / 1e6,
                            "WC_VAT_Pearson_r": sub["WC"].corr(sub[common.VAT])})
            for oc, label in OUTCOME_LABELS.items():
                # VAT and WC correlations use the same pairs with an available outcome value.
                a = sub.dropna(subset=[oc])
                for pred, col in PREDICTORS.items():
                    corr.append({"Sex": sex_en, "Group": g, "Outcome": label.split(" (")[0], "Predictor": pred,
                                 "N_pairs": len(a), "N_participants": a["PatientID"].nunique(),
                                 "Pearson_r": a[col].corr(a[oc])})
    return pd.DataFrame(counts), pd.DataFrame(summary), pd.DataFrame(corr)


def figure3(d: pd.DataFrame, out_dir) -> None:
    """One scatter plot per sex: (a) men, (b) women."""
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                         "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11})
    for (sex, sex_en), panel in zip(common.SEXES, ["(a)", "(b)"]):
        s = d.loc[d["Sex"].eq(sex)]
        fig, ax = plt.subplots(figsize=(7, 7))
        for g in (HIGH, LOW, CONC):
            sub = s.loc[s["group"].eq(g)]
            ax.scatter(sub["z_WC"], sub["z_VAT"], label=g if g != CONC else "Concordant group",
                       alpha=0.7, color=GROUP_COLORS[g])
        # Thresholds on the zWC-zVAT plane: zVAT = zWC + mean(D) +/- threshold * SD(D)
        mean_diff, std_diff = s["diff_z"].mean(), s["diff_z"].std(ddof=1)
        x = np.linspace(s["z_WC"].min() - 0.5, s["z_WC"].max() + 0.5, 200)
        ax.plot(x, x + mean_diff + THRESHOLD * std_diff, linestyle="--", label=f"+{THRESHOLD} SD discordance")
        ax.plot(x, x + mean_diff - THRESHOLD * std_diff, linestyle="--", label=f"−{THRESHOLD} SD discordance")
        n_high, n_low = int(s["group"].eq(HIGH).sum()), int(s["group"].eq(LOW).sum())
        ax.text(0.02, 0.98, f"Red: High VAT / Low WC (n={n_high})\nBlue: Low VAT / High WC (n={n_low})",
                transform=ax.transAxes, ha="left", va="top", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="gray", alpha=0.8))
        ax.text(-0.08, 1.04, panel, transform=ax.transAxes, ha="left", va="top",
                fontsize=16, fontweight="bold", clip_on=False)
        ax.axhline(0, color="black", linestyle=":", linewidth=1)
        ax.axvline(0, color="black", linestyle=":", linewidth=1)
        ax.set_xlabel("WC (z-score)")
        ax.set_ylabel("VAT (z-score)")
        ax.set_title(f"Discordance Classification Between WC and VAT ({sex_en})")
        ax.legend()
        ax.grid(True, linewidth=0.6, alpha=0.5)
        fig.tight_layout()
        common.save_figure(fig, out_dir / f"Figure3_discordance_{sex_en}", dpi=600)
        plt.close(fig)
    plt.rcdefaults()


def figure4(d: pd.DataFrame, out_dir) -> None:
    """Combined discordant subgroup: 4 x 4 scatter plots with one OLS line per panel."""
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                         "xtick.labelsize": 12, "ytick.labelsize": 12})
    fig, axes = plt.subplots(4, 4, figsize=(22, 20))
    for i, (oc, oc_label) in enumerate(OUTCOME_LABELS.items()):
        for j, (sex, sex_en, x) in enumerate(PANEL_COLUMNS):
            ax = axes[i, j]
            ax.text(0.02, 0.98, f"({chr(ord('a') + i * 4 + j)})", transform=ax.transAxes,
                    ha="left", va="top", fontsize=14, fontweight="bold", zorder=10)
            t = d.loc[d["Sex"].eq(sex) & d["group"].isin([HIGH, LOW]), [x, oc, "group"]].dropna()
            scale = 1e6 if x == common.VAT else 1
            for g in (HIGH, LOW):
                pts = t.loc[t["group"].eq(g)]
                ax.scatter(pts[x] / scale, pts[oc], alpha=0.7, s=18, color=GROUP_COLORS[g])
            fit = linregress(t[x] / scale, t[oc])
            xl = np.linspace((t[x] / scale).min(), (t[x] / scale).max(), 100)
            ax.plot(xl, fit.slope * xl + fit.intercept, linestyle="--", linewidth=1.2, color="black")
            if j == 0:
                ax.set_ylabel(oc_label)
            if i == 3:
                ax.set_xlabel(X_LABEL[x])
            if i == 0:
                ax.set_title(f"{'VAT volume' if x == common.VAT else 'WC'} ({sex_en})", pad=12, fontweight="bold")
            ax.grid(True, linewidth=0.6, alpha=0.5)
    handles = [Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=c, markeredgecolor=c,
                      markersize=8, label=g) for g, c in [(HIGH, "red"), (LOW, "blue")]]
    handles.append(Line2D([0], [0], linestyle="--", color="black", label="Linear fit (combined)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.025),
               fontsize=14, handlelength=2.2, columnspacing=1.8)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    common.save_figure(fig, out_dir / "Figure4_discordant_subgroup_scatter", dpi=600)
    plt.close(fig)
    plt.rcdefaults()


def supplementary_figure_s2(d: pd.DataFrame, out_dir) -> pd.DataFrame:
    """Full cohort: 4 x 4 scatter plots with OLS fits for the full cohort and the combined discordant subgroup."""
    fit_color = "#009E73"
    rows = []
    fig, axes = plt.subplots(4, 4, figsize=(22, 18))
    for i, (oc, oc_label) in enumerate(OUTCOME_LABELS.items()):
        for j, (sex, sex_en, x) in enumerate(PANEL_COLUMNS):
            ax = axes[i, j]
            panel = f"({chr(ord('a') + i * 4 + j)})"
            a = d.loc[d["Sex"].eq(sex), ["group", x, oc]].dropna(subset=[x, oc]).copy()
            a["x_plot"] = a[x] / (1e6 if x == common.VAT else 1)
            for g in (CONC, HIGH, LOW):
                pts = a.loc[a["group"].eq(g)]
                ax.scatter(pts["x_plot"], pts[oc], color=GROUP_COLORS[g], s=12 if g == CONC else 18,
                           alpha=0.35 if g == CONC else 0.7, zorder=2 if g == CONC else 3, rasterized=True)
            fit = linregress(a["x_plot"], a[oc])
            xl = np.linspace(a["x_plot"].min(), a["x_plot"].max(), 100)
            ax.plot(xl, fit.intercept + fit.slope * xl, "k--", linewidth=1.2, zorder=4)
            disc = a.loc[a["group"].isin([HIGH, LOW])]
            dfit = linregress(disc["x_plot"], disc[oc])
            xl = np.linspace(disc["x_plot"].min(), disc["x_plot"].max(), 100)
            ax.plot(xl, dfit.intercept + dfit.slope * xl, color=fit_color, linestyle="-", linewidth=1.8, zorder=5)
            rows.append({"Panel": panel, "Row": oc_label, "Column": f"{'VAT volume' if x == common.VAT else 'WC'} ({sex_en})",
                         "n": len(a), "Pearson_r": a["x_plot"].corr(a[oc])})
            ax.text(0.02, 0.98, panel, transform=ax.transAxes, va="top", fontsize=14, fontweight="bold")
            ax.text(0.98, 0.98, f"n={len(a):,}", transform=ax.transAxes, va="top", ha="right", fontsize=11)
            if i == 0:
                ax.set_title(f"{'VAT volume' if x == common.VAT else 'WC'} ({sex_en})", pad=10, fontsize=14, fontweight="bold")
            if j == 0:
                ax.set_ylabel(oc_label, fontsize=12)
            if i == 3:
                ax.set_xlabel(X_LABEL[x], fontsize=12)
            ax.grid(True, linewidth=0.6, alpha=0.5)
            ax.set_axisbelow(True)
    handles = [Line2D([], [], marker="o", linestyle="None", color=GROUP_COLORS[g], markersize=7,
                      label=g if g != CONC else "Concordant group") for g in (CONC, HIGH, LOW)]
    handles.append(Line2D([], [], color="black", linestyle="--", label="Linear fit (full cohort)"))
    handles.append(Line2D([], [], color=fit_color, linestyle="-", linewidth=1.8, label="Linear fit (discordant groups combined)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=12)
    fig.suptitle(f"Full cohort: VAT / WC and metabolic variables (group colors: ±{THRESHOLD:g} SD)", fontsize=17)
    fig.tight_layout(rect=[0, 0.035, 1, 0.97])
    common.save_figure(fig, out_dir / "SupplementaryFigureS2_full_cohort_scatter", dpi=300)
    plt.close(fig)
    return pd.DataFrame(rows)


def supplementary_figure_s4(corr: pd.DataFrame, out_dir) -> None:
    """Heat maps of Pearson r by group (rows) and metabolic variable (columns), by sex and predictor."""
    outcomes = [label.split(" (")[0] for label in OUTCOME_LABELS.values()]
    short_groups = ["Full cohort", "Concordant", "Discordant (both)", HIGH, LOW]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    for r, (_, sex_en) in enumerate(common.SEXES):
        for c, pred in enumerate(PREDICTORS):
            ax = axes[r, c]
            sub = corr.loc[corr["Sex"].eq(sex_en) & corr["Predictor"].eq(pred)]
            m = sub.pivot(index="Group", columns="Outcome", values="Pearson_r").reindex(index=GROUP_ORDER, columns=outcomes)
            hm = ax.imshow(np.ma.masked_invalid(m.to_numpy()), vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
            for yi in range(len(GROUP_ORDER)):
                for xi in range(len(outcomes)):
                    v = m.iloc[yi, xi]
                    if pd.notna(v):
                        ax.text(xi, yi, f"{v:.3f}", ha="center", va="center",
                                color="white" if abs(v) > 0.55 else "black", fontsize=10)
            ax.set_xticks(range(len(outcomes)), outcomes, rotation=15, ha="right")
            ax.set_yticks(range(len(GROUP_ORDER)), short_groups)
            ax.set_title(f"{'Male' if sex_en == 'Men' else 'Female'}: {pred}")
            fig.colorbar(hm, ax=ax, shrink=0.8, label="Pearson r")
    fig.suptitle(f"Full-cohort and subgroup correlations (±{THRESHOLD:g} SD)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    common.save_figure(fig, out_dir / "SupplementaryFigureS4_correlation_heatmaps", dpi=300)
    plt.close(fig)


def main() -> None:
    args = common.parse_args(__doc__.splitlines()[0], __file__)
    cfg = common.load_config(args.config)
    d = load_data(cfg)
    print(f"Analysis sample: {len(d):,} pairs from {d['PatientID'].nunique():,} participants")

    counts, summary, corr = summary_tables(d)
    common.save_table(counts, args.out_dir / "discordance_group_counts.csv")
    common.save_table(summary, args.out_dir / "discordance_group_summary.csv")
    common.save_table(corr, args.out_dir / "discordance_group_correlations.csv")

    figure3(d, args.out_dir)
    figure4(d, args.out_dir)
    panels = supplementary_figure_s2(d, args.out_dir)
    common.save_table(panels, args.out_dir / "full_cohort_panel_correlations.csv")
    supplementary_figure_s4(corr, args.out_dir)


if __name__ == "__main__":
    main()
