"""Sex-stratified multivariable regression of VAT volume on age.

Produces
- Supplementary Table S2 (overall and nonlinear associations between age and VAT volume)
- Supplementary Figure S1 (adjusted mean VAT curves; RCS with 95% CI and linear-age reference)
- Supporting tables: analysis flow, knots and institution coding, Wald F tests, linear-age
  reference coefficients, all coefficients, standardized predictions, age-interval contrasts
- Residual diagnostic plots for the RCS models (Supplementary Methods: "Residual plots ... were examined")

Models (per sex, identical complete-case sample)
- Basic:        VAT ~ age + institution (categorical fixed effect)
- BMI-adjusted: VAT ~ age + institution + BMI (continuous, linear)
Age is modeled with a four-knot restricted cubic spline (3 df; knots at the sex-specific 5th, 35th,
65th and 95th percentiles of age). Linear-age models on the same rows are fitted as references.
OLS with participant-clustered robust standard errors (finite-sample correction); t distribution with
(number of participants - 1) degrees of freedom; cluster-robust Wald F tests for the overall age
association (3 terms) and nonlinearity (2 terms). Adjusted mean curves are standardized to the
sex-specific empirical distribution of institution and BMI (equal weight per examination-CT pair).

Input (config key ``analysis_dataset``), columns used
- PatientID, Sex (男/女), Age (age at CT, e.g. "051Y"), Visceral_Volume (mm^3), BMI, InstitutionName,
  StudyDate (health-checkup date), StudyDate_fat (CT date), date_diff_days (optional consistency check)

Usage
    python 05_age_vat_regression.py --config config.toml [--out-dir DIR]
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t

from common import load_analysis_dataset, load_config, parse_args, save_figure, save_table

AGE_COLUMN = "Age"            # age at CT
AGE_MIN, AGE_MAX = 20, 89
HEALTH_YEAR = 2023
MAX_INTERVAL_DAYS = 180
VAT_SCALE = 1e6               # mm^3 -> L
SEX_MAP = {"男": "Male", "女": "Female"}
SEX_ORDER = ["Male", "Female"]
BMI_COLUMN = "BMI"
SITE_COLUMN = "InstitutionName"
AGE_KNOT_QUANTILES = [0.05, 0.35, 0.65, 0.95]
AGE_CONTRASTS = [(40, 50), (50, 60), (60, 70), (70, 80)]
MODELS = {"Basic": False, "BMI_adjusted": True}   # model name -> include BMI
MODEL_COLORS = {"Basic": "#2563eb", "BMI_adjusted": "#d97706"}


# ---------------------------------------------------------------------------
# Analysis sample
# ---------------------------------------------------------------------------
def build_sample(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the common complete-case sample and a per-sex flow table."""
    health_date = pd.to_datetime(df["StudyDate"], errors="raise").dt.normalize()
    ct_date = pd.to_datetime(df["StudyDate_fat"], errors="raise").dt.normalize()
    interval = (ct_date - health_date).dt.days.abs()
    if "date_diff_days" in df.columns:
        if not interval.eq(pd.to_numeric(df["date_diff_days"], errors="coerce")).all():
            raise ValueError("Recomputed CT-checkup interval does not match date_diff_days.")

    d = df.loc[health_date.dt.year.eq(HEALTH_YEAR) & interval.le(MAX_INTERVAL_DAYS)].copy()
    d["Age_num"] = pd.to_numeric(d[AGE_COLUMN].astype("string").str.strip().str.rstrip("Yy"), errors="coerce")
    d["VAT"] = pd.to_numeric(d["Visceral_Volume"], errors="coerce") / VAT_SCALE
    d["Sex_EN"] = d["Sex"].map(SEX_MAP)
    d[["Age_num", "VAT"]] = d[["Age_num", "VAT"]].replace([np.inf, -np.inf], np.nan).astype(float)
    d = d.dropna(subset=["PatientID", "Sex_EN", "Age_num", "VAT"])
    d = d.loc[d["PatientID"].str.strip().ne("") & d["VAT"].gt(0) & d["Age_num"].between(AGE_MIN, AGE_MAX)].copy()
    if d.groupby("PatientID")["Sex_EN"].nunique().gt(1).any():
        raise ValueError("A participant has more than one recorded sex.")

    d["BMI_num"] = pd.to_numeric(d[BMI_COLUMN], errors="coerce").replace([np.inf, -np.inf], np.nan)
    d["Site"] = d[SITE_COLUMN].astype("string").str.strip().replace("", pd.NA)
    bmi_valid = d["BMI_num"].notna() & d["BMI_num"].gt(0)
    site_valid = d["Site"].notna()
    sample = d.loc[bmi_valid & site_valid].copy()
    sample["BMI5"] = (sample["BMI_num"] - 25) / 5

    rows = []
    for sex in SEX_ORDER:
        src = d.loc[d["Sex_EN"].eq(sex)]
        dat = sample.loc[sample["Sex_EN"].eq(sex)]
        if dat.empty:
            raise ValueError(f"{sex}: empty analysis sample.")
        rows.append({
            "Sex": sex, "Input_pairs": len(src), "Input_patients": src["PatientID"].nunique(),
            "Invalid_or_missing_BMI_pairs": int((~bmi_valid.loc[src.index]).sum()),
            "Missing_site_pairs": int((~site_valid.loc[src.index]).sum()),
            "Excluded_union_pairs": len(src) - len(dat),
            "N_pairs": len(dat), "N_patients": dat["PatientID"].nunique(),
            "Repeated_patients": int(dat.groupby("PatientID").size().gt(1).sum()),
            "Age_min": dat["Age_num"].min(), "Age_max": dat["Age_num"].max(),
            "BMI_min": dat["BMI_num"].min(), "BMI_max": dat["BMI_num"].max(),
        })
    return sample, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Design matrices and model fitting
# ---------------------------------------------------------------------------
def rcs_basis(ages, knots) -> pd.DataFrame:
    """Restricted cubic spline basis (linear term + 2 nonlinear terms), age centered at 50 and scaled per 10 y."""
    x = (np.asarray(ages, dtype=float) - 50) / 10
    k = (np.asarray(knots, dtype=float) - 50) / 10
    if len(k) != 4 or np.any(np.diff(k) <= 0):
        raise ValueError("RCS requires four distinct knots.")
    pos3 = lambda z: np.maximum(z, 0.0) ** 3
    basis = {"Age10": x}
    for j in range(2):
        basis[f"Age_rcs{j + 1}"] = (
            pos3(x - k[j])
            - pos3(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
            + pos3(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])
        ) / (k[-1] - k[0]) ** 2
    return pd.DataFrame(basis)


def design(data: pd.DataFrame, knots, sites, include_bmi: bool, age_form: str) -> pd.DataFrame:
    """Design matrix: intercept, age terms, institution dummies (first site = reference), optional BMI."""
    if age_form not in ("Linear", "RCS"):
        raise ValueError("age_form must be Linear or RCS")
    age = rcs_basis(data["Age_num"], knots)
    if age_form == "Linear":
        age = age[["Age10"]]
    age.index = data.index
    X = pd.DataFrame({"const": 1.0}, index=data.index).join(age)
    if not data["Site"].isin(sites).all():
        raise ValueError("Unknown institution in data.")
    for i, site in enumerate(sites[1:], start=1):
        X[f"Site_{i}"] = data["Site"].eq(site).astype(float)
    if include_bmi:
        X["BMI5"] = data["BMI5"]
    return X.astype(float)


def fit_ols_cluster(data: pd.DataFrame, X: pd.DataFrame):
    """OLS with participant-clustered robust covariance (finite-sample correction, t with G-1 df)."""
    n_clusters = data["PatientID"].nunique()
    if n_clusters <= X.shape[1] or len(data) <= X.shape[1]:
        raise ValueError("Too few participants or pairs for the number of parameters.")
    if not np.isfinite(X.to_numpy()).all() or np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Design matrix has non-finite values or is rank deficient.")
    fit = sm.OLS(data["VAT"], X, missing="raise").fit(
        cov_type="cluster",
        cov_kwds={"groups": pd.factorize(data["PatientID"])[0], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    assert fit.df_resid_inference == n_clusters - 1
    assert fit.nobs == len(data)
    return fit


def joint_test(fit, terms) -> dict:
    """Cluster-robust Wald F test that all listed coefficients are zero."""
    R = np.zeros((len(terms), len(fit.params)))
    for row, term in enumerate(terms):
        R[row, fit.params.index.get_loc(term)] = 1.0
    res = fit.f_test(R)
    return {"F": float(np.asarray(res.fvalue).item()), "P": float(res.pvalue),
            "df_num": float(res.df_num), "df_den": float(res.df_denom)}


def mean_design(ages, data, settings, include_bmi, age_form) -> pd.DataFrame:
    """Design rows at given ages with covariates set to their sex-specific sample means (standardization)."""
    X = rcs_basis(ages, settings["knots"])
    if age_form == "Linear":
        X = X[["Age10"]]
    X.insert(0, "const", 1.0)
    for i, site in enumerate(settings["sites"][1:], start=1):
        X[f"Site_{i}"] = data["Site"].eq(site).mean()
    if include_bmi:
        X["BMI5"] = data["BMI5"].mean()
    return X.astype(float)


def estimate(fit, X: pd.DataFrame):
    """Linear combinations X @ beta with pointwise 95% CIs from the cluster-robust covariance."""
    A = X.loc[:, fit.params.index].to_numpy()
    est = A @ fit.params.to_numpy()
    var = np.einsum("ij,jk,ik->i", A, fit.cov_params().to_numpy(), A)
    margin = t.ppf(0.975, fit.df_resid_inference) * np.sqrt(np.maximum(var, 0))
    return est, est - margin, est + margin


def format_p(p: float) -> str:
    """P value as reported in Supplementary Table S2 ('<0.001' or two significant figures)."""
    return "<0.001" if p < 0.001 else f"{p:.2g}"


def format_p_sig(p: float) -> str:
    """Two significant figures without scientific notation (e.g. 0.00050, 0.000069)."""
    if p >= 0.001:
        return f"{p:.2g}"
    decimals = -int(np.floor(np.log10(p))) + 1
    return f"{p:.{decimals}f}"


# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args(__doc__.splitlines()[0], __file__)
    cfg = load_config(args.config)
    out = args.out_dir

    df = load_analysis_dataset(cfg, usecols=["PatientID", "Sex", AGE_COLUMN, "Visceral_Volume", BMI_COLUMN,
                                             SITE_COLUMN, "StudyDate", "StudyDate_fat", "date_diff_days"])
    sample, flow = build_sample(df)

    fits, settings = {}, {}
    coef_rows, test_rows, linear_rows = [], [], []
    for sex in SEX_ORDER:
        dat = sample.loc[sample["Sex_EN"].eq(sex)]
        knots = np.quantile(dat["Age_num"], AGE_KNOT_QUANTILES)
        sites = sorted(dat["Site"].unique().tolist())
        settings[sex] = {"knots": knots.tolist(), "sites": sites}
        for model, include_bmi in MODELS.items():
            for age_form in ("Linear", "RCS"):
                fit = fit_ols_cluster(dat, design(dat, knots, sites, include_bmi, age_form))
                fits[(sex, model, age_form)] = fit
                ci = fit.conf_int()
                for term in fit.params.index:
                    coef_rows.append({"Sex": sex, "Model": model, "Age_form": age_form, "Term": term,
                                      "Coefficient": fit.params[term], "CI95_lower": ci.loc[term, 0],
                                      "CI95_upper": ci.loc[term, 1], "P_value": fit.pvalues[term]})
                if age_form == "Linear":
                    linear_rows.append({"Sex": sex, "Model": model, "N_pairs": len(dat),
                                        "N_patients": dat["PatientID"].nunique(),
                                        "Beta_per_10_years": fit.params["Age10"],
                                        "CI95_lower": ci.loc["Age10", 0], "CI95_upper": ci.loc["Age10", 1],
                                        "P_value": fit.pvalues["Age10"], "R_squared": fit.rsquared})
                else:
                    overall = joint_test(fit, ["Age10", "Age_rcs1", "Age_rcs2"])
                    nonlinear = joint_test(fit, ["Age_rcs1", "Age_rcs2"])
                    linear = fits[(sex, model, "Linear")]
                    test_rows.append({"Sex": sex, "Model": model, "N_pairs": len(dat),
                                      "N_patients": dat["PatientID"].nunique(),
                                      "Linear_R_squared": linear.rsquared, "RCS_R_squared": fit.rsquared,
                                      "Delta_R_squared": fit.rsquared - linear.rsquared,
                                      "P_age_overall": overall["P"], "F_age_overall": overall["F"],
                                      "P_nonlinearity": nonlinear["P"], "F_nonlinearity": nonlinear["F"],
                                      "Age_df_num": overall["df_num"], "Nonlinear_df_num": nonlinear["df_num"],
                                      "df_den": nonlinear["df_den"]})
        # All four models within a sex use identical rows.
        assert all(fits[(sex, m, f)].model.data.row_labels.equals(dat.index) for m in MODELS for f in ("Linear", "RCS"))

    tests = pd.DataFrame(test_rows)
    site_summary = sample.groupby(["Sex_EN", "Site"]).agg(
        N_pairs=("VAT", "size"), N_patients=("PatientID", "nunique"),
        Age_min=("Age_num", "min"), Age_max=("Age_num", "max"),
        BMI_mean=("BMI_num", "mean"), BMI_min=("BMI_num", "min"), BMI_max=("BMI_num", "max")).reset_index()
    knots_table = pd.DataFrame([{"Sex": sex, **{f"Knot_{int(q * 100)}th_percentile": k
                                               for q, k in zip(AGE_KNOT_QUANTILES, settings[sex]["knots"])},
                                 "Institution_reference": settings[sex]["sites"][0],
                                 **{f"Site_{i}": s for i, s in enumerate(settings[sex]["sites"][1:], start=1)}}
                                for sex in SEX_ORDER])

    # Supplementary Table S2 (formatted as in the manuscript).
    table_s2 = pd.DataFrame({
        "Sex": tests["Sex"].map({"Male": "Men", "Female": "Women"}),
        "Model": tests["Model"].map({"Basic": "Basic", "BMI_adjusted": "BMI-adjusted"}),
        "Examination-CT pairs, n": tests["N_pairs"],
        "Participants, n": tests["N_patients"],
        "p for overall age association": tests["P_age_overall"].map(format_p),
        "p for nonlinearity": tests["P_nonlinearity"].map(format_p_sig),
        "R2": tests["RCS_R_squared"].round(3),
    })

    # Supplementary Figure S1: standardized adjusted mean curves.
    pred_rows, contrast_rows = [], []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
    for ax, sex in zip(axes, SEX_ORDER):
        dat = sample.loc[sample["Sex_EN"].eq(sex)]
        ages = np.linspace(dat["Age_num"].min(), dat["Age_num"].max(), 200)
        for model, include_bmi in MODELS.items():
            fit = fits[(sex, model, "RCS")]
            pred, lo, hi = estimate(fit, mean_design(ages, dat, settings[sex], include_bmi, "RCS"))
            ax.plot(ages, pred, color=MODEL_COLORS[model], label=f"{model} (RCS)")
            ax.fill_between(ages, lo, hi, color=MODEL_COLORS[model], alpha=0.15)
            linear = fits[(sex, model, "Linear")]
            ax.plot(ages, linear.predict(mean_design(ages, dat, settings[sex], include_bmi, "Linear")),
                    color=MODEL_COLORS[model], linestyle="--", alpha=0.7)
            pred_rows += [{"Sex": sex, "Model": model, "Age": a, "Mean_VAT": m, "CI95_lower": l, "CI95_upper": u}
                          for a, m, l, u in zip(ages, pred, lo, hi)]
            for start, end in AGE_CONTRASTS:
                if not (dat["Age_num"].min() <= start < end <= dat["Age_num"].max()):
                    continue
                pair = mean_design([start, end], dat, settings[sex], include_bmi, "RCS")
                delta, lower, upper = estimate(fit, pd.DataFrame([pair.iloc[1] - pair.iloc[0]]))
                contrast_rows.append({"Sex": sex, "Model": model, "Age_from": start, "Age_to": end,
                                      "VAT_difference": delta[0], "CI95_lower": lower[0], "CI95_upper": upper[0]})
        # Rug of observed ages along the horizontal axis.
        ax.plot(dat["Age_num"], np.full(len(dat), 0.015), "|", transform=ax.get_xaxis_transform(),
                color="gray", alpha=0.08, markersize=5)
        ax.set_title(f"{sex}: {dat['PatientID'].nunique():,} participants / {len(dat):,} pairs")
        ax.set_xlabel("Age (years)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Adjusted mean VAT (L)")
    fig.suptitle("Age–VAT association: RCS (solid, 95% CI) and linear reference (dashed)")
    fig.tight_layout()
    save_figure(fig, out / "Supplementary_Figure_S1_adjusted_age_VAT", dpi=250)
    plt.close(fig)

    # Residual diagnostics for the RCS models.
    for sex in SEX_ORDER:
        dat = sample.loc[sample["Sex_EN"].eq(sex)]
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
        for row, model in enumerate(MODELS):
            fit = fits[(sex, model, "RCS")]
            for ax, x, xlabel in zip(axes[row], [fit.fittedvalues, dat["Age_num"], dat["BMI_num"]],
                                     ["Fitted VAT", "Age (years)", "BMI"]):
                ax.scatter(x, fit.resid, s=8, alpha=0.15, rasterized=True)
                smooth = sm.nonparametric.lowess(fit.resid, x, frac=0.5, it=0, return_sorted=True)
                ax.plot(smooth[:, 0], smooth[:, 1], color="#dc2626")
                ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
                ax.set_xlabel(xlabel)
                ax.set_ylabel("Residual")
                ax.set_title(f"{model}: {xlabel}", fontsize=10)
        fig.suptitle(f"{sex}: RCS model diagnostics")
        fig.tight_layout()
        save_figure(fig, out / f"Figure_diagnostics_{sex}", dpi=200)
        plt.close(fig)

    save_table(table_s2, out / "Supplementary_Table_S2.csv")
    save_table(flow, out / "Analysis_flow.csv")
    save_table(knots_table, out / "Knots_and_institution_coding.csv")
    save_table(site_summary, out / "Table_site_summary.csv")
    save_table(tests, out / "Table_RCS_tests.csv")
    save_table(pd.DataFrame(linear_rows), out / "Table_linear_reference.csv")
    save_table(pd.DataFrame(coef_rows), out / "Table_all_coefficients.csv")
    save_table(pd.DataFrame(pred_rows), out / "Table_adjusted_predictions.csv")
    save_table(pd.DataFrame(contrast_rows), out / "Table_age_interval_differences.csv")
    print(json.dumps(settings, ensure_ascii=False, indent=2))
    print(table_s2.to_string(index=False))


if __name__ == "__main__":
    main()
