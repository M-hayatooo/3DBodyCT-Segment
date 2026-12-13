"""Age- and sex-specific descriptive statistics.

Manuscript items
----------------
- Table 1: number of CT examinations and age (mean ± SD) by sex, overall and in seven
  age groups (20–29 to 80–89 years).
- Figure 2: sex-stratified box plots of VAT, SAT, and total abdominal fat volumes, WC,
  BMI, and BFP in six age groups (30–39 to 80–89 years).
- Supplementary Table S9: CT examinations and unique participants by age group and sex.
- Supplementary Table S10: mean ± SD of fat volumes and anthropometric measures by age
  group and sex, with relative differences from the 30–39-year group.

Input (config key ``analysis_dataset``; one row per examination–CT pair)
------------------------------------------------------------------------
PatientID, StudyDate_fat (CT date), Sex (男/女), Age (age at CT, e.g. "051Y"),
Visceral_Volume and Subcutaneous_Volume (mm^3), WC (cm), BMI (kg/m^2), BFP (%).

Usage
-----
    python 01_age_sex_descriptives.py --config config.toml [--out-dir DIR]
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from common import SAT, SEXES, VAT, load_analysis_dataset, load_config, parse_args, save_figure, save_table

SEX_LABEL = {"男": "Male", "女": "Female"}       # labels used in Table 1, S9, and Figure 2
SEX_ORDER = ["Male", "Female"]
COLORS = {"Male": "#0069E0", "Female": "#FF6A14"}

AGE_LABELS_7 = [f"{a}–{a + 9}" for a in range(20, 90, 10)]   # Table 1 and S9: 20–89 years
AGE_LABELS_6 = [f"{a}–{a + 9}" for a in range(30, 90, 10)]   # Figure 2 and S10: 30–89 years

# Figure 2 panels: (column, title, y-axis label, divisor)
PANELS = [
    (VAT, "Visceral Fat Volume", r"Volume (×10$^6$)", 1e6),
    (SAT, "Subcutaneous Fat Volume", r"Volume (×10$^6$)", 1e6),
    ("Total_Fat_Volume", "Total Fat Volume", r"Volume (×10$^6$)", 1e6),
    ("WC", "WC", "WC (cm)", 1),
    ("BMI", "BMI", r"BMI (kg/m$^2$)", 1),
    ("BFP", "BFP", "BFP (%)", 1),
]

# Supplementary Table S10 variables: (column, label, scale, decimals). Volumes mm^3 -> L.
S10_VARS = [
    (VAT, "VAT volume (L)", 1e-6, 2),
    (SAT, "SAT volume (L)", 1e-6, 2),
    ("Total_Fat_Volume", "Total abdominal fat volume (L)", 1e-6, 2),
    ("WC", "Waist circumference (cm)", 1, 1),
    ("BMI", "BMI (kg/m²)", 1, 1),
    ("BFP", "Body fat percentage (%)", 1, 1),
]
S10_SHORT = {"VAT volume (L)": "VAT", "SAT volume (L)": "SAT",
             "Total abdominal fat volume (L)": "Total abdominal fat volume",
             "Waist circumference (cm)": "WC", "BMI (kg/m²)": "BMI", "Body fat percentage (%)": "BFP"}


def age_group(age: pd.Series, labels: list[str]) -> pd.Series:
    """10-year age groups, left-closed (e.g. 30 <= age < 40 is '30–39')."""
    start = int(labels[0][:2])
    return pd.cut(age, range(start, start + 10 * len(labels) + 1, 10), labels=labels, right=False)


def load(cfg) -> pd.DataFrame:
    cols = ["PatientID", "StudyDate_fat", "Sex", "Age", VAT, SAT, "WC", "BMI", "BFP"]
    df = load_analysis_dataset(cfg, usecols=cols)
    if df["CT_date"].isna().any() or df["PatientID"].eq("").any():
        raise ValueError("Missing participant ID or CT date.")
    df["Sex"] = df["Sex"].astype(str).str.strip()
    if not df["Sex"].isin([s for s, _ in SEXES]).all():
        raise ValueError("Sex must be coded as 男 or 女.")
    df["Sex_label"] = df["Sex"].map(SEX_LABEL)
    df["Age_num"] = pd.to_numeric(df["Age"].astype(str).str.strip().str.upper().str.replace(r"Y$", "", regex=True),
                                  errors="coerce")
    for c in [VAT, SAT, "WC", "BMI", "BFP"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Total fat is defined only when both compartments are available.
    df["Total_Fat_Volume"] = df[VAT] + df[SAT]
    return df


def table1(df: pd.DataFrame) -> pd.DataFrame:
    """Table 1: examinations (n) and age at CT (mean ± SD, ddof=1) by sex and age group."""
    group = age_group(df["Age_num"], AGE_LABELS_7)
    rows = []
    for label in ["Overall", *AGE_LABELS_7]:
        cell = df if label == "Overall" else df.loc[group.eq(label)]
        row = {"Age group (years)": label}
        for sex in SEX_ORDER:
            age = cell.loc[cell["Sex_label"].eq(sex), "Age_num"].dropna()
            name = "Men" if sex == "Male" else "Women"
            row[f"{name}, n"] = len(age)
            row[f"{name}: age (years), mean"] = age.mean()
            row[f"{name}: age (years), SD"] = age.std(ddof=1)
            row[f"{name}: age (years), mean ± SD"] = f"{age.mean():.2f} ± {age.std(ddof=1):.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def figure2(df: pd.DataFrame, out_stem) -> None:
    """Figure 2: box plots by age group (30–89 years) and sex; outliers are not shown."""
    band = age_group(df["Age_num"], AGE_LABELS_6)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for ax, (col, title, ylabel, scale), letter in zip(axes.flat, PANELS, "abcdef"):
        for sex, offset in (("Male", -0.18), ("Female", 0.18)):
            values = [df.loc[band.eq(age) & df["Sex_label"].eq(sex), col].dropna().to_numpy() / scale
                      for age in AGE_LABELS_6]
            ax.boxplot(values, positions=[i + offset for i in range(len(AGE_LABELS_6))],
                       widths=0.30, patch_artist=True, showfliers=False,
                       boxprops={"facecolor": COLORS[sex], "alpha": 0.75},
                       medianprops={"color": "black", "linewidth": 1.2},
                       whiskerprops={"color": "black", "linewidth": 1.2},
                       capprops={"color": "black", "linewidth": 1.2})
        ax.set(title=f"({letter}) {title}", xlabel="Age Group (years)", ylabel=ylabel)
        ax.set_xticks(range(len(AGE_LABELS_6)), AGE_LABELS_6)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
    legend = [Patch(facecolor=COLORS[sex], edgecolor="black", alpha=0.75, label=sex) for sex in SEX_ORDER]
    fig.legend(handles=legend, title="Sex", loc="center left", bbox_to_anchor=(0.92, 0.5))
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    save_figure(fig, out_stem, dpi=600)
    plt.close(fig)


def table_s9(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Supplementary Table S9: CT examinations and unique participants by age group and sex.

    A CT examination is identified by participant ID and CT date. Participants with
    examinations in more than one age group would be counted once in each group; the
    total row counts unique participants across the whole dataset.
    """
    keys = ["PatientID", "CT_date"]
    if df.groupby(keys)[["Age_num", "Sex_label"]].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Inconsistent age or sex within a CT examination.")
    ct = df.drop_duplicates(keys).copy()
    if ct.groupby("PatientID")["Sex_label"].nunique(dropna=False).gt(1).any():
        raise ValueError("Inconsistent sex within a participant.")
    ct["Age group (years)"] = age_group(ct["Age_num"], AGE_LABELS_7)
    rows = []
    for label in [*AGE_LABELS_7, "Overall"]:
        cell = ct if label == "Overall" else ct.loc[ct["Age group (years)"].eq(label)]
        row = {"Age group (years)": label}
        for sex in SEX_ORDER:
            name = "Men" if sex == "Male" else "Women"
            s = cell.loc[cell["Sex_label"].eq(sex)]
            row[f"{name}: CT exams, n"] = len(s)
            row[f"{name}: participants, n"] = s["PatientID"].nunique()
        row["Total CT exams, n"] = len(cell)
        row["Total participants, n"] = cell["PatientID"].nunique()
        rows.append(row)
    audit = pd.DataFrame([
        {"Item": "Input rows (health examination–CT pairs)", "n": len(df)},
        {"Item": "Duplicate CT rows removed", "n": len(df) - len(ct)},
        {"Item": "CT examinations with age outside 20–89 or missing", "n": int(ct["Age group (years)"].isna().sum())},
        {"Item": "Participants appearing in multiple age groups",
         "n": int(ct.groupby("PatientID")["Age group (years)"].nunique().gt(1).sum())},
    ])
    return pd.DataFrame(rows), audit


def table_s10(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Supplementary Table S10: mean ± SD (ddof=1) by sex and age group (30–89 years).

    Each examination–CT pair is one observation; missing values are excluded variable by
    variable. Cells with missing values are marked with '*' and listed in the footnote.
    """
    band = age_group(df["Age_num"], AGE_LABELS_6)
    rows = []
    for sex_code, sex in SEXES:
        for age in AGE_LABELS_6:
            cell = df.loc[df["Sex"].eq(sex_code) & band.eq(age)]
            for col, label, scale, _ in S10_VARS:
                v = cell[col].dropna() * scale
                rows.append({"Sex": sex, "Age group (years)": age, "Variable": label,
                             "n_group": len(cell), "n_valid": len(v), "n_missing": len(cell) - len(v),
                             "Mean": v.mean(), "SD": v.std(ddof=1)})
    long = pd.DataFrame(rows)
    ref = long.loc[long["Age group (years)"].eq("30–39"), ["Sex", "Variable", "Mean"]]
    long = long.merge(ref.rename(columns={"Mean": "Mean_30_39"}), on=["Sex", "Variable"])
    long["Absolute difference vs 30–39"] = long["Mean"] - long["Mean_30_39"]
    long["Relative difference vs 30–39 (%)"] = (long["Mean"] / long["Mean_30_39"] - 1) * 100
    long = long.drop(columns="Mean_30_39")

    wide = []
    for _, sex in SEXES:
        sub = long.loc[long["Sex"].eq(sex)]
        n_row = {"Sex": sex, "Variable": "n"}
        for age in AGE_LABELS_6:
            n_row[age] = str(int(sub.loc[sub["Age group (years)"].eq(age), "n_group"].iloc[0]))
        wide.append(n_row)
        for _, label, _, d in S10_VARS:
            row = {"Sex": sex, "Variable": label}
            for age in AGE_LABELS_6:
                r = sub.loc[sub["Age group (years)"].eq(age) & sub["Variable"].eq(label)].iloc[0]
                row[age] = f"{r['Mean']:.{d}f} ± {r['SD']:.{d}f}" + ("*" if r["n_missing"] else "")
            wide.append(row)
    missing = long.loc[long["n_missing"].gt(0)]
    note = "; ".join(f"{S10_SHORT[r['Variable']]} in {r['Sex'].lower()} aged {r['Age group (years)']} years, "
                     f"n = {r['n_valid']} ({r['n_missing']} missing)" for _, r in missing.iterrows())
    return pd.DataFrame(wide), long, note


def main() -> None:
    args = parse_args(__doc__.splitlines()[0], __file__)
    cfg = load_config(args.config)
    out = args.out_dir
    df = load(cfg)

    print(f"Examination–CT pairs: {len(df):,}; participants: {df['PatientID'].nunique():,}; "
          f"age {df['Age_num'].mean():.2f} ± {df['Age_num'].std(ddof=1):.2f} years")

    save_table(table1(df), out / "Table1_age_sex_examinations.csv")
    figure2(df, out / "Figure2_age_sex_boxplots")

    s9, s9_audit = table_s9(df)
    save_table(s9, out / "TableS9_age_sex_examinations_participants.csv")
    save_table(s9_audit, out / "TableS9_count_audit.csv")

    s10, s10_long, s10_note = table_s10(df)
    save_table(s10, out / "TableS10_age_sex_means.csv")
    save_table(s10_long, out / "TableS10_age_sex_means_long.csv")
    in_range = age_group(df["Age_num"], AGE_LABELS_6).notna()
    (out / "TableS10_notes.txt").write_text(
        f"Pairs aged 30–89 years: {int(in_range.sum()):,} from {df.loc[in_range, 'PatientID'].nunique():,} participants "
        f"(men {int((in_range & df['Sex'].eq('男')).sum()):,}, women {int((in_range & df['Sex'].eq('女')).sum()):,}); "
        f"excluded (age outside 30–89): {int((~in_range).sum())}.\n"
        + (f"*Values calculated from available data: {s10_note}.\n" if s10_note else ""), encoding="utf-8")
    print(f"  wrote {out / 'TableS10_notes.txt'}")


if __name__ == "__main__":
    main()
