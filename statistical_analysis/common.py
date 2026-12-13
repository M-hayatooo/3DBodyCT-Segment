"""Shared helpers for the statistical analysis scripts.

All scripts read the input file locations from a TOML configuration file
(see ``config.example.toml``) and write tables (CSV) and figures (PNG/PDF)
to an output directory. No individual-level data are included in this
repository.
"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# Sex labels as coded in the health-checkup records (男 = men, 女 = women).
SEXES = [("男", "Men"), ("女", "Women")]
SEX_EN = dict(SEXES)

# Column names in the analysis dataset.
VAT = "Visceral_Volume"       # CT-derived VAT volume (mm^3), S1 centroid (inclusive) to T12 centroid (exclusive)
SAT = "Subcutaneous_Volume"   # CT-derived SAT volume (mm^3)
TOTAL = "Total_Volume"        # VAT + SAT (derived)
UMBILICAL_AREA = "2DAbdomenCT"  # umbilical-level visceral fat area from the health-checkup system
METABOLIC = {"最高血圧": "SBP", "最低血圧": "DBP", "血糖": "Glucose", "中性脂肪": "Triglycerides"}

CONFIG_KEYS = {
    "analysis_dataset": "Analysis dataset: one row per examination-CT pair (3,608 rows).",
    "slice_measurements": "Single-slice VAT/SAT areas at L1-L5 for each CT (PatientID, StudyDate=YYYYMMDD).",
    "all_ct_measurements": "CT-derived fat volumes for all processed 2023 CT examinations (selection-bias analysis).",
    "scan_parameters": "DICOM-derived acquisition/reconstruction parameters, one record per series.",
    "scan_parameters_private": "Updated DICOM extract with private reconstruction tags (matched by SeriesInstanceUID).",
}


def parse_args(description: str, script_file: str) -> argparse.Namespace:
    """Common command-line interface: --config and --out-dir."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=HERE / "config.toml",
                        help="TOML file with input paths (default: config.toml next to the scripts).")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: outputs/<script name>).")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = HERE / "outputs" / Path(script_file).stem
    args.out_dir.mkdir(parents=True, exist_ok=True)
    return args


def load_config(path: Path) -> dict[str, Path]:
    """Read input paths from the [paths] table of a TOML file.

    Relative paths are resolved against the directory containing the TOML file.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Copy config.example.toml to config.toml and edit the paths.")
    with path.open("rb") as f:
        raw = tomllib.load(f)["paths"]
    return {k: (path.parent / Path(v).expanduser()).resolve() for k, v in raw.items()}


def norm_id(s: pd.Series) -> pd.Series:
    """Participant IDs as strings without a trailing '.0' (IDs may be read as floats)."""
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def to_date(s: pd.Series, fmt: str | None = None) -> pd.Series:
    """Dates normalized to midnight; unparseable values become NaT."""
    return pd.to_datetime(s.astype(str), format=fmt, errors="coerce").dt.normalize()


def to_numeric(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Coerce columns to float; non-numeric and infinite values become NaN."""
    df = df.copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return df


def load_analysis_dataset(cfg: dict[str, Path], usecols=None) -> pd.DataFrame:
    """Load the analysis dataset (examination-CT pairs).

    Adds ``CT_date`` (from StudyDate_fat, the CT acquisition date) and normalizes PatientID.
    Each row is one examination-CT pair; a participant may contribute more than one pair.
    """
    d = pd.read_csv(cfg["analysis_dataset"], low_memory=False, usecols=usecols)
    d["PatientID"] = norm_id(d["PatientID"])
    if "StudyDate_fat" in d:
        d["CT_date"] = to_date(d["StudyDate_fat"])
    return d


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    df.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"  wrote {path}")


def save_figure(fig, stem: Path, dpi: int = 300) -> None:
    """Save a matplotlib figure as PNG and PDF (``stem`` without extension)."""
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=dpi, bbox_inches="tight")
    print(f"  wrote {stem}.png/.pdf")


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r after pairwise deletion of missing values."""
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def cluster_bootstrap_r(frame: pd.DataFrame, pairs, rng: np.random.Generator, n_boot: int = 5000) -> pd.DataFrame:
    """Pearson r with participant-level cluster bootstrap 95% CIs (percentile method).

    Participants are resampled with replacement and all examination-CT pairs of each
    sampled participant are included together. ``pairs`` is a list of (x, y) column names.
    Fisher-z CIs (which assume independent observations) are reported for reference.
    """
    cols = sorted({c for p in pairs for c in p})
    X = frame[cols].to_numpy(dtype=float)
    idx = {c: i for i, c in enumerate(cols)}
    groups = [np.asarray(g) for g in frame.reset_index(drop=True).groupby("PatientID").indices.values()]
    boots = np.empty((n_boot, len(pairs)))
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        Xb = X[np.concatenate([groups[k] for k in pick])]
        boots[b] = [pearson_r(Xb[:, idx[a]], Xb[:, idx[c]]) for a, c in pairs]
    rows = []
    for k, (a, c) in enumerate(pairs):
        x, y = X[:, idx[a]], X[:, idx[c]]
        ok = np.isfinite(x) & np.isfinite(y)
        n = int(ok.sum())
        r = pearson_r(x, y)
        lo, hi = np.percentile(boots[:, k], [2.5, 97.5])
        z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
        rows.append({"x": a, "y": c, "n_pairs": n, "n_participants": frame.loc[ok, "PatientID"].nunique(),
                     "r": r, "CI95_lower": lo, "CI95_upper": hi,
                     "Fisher_CI95_lower": np.tanh(z - 1.96 * se), "Fisher_CI95_upper": np.tanh(z + 1.96 * se)})
    return pd.DataFrame(rows)


def discordance_score(d: pd.DataFrame, vat: str = VAT, wc: str = "WC") -> pd.Series:
    """VAT-WC discordance score within one sex.

    VAT and WC are z-standardized (sample SD), D = zVAT - zWC, and D is standardized again.
    """
    z_vat = (d[vat] - d[vat].mean()) / d[vat].std(ddof=1)
    z_wc = (d[wc] - d[wc].mean()) / d[wc].std(ddof=1)
    diff = z_vat - z_wc
    return (diff - diff.mean()) / diff.std(ddof=1)


def discordance_group(score: pd.Series, threshold: float = 1.5) -> pd.Series:
    """Groups by discordance score; values exactly on the threshold are concordant."""
    return pd.Series(np.select([score.gt(threshold), score.lt(-threshold)],
                               ["High VAT / Low WC", "Low VAT / High WC"], "Concordant"), index=score.index)
