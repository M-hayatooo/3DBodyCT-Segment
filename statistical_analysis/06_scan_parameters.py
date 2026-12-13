"""Supplementary Table S1 and the CT acquisition values reported in the Methods.

Manuscript items
----------------
* Supplementary Table S1: site-specific CT acquisition and reconstruction parameters.
* Methods, "CT acquisition and reconstruction": overall ranges (tube current, exposure,
  acquisition FOV, reconstruction diameter), patient-position counts, and the subset of
  series with private reconstruction tags (reconstruction interval and filter label).

Inputs (config keys)
--------------------
* analysis_dataset: PatientID, StudyDate_fat (CT date), InstitutionName,
  ManufacturerModelName, AccessionNumber, AcquisitionTime.
* scan_parameters: DICOM-derived records, one row per series (PatientID, StudyDate,
  SeriesInstanceUID, Modality, ImageType, InstitutionName, ManufacturerModelName,
  AccessionNumber, AcquisitionTime and the acquisition/reconstruction attributes).
* scan_parameters_private: updated extract with the private tags ToshibaReconstructionInterval,
  ToshibaReconstructionFilter, ReconstructionInterval, ReconstructionIntervalSource and
  ToshibaPrivateCreator, plus the same identifying columns.

Linkage
-------
Examinations are linked to scan records by participant ID and CT date. Localizer, derived
and non-CT series are excluded; examinations with more than one candidate series are not
used, and linked records must agree on institution, scanner model, accession number and
acquisition time. Each CT examination is summarized once. Private-tag values are added only
for series with an exact SeriesInstanceUID match whose examination metadata also agree.

Outputs contain aggregate values only (no identifiers).
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from common import load_config, parse_args, save_table

SITE_ORDER = ["TOKYO MIDTOWN CLINIC", "Midtown Clinic Ariake", "Midtown Nihonbashi"]
SITE_LABEL = {"TOKYO MIDTOWN CLINIC": "Tokyo Midtown Clinic",
              "Midtown Clinic Ariake": "Midtown Clinic Ariake",
              "Midtown Nihonbashi": "Midtown Nihonbashi"}
CHECK_COLS = ["InstitutionName", "ManufacturerModelName", "AccessionNumber", "AcquisitionTime"]
KEYS = ["_patient_key", "_ct_date_key"]

# Numeric DICOM attributes and their validity rule.
NUMERIC_RULES = {
    "KVP": "positive", "XRayTubeCurrent": "nonnegative", "ExposureTime": "positive",
    "Exposure": "nonnegative", "SliceThickness": "positive", "Rows": "integer", "Columns": "integer",
    "ReconstructionDiameter": "positive", "DataCollectionDiameter": "positive",
    "SpiralPitchFactor": "positive", "RevolutionTime": "positive",
    "SingleCollimationWidth": "positive", "TotalCollimationWidth": "positive",
    "TableFeedPerRotation": "signed", "CTDIvol": "nonnegative",
}
PRIVATE_COLS = ["ToshibaReconstructionInterval", "ToshibaReconstructionFilter",
                "ReconstructionInterval", "ReconstructionIntervalSource", "ToshibaPrivateCreator"]
SCAN_MODE = {"HELICAL_CT": "Helical", "AXIAL": "Axial"}


# ---------------------------------------------------------------- normalization
def clean_text(series: pd.Series) -> pd.Series:
    result = series.astype("string").str.strip()
    return result.mask(result.str.lower().isin(["", "nan", "none", "null", "<na>"]))


def normalize_id(series: pd.Series) -> pd.Series:
    return clean_text(series).str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def normalize_date(series: pd.Series) -> pd.Series:
    """Parse YYYYMMDD, YYYY-MM-DD and YYYY/MM/DD explicitly."""
    text = clean_text(series).str.replace(r"^(\d{8})\.0+$", r"\1", regex=True)
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for pattern, fmt in [(r"\d{8}", "%Y%m%d"), (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"),
                         (r"\d{4}/\d{2}/\d{2}", "%Y/%m/%d")]:
        mask = text.str.fullmatch(pattern, na=False)
        result.loc[mask] = pd.to_datetime(text.loc[mask], format=fmt, errors="coerce")
    return result


def normalize_decimal_text(value):
    """Compare identifiers/times written as '123' vs '123.0' without float conversion."""
    if pd.isna(value) or not str(value).strip():
        return pd.NA
    text = str(value).strip()
    try:
        number = Decimal(text)
        return format(number.normalize(), "f") if number.is_finite() else pd.NA
    except InvalidOperation:
        return text


def comparable(series: pd.Series, col: str) -> pd.Series:
    s = clean_text(series)
    if col == "PatientID":
        return normalize_id(s)
    if col == "StudyDate":
        return normalize_date(s).astype("string")
    if col in {"AccessionNumber", "AcquisitionTime"}:
        return s.map(normalize_decimal_text).astype("string")
    return s


def to_valid_number(series: pd.Series, rule: str) -> pd.Series:
    values = pd.to_numeric(clean_text(series), errors="coerce").astype(float)
    valid = pd.Series(np.isfinite(values), index=values.index)
    if rule == "positive":
        valid &= values.gt(0)
    elif rule == "nonnegative":
        valid &= values.ge(0)
    elif rule == "integer":
        valid &= values.gt(0) & values.eq(np.floor(values))
    return values.where(valid)


# ---------------------------------------------------------------- linkage
def link_scan_records(cohort: pd.DataFrame, scan: pd.DataFrame):
    """Link analysis rows to one scan record per CT examination."""
    c = cohort.copy().reset_index(drop=True)
    c["_patient_key"] = normalize_id(c["PatientID"])
    c["_ct_date_key"] = normalize_date(c["StudyDate_fat"])

    s = scan.copy().reset_index(drop=True)
    for col in s:
        s[col] = clean_text(s[col])
    n_exact_duplicates = int(s.duplicated().sum())
    s = s.drop_duplicates().copy()
    s["_patient_key"] = normalize_id(s["PatientID"])
    s["_ct_date_key"] = normalize_date(s["StudyDate"])
    tokens = s["ImageType"].fillna("").map(lambda v: set(str(v).upper().split("\\")))
    excluded_type = tokens.map(lambda t: bool(t & {"LOCALIZER", "DERIVED"}))
    non_ct = s["Modality"].fillna("").str.upper().ne("CT")
    invalid_key = s[KEYS].isna().any(axis=1)
    missing_uid = s["SeriesInstanceUID"].isna()
    if (s["SeriesInstanceUID"].notna() & s.duplicated("SeriesInstanceUID", keep=False)).any():
        raise ValueError("Different scan records share a SeriesInstanceUID.")
    valid = s.loc[~(excluded_type | non_ct | invalid_key | missing_uid)].copy()

    n_candidates = valid.groupby(KEYS).size().rename("_n_candidates")
    audit = c.merge(n_candidates, on=KEYS, how="left", validate="many_to_one")
    audit["_n_candidates"] = audit["_n_candidates"].fillna(0).astype(int)
    audit["status"] = np.select(
        [audit[KEYS].isna().any(axis=1), audit["_n_candidates"].eq(0), audit["_n_candidates"].gt(1)],
        ["invalid key", "no CT record", "multiple candidate series"], default="candidate")
    unique = valid.loc[~valid.duplicated(KEYS, keep=False)]
    audit = audit.merge(unique.rename(columns={k: "scan__" + k for k in unique if k not in KEYS}),
                        on=KEYS, how="left", validate="many_to_one")

    candidate = audit["status"].eq("candidate")
    conflict = pd.Series(False, index=audit.index)
    checks = []
    for col in CHECK_COLS:
        left, right = comparable(audit[col], col), comparable(audit["scan__" + col], col)
        available = candidate & left.notna() & right.notna()
        different = available & left.ne(right).fillna(False)
        conflict |= different
        checks.append({"Field": col, "Comparable rows": int(available.sum()),
                       "Agreeing rows": int((available & ~different).sum()),
                       "Conflicting rows": int(different.sum())})
    audit.loc[candidate & conflict, "status"] = "metadata conflict"
    audit.loc[candidate & ~conflict, "status"] = "linked"

    exams = audit.loc[audit["status"].eq("linked")].drop_duplicates(KEYS)
    records = pd.DataFrame({col: exams["scan__" + col].to_numpy() for col in scan.columns})
    input_audit = pd.DataFrame([
        ("Scan records", len(scan)), ("Exact duplicate records removed", n_exact_duplicates),
        ("Non-CT records", int(non_ct.sum())), ("Localizer/derived records", int(excluded_type.sum())),
        ("Records with invalid linkage key", int(invalid_key.sum())),
        ("Records without SeriesInstanceUID", int(missing_uid.sum())),
        ("Valid CT candidate records", len(valid)),
        ("CT examinations with multiple candidate series", int(n_candidates.gt(1).sum())),
        ("Linked CT examinations summarized", len(records)),
    ], columns=["Item", "n"])
    return audit, records, pd.DataFrame(checks), input_audit


def link_private_tags(records: pd.DataFrame, private: pd.DataFrame) -> pd.DataFrame:
    """Exact SeriesInstanceUID match plus agreement of examination metadata."""
    private = private.copy()
    if private["SeriesInstanceUID"].duplicated().any():
        raise ValueError("Duplicate SeriesInstanceUID in the private-tag extract.")
    joined = records.merge(private, on="SeriesInstanceUID", how="inner",
                           suffixes=("_base", "_new"), validate="one_to_one")
    for col in ["PatientID", "StudyDate", *CHECK_COLS]:
        if not comparable(joined[col + "_base"], col).eq(comparable(joined[col + "_new"], col)).all():
            raise ValueError(f"Private-tag extract disagrees with the linked record on {col}.")
    joined["InstitutionName"] = joined["InstitutionName_base"]
    return joined[["InstitutionName", *PRIVATE_COLS]]


# ---------------------------------------------------------------- formatting
def fmt_number(x: float, decimals: int | None) -> str:
    return f"{x:.{decimals}f}" if decimals is not None else f"{x:g}"


def fmt_range(values: pd.Series, decimals: int | None = None) -> str:
    v = values.dropna()
    if v.empty:
        return "Not recorded"
    lo, hi = v.min(), v.max()
    return fmt_number(lo, decimals) if lo == hi else f"{fmt_number(lo, decimals)}–{fmt_number(hi, decimals)}"


def fmt_counts(values: pd.Series, missing_label: str = "missing", mapping=None) -> str:
    counts = values.dropna().map(mapping or (lambda x: x)).value_counts()
    parts = [f"{k}: {n:,}" for k, n in counts.items()]
    if values.isna().any():
        parts.append(f"{missing_label}: {int(values.isna().sum()):,}")
    return "; ".join(parts)


def fmt_values(values: pd.Series, mapping=None) -> str:
    """Single recorded value, or value counts when more than one value is present."""
    v = values.dropna().map(mapping or (lambda x: x))
    return v.iloc[0] if v.nunique() == 1 and not values.isna().any() else fmt_counts(values, mapping=mapping)


def site_column(g: pd.DataFrame, p: pd.DataFrame) -> list[str]:
    n = len(g)
    interval = to_valid_number(p["ReconstructionInterval"], "positive")
    filters = p["ToshibaReconstructionFilter"].dropna()
    return [
        f"{n:,}",
        fmt_values(g["ManufacturerModelName"]),
        fmt_values(g["Manufacturer"]),
        fmt_counts(g["PatientPosition"]),
        fmt_values(g["ScanOptions"], SCAN_MODE),
        fmt_range(g["KVP"]),
        fmt_range(g["XRayTubeCurrent"]),
        fmt_range(g["Exposure"]),
        fmt_counts(g["ExposureModulationType"]),
        fmt_range(g["RevolutionTime"]),
        f"{fmt_range(g['TotalCollimationWidth'])} / {fmt_range(g['SingleCollimationWidth'])}",
        fmt_range(g["SpiralPitchFactor"]),
        fmt_range(g["TableFeedPerRotation"]),
        fmt_range(g["DataCollectionDiameter"]),
        fmt_range(g["ReconstructionDiameter"], decimals=3),
        fmt_values(g["Matrix"]),
        fmt_range(g["SliceThickness"]),
        fmt_values(g["ConvolutionKernel"]),
        (f"{fmt_range(interval)} ({interval.notna().sum():,}/{n:,})" if interval.notna().any()
         else f"Not verified (0/{n:,})"),
        ("; ".join(f"{k} (n = {v:,})" for k, v in filters.value_counts().items())
         if len(filters) else "Not verified"),
        fmt_range(g["CTDIvol"]),
        "Not established",
    ]


S1_ROWS = [
    "CT examinations, n", "Scanner model (DICOM entry)", "Manufacturer (DICOM entry)", "Patient position, n",
    "Acquisition mode", "Tube voltage (kVp)", "Recorded tube current (mA)", "Recorded exposure (mAs)",
    "Exposure modulation (recorded labels), n", "Gantry rotation time (s)",
    "Total / single collimation width (mm)", "Helical pitch", "Table feed (mm/rotation)",
    "Acquisition FOV diameter (mm)", "Reconstruction diameter (mm)", "Stored image matrix (rows × columns)",
    "Reconstructed slice thickness (mm)", "Reconstruction kernel",
    "Reconstruction interval (mm), verified subset¹", "Private reconstruction-filter label, verified subset¹",
    "CTDIvol (mGy)²", "AEC settings / low-dose protocol designation",
]


def main() -> None:
    args = parse_args(__doc__.splitlines()[0], __file__)
    cfg = load_config(args.config)
    out = args.out_dir

    # Read as strings to keep accession numbers and times exact.
    cohort = pd.read_csv(cfg["analysis_dataset"], dtype="string", encoding="utf-8-sig",
                         usecols=["PatientID", "StudyDate_fat", *CHECK_COLS])
    scan = pd.read_csv(cfg["scan_parameters"], dtype="string", encoding="utf-8-sig")
    private = pd.read_csv(cfg["scan_parameters_private"], dtype="string", encoding="utf-8-sig")

    audit, records, metadata_check, input_audit = link_scan_records(cohort, scan)
    n_linked_rows = int(audit["status"].eq("linked").sum())
    if n_linked_rows != len(cohort):
        print(f"WARNING: {len(cohort) - n_linked_rows} analysis rows were not linked; "
              "parameters are summarized for linked examinations only.")
    counts = pd.DataFrame([
        ("Analysis rows (examination-CT pairs)", len(cohort)),
        ("Participants", audit["_patient_key"].nunique()),
        ("CT examinations", len(audit.drop_duplicates(KEYS))),
        ("Linked analysis rows", n_linked_rows),
        ("Linked CT examinations summarized", len(records)),
        ("Linked series", records["SeriesInstanceUID"].nunique()),
    ], columns=["Item", "n"])
    status = audit["status"].value_counts().rename_axis("Linkage status").reset_index(name="Analysis rows")

    params = records.copy()
    for col in params:
        params[col] = clean_text(params[col])
    for col, rule in NUMERIC_RULES.items():
        params[col] = to_valid_number(params[col], rule)
    ok = params[["Rows", "Columns"]].notna().all(axis=1)
    params["Matrix"] = pd.Series(pd.NA, index=params.index, dtype="string")
    params.loc[ok, "Matrix"] = (params.loc[ok, "Rows"].astype(int).astype(str) + " × "
                                + params.loc[ok, "Columns"].astype(int).astype(str))

    priv = link_private_tags(records, private)

    # Supplementary Table S1 (rows = parameters, columns = sites).
    sites = [s for s in SITE_ORDER if s in set(params["InstitutionName"])]
    sites += sorted(set(params["InstitutionName"].dropna()) - set(sites))
    table = pd.DataFrame({"Parameter": S1_ROWS})
    for site in sites:
        table[SITE_LABEL.get(site, site)] = site_column(params.loc[params["InstitutionName"].eq(site)],
                                                        priv.loc[priv["InstitutionName"].eq(site)])
    save_table(table, out / "Supplementary_Table_S1.csv")

    # Values quoted in the Methods (all linked examinations).
    n_exam = len(params)
    position = params["PatientPosition"].value_counts()
    methods = pd.DataFrame([
        ("CT examinations summarized", f"{n_exam:,}"),
        ("Acquisition mode", fmt_values(params["ScanOptions"], SCAN_MODE)),
        ("Tube voltage (kVp)", fmt_range(params["KVP"])),
        ("Gantry rotation time (s)", fmt_range(params["RevolutionTime"])),
        ("Recorded tube current (mA)", fmt_range(params["XRayTubeCurrent"])),
        ("Recorded exposure (mAs)", fmt_range(params["Exposure"])),
        ("Total collimation width (mm)", fmt_range(params["TotalCollimationWidth"])),
        ("Acquisition FOV diameter (mm)", fmt_range(params["DataCollectionDiameter"])),
        ("Reconstruction diameter (mm)", fmt_range(params["ReconstructionDiameter"], decimals=3)),
        ("Stored image matrix", fmt_values(params["Matrix"])),
        ("Reconstructed slice thickness (mm)", fmt_range(params["SliceThickness"])),
        ("Patient position, feet-first supine (FFS), n", f"{int(position.get('FFS', 0)):,}"),
        ("Patient position, feet-first prone (FFP), n", f"{int(position.get('FFP', 0)):,}"),
        ("Patient position, other or missing, n",
         f"{n_exam - int(position.get('FFS', 0)) - int(position.get('FFP', 0)):,}"),
        ("Series with private-tag metadata, n", f"{len(priv):,}"),
        ("Private-tag coverage (%)", f"{100 * len(priv) / n_exam:.1f}"),
        *[(f"Series with private-tag metadata, {SITE_LABEL.get(s, s)}, n",
           f"{int(priv['InstitutionName'].eq(s).sum()):,}") for s in sites],
        ("Reconstruction interval in private-tag subset (mm)",
         fmt_range(to_valid_number(priv["ReconstructionInterval"], "positive"))),
        ("Reconstruction interval source", fmt_values(priv["ReconstructionIntervalSource"])),
        *[(f"Private reconstruction-filter label, {SITE_LABEL.get(s, s)}",
           fmt_values(priv.loc[priv["InstitutionName"].eq(s), "ToshibaReconstructionFilter"]) or "Not verified")
          for s in sites],
        ("Standard ReconstructionAlgorithm values recorded, n", f"{int(params['ReconstructionAlgorithm'].notna().sum()):,}"),
    ], columns=["Item", "Value"])
    save_table(methods, out / "Methods_CT_acquisition_values.csv")

    save_table(counts, out / "linkage_counts.csv")
    save_table(status, out / "linkage_status.csv")
    save_table(metadata_check, out / "linkage_metadata_check.csv")
    save_table(input_audit, out / "scan_input_audit.csv")

    print(table.to_string(index=False))
    print()
    print(methods.to_string(index=False))


if __name__ == "__main__":
    main()
