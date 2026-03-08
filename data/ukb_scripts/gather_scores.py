#!/usr/bin/env python
# coding: utf-8
"""
gather_scores.py
================
Compute derived clinical scores from raw UKB fields and integrate them
into the Delphi training pipeline as continuous biomarkers and/or
categorical expansion-pack tokens.

Categorical tokens use locally-constructed tokenizer dicts passed directly
to build_expansion_pack(), following the same pattern as the CHIP and
operations expansion pack scripts. Token IDs are allocated per-score
starting from the current global max, but no global mutable registry is
maintained at import time.

Runs on DNAnexus RAP (PySpark) or locally (Pandas), mirroring the
branching pattern in utils.py.
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from delphi import DAYS_PER_YEAR
from delphi.env import DELPHI_DATA_DIR, IN_RAP

from utils import (
    _long_assessment_age,
    all_ukb_participants,
    build_biomarker,
    build_expansion_pack,
    index_by_visit,
    init_expansion_pack_p2i,
    load_biomarker_df,
    load_fid,
    load_fids,
)

if IN_RAP:
    from utils_rap import VISITS, assessment_age, month_of_birth
else:
    from utils_codon import VISITS, assessment_age, month_of_birth


# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
BIOMARKER_DIR = Path(DELPHI_DATA_DIR) / "ukb_real_data" / "biomarkers"
EXPANSION_BASE_DIR = Path(DELPHI_DATA_DIR) / "ukb_real_data"

# Assessment visits that carry blood-draw data
BLOOD_VISITS = ["init_assess", "1st_repeat_assess"]
ALL_VISITS = ["init_assess", "1st_repeat_assess", "img", "1st_repeat_img"]

# ---------------------------------------------------------------------------
# Read existing tokenizer to determine the next free ID.
# This is read once at module load to establish the starting offset.
# No global mutable token registry is maintained — each score builds its
# own local tokenizer dict at processing time.
# ---------------------------------------------------------------------------
TOKENIZER_PATH = Path("dictionary/tokenizer.yaml")
with open(TOKENIZER_PATH, "r") as _f:
    _existing_tokenizer: dict[str, int] = yaml.safe_load(_f)
_BASE_NEXT_TOKEN_ID = max(_existing_tokenizer.values()) + 1


# ---------------------------------------------------------------------------
# ScoreDefinition dataclass
# ---------------------------------------------------------------------------
@dataclass
class ScoreDefinition:
    """
    Captures everything needed to compute, store, and integrate one
    derived clinical score.

    Attributes
    ----------
    name : str
        Short snake_case identifier (directory name and panel key).
    required_fids : dict[str, str]
        UKB field-ID (str) -> human-readable feature name.
    required_covariates : list[str]
        Extra columns needed: "age", "sex", "icd_flags", etc.
    formula_fn : Callable[[pd.DataFrame], pd.DataFrame]
        Accepts a long DataFrame indexed by (pid, visit). Must produce:
          - one column per entry in ``features`` for continuous output
          - column "bin" (str token name) for categorical output
    output_type : str
        One of "continuous", "categorical", "both".
    bin_labels : list[str]
        Ordered list of categorical bin token names. Order determines
        local token ID assignment. Empty list for continuous-only scores.
    visits : list[str]
        Assessment visits to include.
    features : list[str] | None
        Column names for continuous output. Defaults to [name].
    custom_loader : Callable | None
        Overrides standard load_biomarker_df() if set.
    """

    name: str
    required_fids: dict[str, str]
    required_covariates: list[str] = field(default_factory=list)
    formula_fn: Callable[[pd.DataFrame], pd.DataFrame] = field(
        default=lambda df: df
    )
    output_type: str = "both"
    bin_labels: list[str] = field(default_factory=list)
    visits: list[str] = field(default_factory=lambda: BLOOD_VISITS)
    features: list[str] | None = None
    custom_loader: Callable | None = None

    def __post_init__(self):
        if self.features is None:
            self.features = [self.name]
        if self.output_type in ("categorical", "both"):
            assert len(self.bin_labels) > 0, (
                f"Score '{self.name}' is categorical but bin_labels is empty"
            )


# ===========================================================================
# Local tokenizer builder
# ===========================================================================


def build_score_tokenizer(
    bin_labels: list[str],
    offset: int,
) -> dict[str, int]:
    """
    Build a local tokenizer dict for one score's categorical bins.

    Args:
        bin_labels: ordered list of token names for this score.
        offset: starting token ID (exclusive of existing vocabulary).

    Returns:
        dict mapping token name -> globally unique token ID.
    """
    return {label: offset + i for i, label in enumerate(bin_labels)}


# ===========================================================================
# Score formulas
# ===========================================================================


# ---------- HbA1c bins -----------------------------------------------------
# Reference: ADA Standards of Medical Care in Diabetes (2023)
#   Normal:       < 42 mmol/mol
#   Pre-diabetic: 42-47 mmol/mol
#   Diabetic:     >= 48 mmol/mol
# UKB field 30750 is in mmol/mol.
# ---------------------------------------------------------------------------
def _compute_hba1c_bins(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    v = df["30750"]
    df["hba1c_score"] = v
    df["bin"] = pd.cut(
        v,
        bins=[-np.inf, 42.0, 48.0, np.inf],
        labels=["hba1c_normal", "hba1c_prediabetic", "hba1c_diabetic"],
        right=False,
    ).astype(str)
    return df


# ---------- MELD score -----------------------------------------------------
# Reference: Kamath PS, et al. Hepatology 2001;33:464-470
# MELD = 10 * (0.957*ln(creat mg/dL) + 0.378*ln(bili mg/dL) + 1.120*ln(INR) + 0.643)
#
# UKB fields:
#   30840 - total bilirubin (umol/L) -> mg/dL: / 17.1
#   30700 - creatinine (umol/L)      -> mg/dL: / 88.4
#   30530 - sodium (mmol/L) — used in MELD-Na correction (UNOS 2016)
#
# WARNING: INR not available in UKB biochemistry. We set INR=1 (ln(INR)=0)
# and apply MELD-Na sodium correction. This underestimates MELD for subjects
# with coagulopathy but is acceptable for the largely healthy UKB cohort.
# ---------------------------------------------------------------------------
def _compute_meld(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    print("  WARNING: MELD computed with INR=1 approximation "
          "(INR unavailable in UKB)")
    bili_mgdl = np.maximum(df["30840"] / 17.1, 1.0)
    creat_mgdl = np.maximum(df["30700"] / 88.4, 1.0)
    na = df["30530"].clip(125.0, 137.0)

    meld_base = 10.0 * (
        0.957 * np.log(creat_mgdl)
        + 0.378 * np.log(bili_mgdl)
        + 1.120 * np.log(1.0)
        + 0.643
    )
    meld_base = meld_base.clip(lower=6.0, upper=40.0)
    meld_na = (
        meld_base
        + 1.32 * (137.0 - na)
        - 0.033 * meld_base * (137.0 - na)
    )
    meld_na = meld_na.clip(lower=6.0, upper=40.0)

    df["meld"] = meld_na
    df["bin"] = pd.cut(
        meld_na,
        bins=[-np.inf, 10.0, 20.0, np.inf],
        labels=["meld_mild", "meld_moderate", "meld_severe"],
        right=True,
    ).astype(str)
    return df


# ---------- FIB-4 index ----------------------------------------------------
# Reference: Sterling RK, et al. Hepatology 2006;43:1317-1325
# FIB-4 = (Age[yr] * AST[U/L]) / (Platelet[10^9/L] * sqrt(ALT[U/L]))
# UKB: 30650 AST, 30620 ALT, 30080 platelet. Age from _long_assessment_age().
# Thresholds (McPherson 2017): <1.30 low, 1.30-2.67 indeterminate, >2.67 high
# ---------------------------------------------------------------------------
def _compute_fib4(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    age_years = df["age_covariate"]
    fib4 = (age_years * df["30650"]) / (df["30080"] * np.sqrt(df["30620"]))
    df["fib4"] = fib4
    df["bin"] = pd.cut(
        fib4,
        bins=[-np.inf, 1.30, 2.67, np.inf],
        labels=["fib4_low", "fib4_indeterminate", "fib4_high"],
        right=True,
    ).astype(str)
    return df


# ---------- PHQ-9 depression score -----------------------------------------
# Reference: Kroenke K, Spitzer RL, Williams JBW. J Gen Intern Med 2001;16:606
# Sum of 9 items (0-3 each). UKB online mental health fields 20514-20522.
# Field 20400 = questionnaire completion date.
# Thresholds: 0-4 minimal, 5-9 mild, 10-14 moderate, 15-19 mod-severe, 20-27 severe
#
# Uses a custom_loader because the mental health questionnaire was collected
# outside the assessment centre schedule — its data has a different instance
# structure and requires its own completion date for the time axis.
# ---------------------------------------------------------------------------
PHQ9_ITEM_FIDS = [str(fid) for fid in range(20514, 20523)]
PHQ9_DATE_FID = "20400"


def _load_phq9_data(preload: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Custom loader for PHQ-9. Loads items + completion date (field 20400),
    computes age at completion, and returns a (pid, "mental_health")-indexed
    DataFrame with column _phq9_age_years carrying the time axis.
    """
    item_dfs = []
    for fid in PHQ9_ITEM_FIDS:
        fdf = load_fid(fid, preload=preload)
        s = fdf.iloc[:, 0]
        s.name = fid
        item_dfs.append(s)
    items_df = pd.concat(item_dfs, axis=1)
    items_df.index.name = "pid"

    date_df = load_fid(PHQ9_DATE_FID, preload=preload)
    completion_date = date_df.iloc[:, 0]
    completion_date.name = "completion_date"

    mob = month_of_birth()
    yob_df = load_fid("34", preload=preload)
    yob = yob_df.iloc[:, 0]
    yob.name = "year_of_birth"

    merged = pd.concat(
        [items_df, completion_date, mob, yob], axis=1, join="inner"
    )
    merged["completion_date"] = pd.to_datetime(merged["completion_date"])

    mob_col = mob.name if hasattr(mob, "name") and mob.name in merged.columns else (
        [c for c in merged.columns
         if c not in PHQ9_ITEM_FIDS
         and c not in ["completion_date", "year_of_birth"]][0]
    )

    merged["dob"] = pd.to_datetime(
        merged["year_of_birth"].astype(int).astype(str)
        + "-"
        + merged[mob_col].astype(int).astype(str).str.zfill(2)
        + "-01"
    )
    merged["age_years"] = (
        (merged["completion_date"] - merged["dob"]).dt.days / DAYS_PER_YEAR
    )

    valid = merged["completion_date"].notna() & merged["age_years"].notna()
    for fid in PHQ9_ITEM_FIDS:
        valid &= merged[fid].notna()
    merged = merged[valid]
    print(f"  PHQ-9 custom loader: {len(merged)} valid observations")

    merged = merged[PHQ9_ITEM_FIDS + ["age_years"]]
    merged.index.name = "pid"
    merged["visit"] = "mental_health"
    merged = merged.set_index("visit", append=True)
    merged = merged.rename(columns={"age_years": "_phq9_age_years"})

    return merged


def _compute_phq9(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    phq9_sum = df[PHQ9_ITEM_FIDS].sum(axis=1)
    df["phq9"] = phq9_sum
    df["bin"] = pd.cut(
        phq9_sum,
        bins=[-np.inf, 5, 10, 15, 20, np.inf],
        labels=[
            "phq9_minimal", "phq9_mild", "phq9_moderate",
            "phq9_moderately_severe", "phq9_severe",
        ],
        right=False,
    ).astype(str)
    return df


# ---------- Townsend deprivation index -------------------------------------
# Reference: Townsend P et al. Health and Deprivation. Routledge, 1988.
# UKB field 189. Single area-based value at recruitment. Continuous only.
# ---------------------------------------------------------------------------
def _compute_townsend(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["townsend"] = df["189"]
    return df


# ---------- eGFR (CKD-EPI 2021) -------------------------------------------
# Reference: Inker LA, et al. N Engl J Med 2021;385:1737-1749
# UKB: 30700 creatinine (umol/L -> mg/dL: /88.4), 31 sex. Age in years.
# CKD thresholds (KDIGO 2012): >=90 normal, 60-89 mild, 30-59 moderate, <30 severe
# ---------------------------------------------------------------------------
def _compute_egfr(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    scr = df["30700"] / 88.4
    age_years = df["age_covariate"]
    is_female = df["sex_covariate"] == 0

    kappa = np.where(is_female, 0.7, 0.9)
    alpha = np.where(is_female, -0.241, -0.302)
    scr_ratio = scr / kappa

    egfr = np.where(
        scr_ratio <= 1.0,
        142.0 * np.power(scr_ratio, alpha) * np.power(0.9938, age_years),
        142.0 * np.power(scr_ratio, -1.200) * np.power(0.9938, age_years),
    )
    df["egfr"] = egfr
    df["bin"] = pd.cut(
        egfr,
        bins=[-np.inf, 30.0, 60.0, 90.0, np.inf],
        labels=["ckd_severe", "ckd_moderate", "ckd_mild", "ckd_normal"],
        right=False,
    ).astype(str)
    return df


# ---------- AST/ALT ratio (De Ritis) --------------------------------------
# Reference: Giannini E, et al. Am J Gastroenterol 2003;98:2391
# UKB: 30650 AST, 30620 ALT. <=1 normal, 1-2 elevated, >2 high
# ---------------------------------------------------------------------------
def _compute_ast_alt_ratio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ratio = df["30650"] / df["30620"]
    df["ast_alt_ratio"] = ratio
    df["bin"] = pd.cut(
        ratio,
        bins=[-np.inf, 1.0, 2.0, np.inf],
        labels=["deritis_normal", "deritis_elevated", "deritis_high"],
        right=True,
    ).astype(str)
    return df


# ---------- Non-HDL cholesterol --------------------------------------------
# Reference: JBS3 2014. Non-HDL = total chol - HDL (mmol/L in UKB).
# UKB: 30690 cholesterol, 30760 HDL. <3.8 optimal, 3.8-4.8 border, >4.8 elevated
# ---------------------------------------------------------------------------
def _compute_non_hdl(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    non_hdl = df["30690"] - df["30760"]
    df["non_hdl"] = non_hdl
    df["bin"] = pd.cut(
        non_hdl,
        bins=[-np.inf, 3.8, 4.8, np.inf],
        labels=["nonhdl_optimal", "nonhdl_borderline", "nonhdl_elevated"],
        right=True,
    ).astype(str)
    return df


# ---------- TyG index -----------------------------------------------------
# Reference: Simental-Mendia LE, et al. Eur J Clin Invest 2012
# TyG = ln(TG[mg/dL] * Glu[mg/dL] / 2)
# UKB: 30870 TG (mmol/L *88.57), 30740 glucose (mmol/L *18.02)
# <8.5 low, 8.5-9.0 moderate, >9.0 high
# ---------------------------------------------------------------------------
def _compute_tyg(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    tg_mgdl = df["30870"] * 88.57
    glu_mgdl = df["30740"] * 18.02
    tyg = np.log(tg_mgdl * glu_mgdl / 2.0)
    df["tyg"] = tyg
    df["bin"] = pd.cut(
        tyg,
        bins=[-np.inf, 8.5, 9.0, np.inf],
        labels=["tyg_low", "tyg_moderate", "tyg_high"],
        right=True,
    ).astype(str)
    return df


# ---------- CHA2DS2-VASc --------------------------------------------------
# Reference: Lip GYH, et al. Chest 2010;137:263-272
#
# Instead of a single snapshot at assessment, we recompute the score at
# every timepoint a new ICD flag is set. This gives the model a temporal
# trajectory of accumulating risk rather than a single collapsed value.
#
# Example for a female participant (sex contributes +1 throughout):
#   Age 45: hypertension recorded -> score 2 -> chadsvasc_high
#   Age 58: diabetes recorded     -> score 4 -> chadsvasc_high
#   Age 67: stroke recorded       -> score 6 -> chadsvasc_high
#
# Hypertension is detected from three sources (see _resolve_hypertension_date):
#   1. ICD I10 first-occurrence date (p131286)
#   2. Self-reported antihypertensive medication at assessment (field 6177)
#   3. Elevated SBP > 140 mmHg at assessment (field 4080)
# The earliest evidence date across all three is used, capturing treated-
# but-never-formally-coded participants that the ICD field alone misses.
#
# Score components: CHF+1, HTN+1, Age>=75+2, DM+1, Stroke+2, Vascular+1,
#                   Age65-74+1, Female+1.
# Thresholds: 0 low, 1 moderate, >=2 high.
# ---------------------------------------------------------------------------

ICD_FLAG_FIELDS = {
    "has_chf": "p131297",
    "has_hypertension": "p131286",
    "has_diabetes": "p130708",
    "has_stroke": "p131366",
    "has_vascular": "p131306",
}

# Relative weights for each flag in the CHA2DS2-VASc formula.
# Stroke is double-weighted per the original Lip et al. definition.
ICD_FLAG_WEIGHTS = {
    "has_chf": 1.0,
    "has_hypertension": 1.0,
    "has_diabetes": 1.0,
    "has_stroke": 2.0,
    "has_vascular": 1.0,
}

# Hypertension supplementary evidence fields.
HTN_SBP_FIELD = "4080"            # Systolic blood pressure, automated reading
HTN_SBP_THRESHOLD = 140.0         # mmHg — standard hypertension threshold
HTN_SELF_REPORT_FIELD = "6177"    # Self-reported medication (categorical)
# UKB field 6177 coding 4: codes indicating antihypertensive use.
HTN_MEDICATION_CODES = {
    1, 2, 3,   # 1=blood pressure medication, 2=water/fluid tablets,
               # 3=beta blockers (included as hypertension proxy per ESC guidelines)
}


def _resolve_hypertension_date(
    icd_dates: pd.DataFrame,
    assessment_age: pd.Series,
    preload: pd.DataFrame | None = None,
) -> pd.Series:
    """
    Return the earliest date at which hypertension evidence exists per pid.

    Three evidence sources, each producing at most one pseudo-date per
    participant (1970-01-01 + age_in_days):

    1. ICD I10 first-occurrence date (p131286).
    2. Antihypertensive self-report (field 6177): if any HTN_MEDICATION_CODES
       is ticked at a visit, we use that visit's assessment age as the date.
       Captures treated-and-normal participants with no I10 code.
    3. Elevated SBP > HTN_SBP_THRESHOLD at assessment (field 4080).
       Does NOT trigger for treated-and-normal readings — that case is
       handled by source 2.

    Returns a Series indexed by pid of pseudo-dates, or NaT where no
    source has evidence. _load_chadsvasc_data recovers age_years from
    pseudo-dates via (pseudo_date - 1970-01-01).days / DAYS_PER_YEAR.
    """
    # --- Source 1: ICD I10 date ---------------------------------------------
    icd_htn = pd.to_datetime(icd_dates["has_hypertension"], errors="coerce")

    # --- Source 2: Self-reported antihypertensive medication ----------------
    rx_date: pd.Series = pd.Series(
        pd.NaT, index=icd_dates.index, dtype="datetime64[ns]"
    )
    try:
        med_df = load_fid(HTN_SELF_REPORT_FIELD, preload=preload)
        for instance in [0, 1]:
            instance_cols = [
                c for c in med_df.columns
                if c.startswith(f"f.{HTN_SELF_REPORT_FIELD}.{instance}.")
            ]
            if not instance_cols:
                continue
            has_rx = med_df[instance_cols].isin(HTN_MEDICATION_CODES).any(axis=1)
            visit_label = "init_assess" if instance == 0 else "1st_repeat_assess"
            visit_age = (
                assessment_age.xs(visit_label, level="visit", drop_level=True)
                if visit_label in assessment_age.index.get_level_values("visit")
                else pd.Series(dtype=float)
            )
            pseudo_dates = pd.to_datetime(
                (visit_age * DAYS_PER_YEAR).reindex(has_rx.index),
                unit="D", origin="1970-01-01", errors="coerce",
            )
            triggered = has_rx & has_rx.index.isin(pseudo_dates.dropna().index)
            new_dates = pseudo_dates[triggered]
            rx_date = rx_date.combine(
                new_dates, lambda a, b: min(a, b) if pd.notna(b) else a
            )
    except Exception as e:
        print(f"  WARNING: could not load medication field "
              f"{HTN_SELF_REPORT_FIELD} ({e}); skipping")

    # --- Source 3: Elevated SBP at assessment --------------------------------
    sbp_date: pd.Series = pd.Series(
        pd.NaT, index=icd_dates.index, dtype="datetime64[ns]"
    )
    try:
        sbp_df = load_fid(HTN_SBP_FIELD, preload=preload)
        for instance in [0, 1]:
            instance_cols = [
                c for c in sbp_df.columns
                if c.startswith(f"f.{HTN_SBP_FIELD}.{instance}.")
            ]
            if not instance_cols:
                continue
            sbp_vals = sbp_df[instance_cols].mean(axis=1)
            elevated = sbp_vals > HTN_SBP_THRESHOLD
            visit_label = "init_assess" if instance == 0 else "1st_repeat_assess"
            visit_age = (
                assessment_age.xs(visit_label, level="visit", drop_level=True)
                if visit_label in assessment_age.index.get_level_values("visit")
                else pd.Series(dtype=float)
            )
            pseudo_dates = pd.to_datetime(
                (visit_age * DAYS_PER_YEAR).reindex(elevated.index),
                unit="D", origin="1970-01-01", errors="coerce",
            )
            triggered = elevated & elevated.index.isin(pseudo_dates.dropna().index)
            new_dates = pseudo_dates[triggered]
            sbp_date = sbp_date.combine(
                new_dates, lambda a, b: min(a, b) if pd.notna(b) else a
            )
    except Exception as e:
        print(f"  WARNING: could not load SBP field "
              f"{HTN_SBP_FIELD} ({e}); skipping")

    # --- Merge: earliest date across all three sources ----------------------
    result = pd.Series(pd.NaT, index=icd_dates.index, dtype="datetime64[ns]")
    for src_series in [icd_htn, rx_date, sbp_date]:
        valid = src_series.dropna()
        result = result.combine(
            valid, lambda a, b: min(a, b) if pd.notna(b) else a
        )

    n_icd = icd_htn.notna().sum()
    n_rx = rx_date.notna().sum()
    n_sbp = sbp_date.notna().sum()
    n_total = result.notna().sum()
    print(f"  Hypertension evidence: ICD={n_icd}, medication={n_rx}, "
          f"SBP>{HTN_SBP_THRESHOLD:.0f}={n_sbp}, "
          f"total unique={n_total} (+{n_total - n_icd} vs ICD alone)")
    return result


def _load_chadsvasc_data(preload: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Custom loader for CHA2DS2-VASc.

    Builds a long DataFrame with one row per (participant, flag-event),
    indexed by (pid, event_label). Each row carries:
      - _chadsvasc_age_years : age in years at which this flag was set
      - sex_covariate        : 0=female, 1=male (constant per participant)
      - has_chf, has_hypertension, has_diabetes, has_stroke, has_vascular :
            1 if that condition has been recorded by this event's date,
            else 0 — cumulative state, not point-in-time.

    Hypertension date comes from _resolve_hypertension_date (three sources).
    All other flags use the ICD first-occurrence date directly.

    Participants with no flag events at all are excluded.
    """
    icd_dates = _load_icd_dates(preload=preload)
    sex = _load_sex(preload=preload)
    assess_age = _long_assessment_age()  # (pid, visit) -> age in years

    # DOB needed to convert real ICD calendar dates to age_years.
    # Not needed for hypertension, which returns pseudo-dates already in
    # age space (1970-01-01 + age_days).
    yob_df = load_fid("34", preload=preload)
    yob = yob_df.iloc[:, 0].rename("year_of_birth")
    mob = month_of_birth()
    if isinstance(mob, pd.DataFrame):
        mob = mob.iloc[:, 0]
    mob = mob.rename("month_of_birth")
    dob_df = pd.concat([yob, mob], axis=1, join="inner")
    dob_df["dob"] = pd.to_datetime(
        dob_df["year_of_birth"].astype(int).astype(str)
        + "-"
        + dob_df["month_of_birth"].astype(int).astype(str).str.zfill(2)
        + "-01"
    )
    dob = dob_df["dob"]

    # Resolve hypertension date across three evidence sources.
    htn_dates = _resolve_hypertension_date(icd_dates, assess_age, preload=preload)

    ukb_pids = set(all_ukb_participants().tolist())
    icd_dates = icd_dates.loc[icd_dates.index.isin(ukb_pids)]

    flag_cols = list(ICD_FLAG_WEIGHTS.keys())
    _PSEUDO_EPOCH = pd.Timestamp("1970-01-01")
    rows = []

    for pid, flag_row in icd_dates.iterrows():
        pid_sex = sex.get(pid, np.nan)
        if pd.isna(pid_sex):
            continue

        # Build (flag_name, event_date) list.
        # has_hypertension: use the resolved multi-source pseudo-date.
        # All other flags: use the raw ICD first-occurrence calendar date.
        events: list[tuple[str, pd.Timestamp]] = []
        for flag in flag_cols:
            if flag == "has_hypertension":
                htn_date = htn_dates.get(pid, pd.NaT)
                if pd.notna(htn_date):
                    events.append((flag, htn_date))
            else:
                raw_date = flag_row[flag]
                if pd.notna(raw_date):
                    events.append((flag, pd.Timestamp(raw_date)))

        if len(events) == 0:
            continue

        # Sort chronologically so cumulative flag state is built correctly
        events.sort(key=lambda x: x[1])

        flags_set: dict[str, int] = {f: 0 for f in flag_cols}

        for flag_name, event_date in events:
            flags_set[flag_name] = 1

            # Age recovery differs by date type:
            #   hypertension pseudo-date: (date - epoch).days / 365.25
            #   ICD calendar date:        (date - DOB).days  / 365.25
            if flag_name == "has_hypertension":
                age_years = (event_date - _PSEUDO_EPOCH).days / DAYS_PER_YEAR
            else:
                pid_dob = dob.get(pid, pd.NaT)
                if pd.isnull(pid_dob):
                    continue
                age_years = (event_date - pid_dob).days / DAYS_PER_YEAR

            if age_years < 0:
                continue

            rows.append({
                "pid": pid,
                "event": f"{flag_name}@age{age_years:.2f}",
                "_chadsvasc_age_years": age_years,
                "sex_covariate": float(pid_sex),
                **{f: float(v) for f, v in flags_set.items()},
            })

    if len(rows) == 0:
        print("  WARNING: _load_chadsvasc_data produced no rows")
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result = result.set_index(["pid", "event"])
    print(f"  CHA2DS2-VASc loader: {len(result)} flag events across "
          f"{result.index.get_level_values('pid').nunique()} participants")
    return result


def _compute_chadsvasc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute CHA2DS2-VASc score for each event row.

    Each row already carries cumulative binary flags and the age at the
    triggering event (_chadsvasc_age_years). The age bracket contribution
    is computed from that column.
    """
    df = df.copy()
    age_years = df["_chadsvasc_age_years"]

    score = pd.Series(0.0, index=df.index)
    score += df["has_chf"]
    score += df["has_hypertension"]
    score += np.where(age_years >= 75, 2.0, np.where(age_years >= 65, 1.0, 0.0))
    score += df["has_diabetes"]
    score += df["has_stroke"] * 2.0
    score += df["has_vascular"]
    score += (df["sex_covariate"] == 0).astype(float)  # female = 0 in UKB

    df["chadsvasc"] = score

    df["bin"] = pd.cut(
        score,
        bins=[-np.inf, 1, 2, np.inf],
        labels=["chadsvasc_low", "chadsvasc_moderate", "chadsvasc_high"],
        right=False,
    ).astype(str)
    return df


# ===========================================================================
# Score registry
# ===========================================================================

SCORES: list[ScoreDefinition] = [
    ScoreDefinition(
        name="hba1c_score",
        required_fids={"30750": "hba1c"},
        formula_fn=_compute_hba1c_bins,
        output_type="both",
        bin_labels=["hba1c_normal", "hba1c_prediabetic", "hba1c_diabetic"],
        visits=BLOOD_VISITS,
        features=["hba1c_score"],
    ),
    ScoreDefinition(
        name="meld",
        required_fids={
            "30840": "total_bilirubin",
            "30700": "creatinine",
            "30530": "sodium",
        },
        formula_fn=_compute_meld,
        output_type="both",
        bin_labels=["meld_mild", "meld_moderate", "meld_severe"],
        visits=BLOOD_VISITS,
        features=["meld"],
    ),
    ScoreDefinition(
        name="fib4",
        required_fids={
            "30650": "ast",
            "30620": "alt",
            "30080": "platelet_count",
        },
        required_covariates=["age"],
        formula_fn=_compute_fib4,
        output_type="both",
        bin_labels=["fib4_low", "fib4_indeterminate", "fib4_high"],
        visits=BLOOD_VISITS,
        features=["fib4"],
    ),
    ScoreDefinition(
        name="phq9",
        required_fids={
            fid: f"phq9_item_{i+1}"
            for i, fid in enumerate(PHQ9_ITEM_FIDS)
        },
        formula_fn=_compute_phq9,
        output_type="both",
        bin_labels=[
            "phq9_minimal", "phq9_mild", "phq9_moderate",
            "phq9_moderately_severe", "phq9_severe",
        ],
        visits=["mental_health"],
        features=["phq9"],
        custom_loader=_load_phq9_data,
    ),
    ScoreDefinition(
        name="townsend",
        required_fids={"189": "townsend_deprivation_index"},
        formula_fn=_compute_townsend,
        output_type="continuous",
        bin_labels=[],
        visits=["init_assess"],
        features=["townsend"],
    ),
    ScoreDefinition(
        name="egfr",
        required_fids={"30700": "creatinine"},
        required_covariates=["age", "sex"],
        formula_fn=_compute_egfr,
        output_type="both",
        bin_labels=["ckd_severe", "ckd_moderate", "ckd_mild", "ckd_normal"],
        visits=BLOOD_VISITS,
        features=["egfr"],
    ),
    ScoreDefinition(
        name="ast_alt_ratio",
        required_fids={"30650": "ast", "30620": "alt"},
        formula_fn=_compute_ast_alt_ratio,
        output_type="both",
        bin_labels=["deritis_normal", "deritis_elevated", "deritis_high"],
        visits=BLOOD_VISITS,
        features=["ast_alt_ratio"],
    ),
    ScoreDefinition(
        name="non_hdl",
        required_fids={"30690": "cholesterol", "30760": "hdl_cholesterol"},
        formula_fn=_compute_non_hdl,
        output_type="both",
        bin_labels=["nonhdl_optimal", "nonhdl_borderline", "nonhdl_elevated"],
        visits=BLOOD_VISITS,
        features=["non_hdl"],
    ),
    ScoreDefinition(
        name="tyg",
        required_fids={"30870": "triglycerides", "30740": "glucose"},
        formula_fn=_compute_tyg,
        output_type="both",
        bin_labels=["tyg_low", "tyg_moderate", "tyg_high"],
        visits=BLOOD_VISITS,
        features=["tyg"],
    ),
    ScoreDefinition(
        name="chadsvasc",
        required_fids={},
        # All loading handled by custom_loader — age, sex, and ICD/HTN dates
        # are fetched inside _load_chadsvasc_data. No covariate attachment
        # or stub-DataFrame path is used.
        required_covariates=[],
        formula_fn=_compute_chadsvasc,
        output_type="categorical",
        bin_labels=["chadsvasc_low", "chadsvasc_moderate", "chadsvasc_high"],
        # visits ignored when custom_loader is set — loader constructs its
        # own (pid, event) index rather than (pid, visit).
        visits=[],
        features=["chadsvasc"],                   
        custom_loader=_load_chadsvasc_data,
    ),
]


# ===========================================================================
# Token ID offset computation
# ===========================================================================


def compute_token_offsets(
    scores: list[ScoreDefinition],
    base_id: int,
) -> dict[str, dict[str, int]]:
    """
    Compute per-score local tokenizers with globally unique IDs.

    Allocates contiguous ID blocks starting from base_id. Each score
    gets its own dict[bin_label -> token_id], built only for scores
    that have categorical output.

    Returns:
        dict mapping score.name -> {bin_label: token_id, ...}
    """
    tokenizers: dict[str, dict[str, int]] = {}
    offset = base_id
    for score in scores:
        if score.output_type in ("categorical", "both"):
            local_tok = build_score_tokenizer(score.bin_labels, offset)
            tokenizers[score.name] = local_tok
            offset += len(score.bin_labels)
    return tokenizers


# ===========================================================================
# Covariate loaders
# ===========================================================================

_sex_cache: pd.Series | None = None
_icd_flags_cache: pd.DataFrame | None = None


def _load_sex(preload: pd.DataFrame | None = None) -> pd.Series:
    global _sex_cache
    if _sex_cache is None:
        sex_df = load_fid("31", preload=preload)
        _sex_cache = sex_df.iloc[:, 0]
        _sex_cache.index.name = "pid"
    return _sex_cache


def _load_icd_dates(preload: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Return a DataFrame indexed by pid with one date column per ICD flag.
    Each column contains the first-occurrence date as a datetime, or NaT.

    Preserves raw dates so _load_chadsvasc_data can place tokens at the
    correct event time. _attach_covariates collapses these to binary 0/1
    for scores that still use the single-snapshot covariate approach.
    """
    global _icd_flags_cache
    if _icd_flags_cache is None:
        frames = {}
        for flag_name, field_name in ICD_FLAG_FIELDS.items():
            try:
                fdf = load_fid(field_name, preload=preload)
                dates = pd.to_datetime(fdf.iloc[:, 0], errors="coerce")
                dates.name = flag_name
                frames[flag_name] = dates
            except Exception as e:
                print(f"  WARNING: could not load ICD field {field_name} "
                      f"for {flag_name} ({e}); column will be NaT")
                frames[flag_name] = pd.Series(
                    dtype="datetime64[ns]", name=flag_name
                )
        _icd_flags_cache = pd.DataFrame(frames)
        _icd_flags_cache.index.name = "pid"
    return _icd_flags_cache


def _attach_covariates(
    df: pd.DataFrame,
    covariates: list[str],
    preload: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if "age" in covariates:
        assess_age = _long_assessment_age()
        df["age_covariate"] = assess_age.reindex(df.index)

    if "sex" in covariates:
        sex = _load_sex(preload=preload)
        pids = df.index.get_level_values("pid")
        df["sex_covariate"] = sex.reindex(pids).values

    if "icd_flags" in covariates:
        # _load_icd_dates returns raw date columns; collapse to binary here
        # for scores that use the single-snapshot covariate approach.
        icd_dates = _load_icd_dates(preload=preload)
        pids = df.index.get_level_values("pid")
        for col in icd_dates.columns:
            df[col] = icd_dates[col].reindex(pids).notna().astype(float).values

    return df


# ===========================================================================
# Age retrieval helper
# ===========================================================================


def _get_age_years(result_df: pd.DataFrame) -> pd.Series:
    """
    Return age in years for every row in result_df.

    Priority:
      1. _phq9_age_years       — PHQ-9 questionnaire completion age
      2. _chadsvasc_age_years  — CHA2DS2-VASc flag event age
      3. age_covariate         — standard assessment-centre age
      4. _long_assessment_age() fallback
    """
    if "_phq9_age_years" in result_df.columns:
        return result_df["_phq9_age_years"]
    if "_chadsvasc_age_years" in result_df.columns:
        return result_df["_chadsvasc_age_years"]
    if "age_covariate" in result_df.columns:
        return result_df["age_covariate"]
    return _long_assessment_age().reindex(result_df.index)


# ===========================================================================
# Builder: continuous
# ===========================================================================


def _build_continuous(
    score: ScoreDefinition,
    result_df: pd.DataFrame,
) -> int:
    """
    Write continuous biomarker via build_biomarker() or the custom-time
    variant for scores whose visits are not in _long_assessment_age().
    """
    feature_cols = score.features
    assert feature_cols is not None

    missing = [c for c in feature_cols if c not in result_df.columns]
    if missing:
        raise ValueError(
            f"Score '{score.name}': formula_fn did not produce columns "
            f"{missing}. Available: {list(result_df.columns)}"
        )

    bio_df = result_df[feature_cols].copy()
    odir = BIOMARKER_DIR / score.name

    # Use custom-time writer for any score carrying its own age column
    # (currently PHQ-9). Standard scores use the assessment-age cache.
    
    if "_phq9_age_years" in result_df.columns:
        _build_biomarker_custom_time(
            bio_df=bio_df,
            age_years=result_df["_phq9_age_years"],
            features=feature_cols,
            odir=odir,
        )
    elif "_chadsvasc_age_years" in result_df.columns:
        _build_biomarker_custom_time(
            bio_df=bio_df,
            age_years=result_df["_chadsvasc_age_years"],
            features=feature_cols,
            odir=odir,
        )
    else:
        build_biomarker(biomarker_df=bio_df, features=feature_cols, odir=odir)
    
    return len(bio_df)

def _build_biomarker_custom_time(
    bio_df: pd.DataFrame,
    age_years: pd.Series,
    features: list[str],
    odir: Path,
):
    """
    Write biomarker files for scores where _long_assessment_age()
    does not cover the visit. Mirrors build_biomarker() from utils.py.
    """
    odir = Path(odir)
    os.makedirs(odir, exist_ok=True)
    print(f"{odir}")
    print(f"\t - features: {features}")

    with open(odir / "features.yaml", "w") as f:
        yaml.dump(features, f, default_flow_style=False, sort_keys=False)

    subjects = bio_df.reset_index()["pid"].to_numpy().astype(np.int32)
    visits = bio_df.reset_index()["visit"].to_numpy().astype(str)

    ukb_subjects = all_ukb_participants()
    not_in_ukb = ~np.isin(subjects, ukb_subjects)
    print(f"\t - not found in Delphi cohort: {not_in_ukb.sum()}")
    is_valid = ~not_in_ukb

    time_np = age_years.to_numpy().astype(np.float32)
    has_nan_time = np.isnan(time_np)
    print(f"\t - has NaN in time: {has_nan_time.sum()}")
    is_valid &= ~has_nan_time

    data_np = bio_df.to_numpy().astype(np.float32)
    has_nan_data = np.isnan(data_np).any(axis=1)
    print(f"\t - has NaN in data: {has_nan_data.sum()}")
    is_valid &= ~has_nan_data

    print(f"\t - total remaining: {is_valid.sum()}")

    data_np = data_np[is_valid]
    time_np = time_np[is_valid]
    subjects_v = subjects[is_valid]
    visits_v = visits[is_valid]

    seq_len = data_np.shape[1]
    n_valid = int(is_valid.sum())
    p2i = pd.DataFrame.from_dict(
        data={
            "pid": subjects_v,
            "visit": visits_v,
            "start_pos": (
                np.cumsum(np.full(n_valid, seq_len)) - seq_len
            ).astype(np.int32),
            "seq_len": seq_len,
            "time": time_np,
        }
    )
    data_np.ravel().astype(np.float32).tofile(odir / "data.bin")
    p2i.to_csv(odir / "p2i.csv", index=False)


# ===========================================================================
# Builder: categorical
# ===========================================================================


def _build_categorical(
    score: ScoreDefinition,
    result_df: pd.DataFrame,
    local_tokenizer: dict[str, int],
) -> dict[str, int]:
    """
    Write categorical expansion pack via build_expansion_pack().
    Uses the locally-constructed tokenizer passed in.
    """
    cat_df = result_df[["bin"]].copy()

    age_years = _get_age_years(result_df)
    cat_df["age_days"] = age_years * DAYS_PER_YEAR
    cat_df = cat_df.dropna(subset=["age_days", "bin"])
    cat_df = cat_df[cat_df["bin"].isin(local_tokenizer)]

    if len(cat_df) == 0:
        print(f"  WARNING: no valid categorical observations for {score.name}")
        return {}

    pids = cat_df.index.get_level_values("pid").to_numpy().astype(np.int32)
    token_np = cat_df["bin"].map(local_tokenizer).to_numpy().astype(np.uint32)
    time_np = cat_df["age_days"].to_numpy()

    ukb_participants = all_ukb_participants()
    is_valid = np.isin(pids, ukb_participants)
    n_excluded = (~is_valid).sum()
    if n_excluded > 0:
        print(f"  Categorical: {n_excluded} rows excluded (not in UKB cohort)")
    pids = pids[is_valid]
    token_np = token_np[is_valid]
    time_np = time_np[is_valid]

    sort_idx = np.lexsort((time_np, pids))
    pids = pids[sort_idx]
    token_np = token_np[sort_idx]
    time_np = time_np[sort_idx]

    unique_pids, idx, counts = np.unique(pids, return_index=True, return_counts=True)
    s = np.argsort(idx)
    unique_pids = unique_pids[s]
    counts = counts[s]

    build_expansion_pack(
        token_np=token_np.astype(np.uint32),
        time_np=time_np.astype(np.uint32),
        count_np=counts.astype(np.int32),
        subjects=unique_pids.astype(np.uint32),
        tokenizer=local_tokenizer,
        odir=str(EXPANSION_BASE_DIR),
        expansion_pack=score.name,
    )

    return cat_df["bin"].value_counts().to_dict()


# ===========================================================================
# Core processing loop
# ===========================================================================


def process_score(
    score: ScoreDefinition,
    local_tokenizer: dict[str, int] | None,
    preload: pd.DataFrame | None = None,
) -> dict:
    """Load data, compute score, write outputs. Return summary dict."""
    print(f"\n{'=' * 60}")
    print(f"Processing: {score.name}  (type={score.output_type})")
    print(f"{'=' * 60}")
    t0 = time.time()

    summary: dict = {
        "name": score.name,
        "type": score.output_type,
        "n_subjects": 0,
        "n_obs": 0,
        "value_range": None,
        "token_distribution": None,
    }

    # 1. Load raw fields ---------------------------------------------------
    fid_list = list(score.required_fids.keys())

    if score.custom_loader is not None:
        long_df = score.custom_loader(preload=preload)
        print(f"  Custom-loaded rows: {len(long_df)}")
    elif len(fid_list) > 0:
        long_df = load_biomarker_df(
            fids=fid_list, visits=score.visits, preload=preload,
        )
        print(f"  Raw rows loaded: {len(long_df)}")
        n_before = len(long_df)
        for fid in fid_list:
            nan_count = long_df[fid].isna().sum()
            if nan_count > 0:
                print(f"  NaN in field {fid} ({score.required_fids[fid]}): {nan_count}")
        long_df = long_df.dropna(subset=fid_list)
        print(f"  After NaN removal: {len(long_df)}  (dropped {n_before - len(long_df)})")
    else:
        ukb_pids = all_ukb_participants()
        visit_subset = [v for v in score.visits if v in VISITS]
        idx = pd.MultiIndex.from_product(
            [ukb_pids, visit_subset], names=["pid", "visit"]
        )
        long_df = pd.DataFrame(index=idx)
        print(f"  Stub rows (participants x visits): {len(long_df)}")

    # 2. Attach covariates -------------------------------------------------
    if score.required_covariates:
        long_df = _attach_covariates(long_df, score.required_covariates, preload=preload)
        cov_cols = []
        if "age" in score.required_covariates:
            cov_cols.append("age_covariate")
        if "sex" in score.required_covariates:
            cov_cols.append("sex_covariate")
        if "icd_flags" in score.required_covariates:
            cov_cols.extend([c for c in long_df.columns if c.startswith("has_")])
        if cov_cols:
            n_before = len(long_df)
            long_df = long_df.dropna(subset=cov_cols)
            print(f"  After covariate NaN removal: {len(long_df)}  "
                  f"(dropped {n_before - len(long_df)})")

    # 3. Compute score -----------------------------------------------------
    result_df = score.formula_fn(long_df)

    if score.output_type in ("continuous", "both"):
        assert score.features is not None
        missing = [f for f in score.features if f not in result_df.columns]
        if missing:
            raise ValueError(
                f"formula_fn for '{score.name}' missing columns: {missing}"
            )
    if score.output_type in ("categorical", "both"):
        assert "bin" in result_df.columns, (
            f"formula_fn for '{score.name}' must produce 'bin' column"
        )

    check_cols = (
        list(score.features or [])
        if score.output_type in ("continuous", "both")
        else []
    )
    if score.output_type in ("categorical", "both"):
        check_cols.append("bin")
    n_before = len(result_df)
    result_df = result_df.dropna(subset=check_cols)
    if score.output_type in ("categorical", "both"):
        result_df = result_df[result_df["bin"] != "nan"]
    print(f"  After formula NaN removal: {len(result_df)}  "
          f"(dropped {n_before - len(result_df)})")

    if len(result_df) == 0:
        print(f"  WARNING: no valid observations for {score.name} — skipping")
        print(f"  Elapsed: {time.time() - t0:.1f}s")
        return summary

    summary["n_subjects"] = result_df.index.get_level_values("pid").nunique()
    summary["n_obs"] = len(result_df)

    # 4. Write outputs -----------------------------------------------------
    if score.output_type in ("continuous", "both"):
        _build_continuous(score, result_df)
        vcol = score.features[0]  # type: ignore
        vmin, vmax = result_df[vcol].min(), result_df[vcol].max()
        summary["value_range"] = (float(vmin), float(vmax))
        print(f"  Continuous: range [{vmin:.3f}, {vmax:.3f}]")

    if score.output_type in ("categorical", "both"):
        assert local_tokenizer is not None
        tok_dist = _build_categorical(score, result_df, local_tokenizer)
        summary["token_distribution"] = tok_dist
        print(f"  Categorical distribution: {tok_dist}")

    print(f"  Elapsed: {time.time() - t0:.1f}s")
    return summary


# ===========================================================================
# Persistence: tokenizer and panel YAML
# ===========================================================================


def _write_updated_tokenizer(
    all_score_tokenizers: dict[str, dict[str, int]],
):
    """
    Merge all per-score local tokenizers into tokenizer.yaml.
    Raises on collision with existing entries.
    """
    with open(TOKENIZER_PATH, "r") as f:
        tok = yaml.safe_load(f)

    all_new: dict[str, int] = {}
    for score_tok in all_score_tokenizers.values():
        all_new.update(score_tok)

    collisions = [
        f"  '{name}': existing={tok[name]}, new={tid}"
        for name, tid in all_new.items()
        if name in tok and tok[name] != tid
    ]
    if collisions:
        raise ValueError(
            "Token ID collisions in tokenizer.yaml:\n" + "\n".join(collisions)
        )

    tok.update(all_new)
    with open(TOKENIZER_PATH, "w") as f:
        yaml.dump(tok, f, default_flow_style=False, sort_keys=False)
    print(f"\nUpdated {TOKENIZER_PATH} — added {len(all_new)} new tokens")
    for name, tid in sorted(all_new.items(), key=lambda x: x[1]):
        print(f"  {tid}: {name}")


def _write_updated_panel(scores: list[ScoreDefinition]):
    """
    Append continuous score entries to panel.yaml using synthetic fid keys
    that match the stored feature columns, not the source UKB field IDs.
    """
    panel_path = Path("dictionary/panel.yaml")
    with open(panel_path, "r") as f:
        panel = yaml.safe_load(f)

    for score in scores:
        if score.output_type not in ("continuous", "both"):
            continue
        if score.name in panel:
            print(f"  panel.yaml: '{score.name}' already present — skipping")
            continue
        panel[score.name] = {
            "fids": {feat: feat for feat in score.features},  # type: ignore
            "visits": score.visits,
            "_derived": True,
            "_source_fids": (
                {int(k): v for k, v in score.required_fids.items()}
                if score.required_fids else {}
            ),
        }

    with open(panel_path, "w") as f:
        yaml.dump(panel, f, default_flow_style=False, sort_keys=False)
    print(f"\nUpdated {panel_path}")


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("Delphi — gather_scores.py")
    print(f"  IN_RAP      = {IN_RAP}")
    print(f"  DATA_DIR    = {DELPHI_DATA_DIR}")
    print(f"  BIOMARKER   = {BIOMARKER_DIR}")
    print(f"  EXPANSION   = {EXPANSION_BASE_DIR}")
    print("=" * 70)

    os.makedirs(BIOMARKER_DIR, exist_ok=True)
    os.makedirs(EXPANSION_BASE_DIR, exist_ok=True)

    # Pre-load all required fields in one pass
    all_fids: list[str] = []
    for s in SCORES:
        all_fids.extend(list(s.required_fids.keys()))
    # Standard covariate fields
    all_fids.extend(["31", "34", PHQ9_DATE_FID])
    # ICD first-occurrence date fields for CHA2DS2-VASc
    all_fids.extend(list(ICD_FLAG_FIELDS.values()))
    # Hypertension supplementary evidence: SBP and self-reported medication
    all_fids.extend([HTN_SBP_FIELD, HTN_SELF_REPORT_FIELD])
    all_fids = list(set(all_fids))

    print(f"\nPreloading {len(all_fids)} fields...")
    t_pre = time.time()
    preload_df = load_fids(all_fids)
    print(f"  Preload: {(time.time() - t_pre) / 60.0:.1f} min")

    # Compute per-score local tokenizers (no global mutable state)
    score_tokenizers = compute_token_offsets(SCORES, _BASE_NEXT_TOKEN_ID)
    print(f"\nToken ID allocation ({_BASE_NEXT_TOKEN_ID}+):")
    for sname, stok in score_tokenizers.items():
        print(f"  {sname}: {stok}")

    # Process each score
    summaries = []
    t_total = time.time()
    for score_def in SCORES:
        local_tok = score_tokenizers.get(score_def.name)
        s = process_score(score_def, local_tok, preload=preload_df)
        summaries.append(s)

    # Write updated YAML files
    _write_updated_tokenizer(score_tokenizers)
    _write_updated_panel(SCORES)

    # Summary table
    print("\n" + "=" * 90)
    print(
        f"{'Score':<20} {'Type':<14} {'Subjects':>10} {'Obs':>10} "
        f"{'Value Range':<24} {'Token Distribution'}"
    )
    print("-" * 90)
    for s in summaries:
        vr = (
            f"[{s['value_range'][0]:.2f}, {s['value_range'][1]:.2f}]"
            if s["value_range"] else "—"
        )
        td = str(s["token_distribution"]) if s["token_distribution"] else "—"
        print(
            f"{s['name']:<20} {s['type']:<14} {s['n_subjects']:>10} "
            f"{s['n_obs']:>10} {vr:<24} {td}"
        )
    print("=" * 90)
    print(f"Total elapsed: {(time.time() - t_total) / 60.0:.1f} min")

    # Print ignore_tokens update for DelphiM4Config
    all_new_ids = sorted(
        tid
        for stok in score_tokenizers.values()
        for tid in stok.values()
    )
    current_ignore = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    merged_ignore = sorted(set(current_ignore + all_new_ids))
    print(f"\n*** ignore_tokens update for DelphiM4Config ***")
    print(f"    ignore_tokens: list = field(")
    print(f"        default_factory=lambda: {merged_ignore}")
    print(f"    )")