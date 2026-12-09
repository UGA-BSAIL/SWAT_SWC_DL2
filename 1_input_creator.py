"""
/blue/..../Model50/1_input_creator.py

Step 1 of the SWAT-informed DL workflow.
  (a) Rain gauges: read the STEWARDS daily rain CSVs (rain1/2/3.csv), fill
      missing days by regression on the most correlated gauges, write
      Rainfall_All_bySite.xlsx (observed + filled) and a SWAT precipitation
      file (pcp1.pcp) starting in 1990.
  (b) For each monitoring site: daily sensor soil water + SWAT HRU outputs
      (output.hru) + the site's rain gauge ('Rain') -> one DL input table.
  (c) Soil-water outliers: mois_avg values outside a valid range are replaced
      by the mean of the closest valid days; every replacement is reported.
  (d) Combine all per-site tables into one workbook (one sheet per site).
  (e) Data check: QC report (summary statistics, flagged values with dates,
      gaps, replaced values, rain gauge vs SWAT check).
  (f) Optional: remove values you marked in the QC report -> cleaned workbook.

All paths are set in the USER SETTINGS block below. No config file is needed.
"""

import os
import sys
import numpy as np
import pandas as pd

# ============================================================
# USER SETTINGS  (edit these)
# ============================================================
BASE_DIR      = r"/blue/...../Model50"   # project folder
SCENARIO_NAME = "output"                                # SWAT output file stem (output.hru, output.swr)
MODEL_NAME    = "model22"                               # used in output file names

SENSOR_FILE = os.path.join(BASE_DIR, "GALR_soilmoisture2020_F.csv")
HRU_FILE    = os.path.join(BASE_DIR, "Model22", f"{SCENARIO_NAME}.hru")
SWR_FILE    = os.path.join(BASE_DIR, "Model22", f"{SCENARIO_NAME}.swr")

OUTPUT_DIR    = os.path.join(BASE_DIR, SCENARIO_NAME)   # all outputs go here
COMBINED_FILE = os.path.join(OUTPUT_DIR, f"1-Inputs_{MODEL_NAME}.xlsx")

# (site_label, sensor_id, target_hru)
SITES = [
    ("site22", "GALR0022", 494),
    ("site27", "GALR0027", 276),
    ("site30", "GALR0030", 107),
    ("site31", "GALR0031", 116),
    ("site32", "GALR0032", 158),
    ("site37", "GALR0037", 50),
    ("site40", "GALR0040", 180),
    ("site43", "GALR0043", 38),
    ("site62", "GALR0062", 338),
    ("site64", "GALR0064", 370),
]

# First day of the SWAT output (after warm-up). Series length comes from the HRU rows.
# The QC report checks this: gauge rain and SWAT precipitation should line up at lag 0.
DATE_START = "2000-01-01"
MERGE_HOW  = "left"   # keep full SWAT span; sensor is NaN where missing

# SWAT .swr layer thicknesses (mm) used to convert mm -> volumetric (mm/mm)
SWR_LAYER_DEPTH_MM = {"1": 10.0, "2": 240.0, "3": 130.0}
# output.swr is not needed: the SWAT soil-water benchmark (VSM2mm/mm) comes from output.hru.
USE_SWR     = False   # True = also read output.swr (copied into the per-site check workbook)
INCLUDE_SWR = False   # True = also add SWAT layer soil water (SW_10_v, SW_1_v, SW_2_v) to the DL table (needs USE_SWR)

# ------------------------------------------------------------
# RAIN GAUGES
# ------------------------------------------------------------
# STEWARDS daily rain exports (columns: Site Identifier, Date & Time, Rainfall ...)
RAIN_CSV_FILES = [
    os.path.join(BASE_DIR, "rain1.csv"),
    os.path.join(BASE_DIR, "rain2.csv"),
    os.path.join(BASE_DIR, "rain3.csv"),
]
RAIN_MISSING_FLAG = -6999                     # STEWARDS missing value
RAIN_ALL_FILE     = os.path.join(OUTPUT_DIR, "Rainfall_All_bySite.xlsx")

# Rain gauge used as 'Rain' for each soil-water site
RAIN_GAUGE = {
    "site22": "GALR0022",
    "site27": "GALR0027",
    "site30": "GALR0030",
    "site31": "GALR0031",
    "site32": "GALR0032",   # <- not in your list; assumed its own gauge. Please confirm.
    "site37": "GALR0037",
    "site40": "GALR0040",
    "site43": "GALR0043",
    "site62": "GALR0063",   # site 62 uses gauge 63
    "site64": "GALR0064",
}

# Missing gauge days are filled by regression on the most correlated gauges
# (same method as your missing_fill.py). The filled table is used for BOTH
# pcp1.pcp and the DL 'Rain' column.
RAIN_REG_FILL     = True
REG_N_PREDICTORS  = 3       # top correlated stations
REG_MIN_OVERLAP   = 100     # min overlapping days to compute a correlation
REG_MIN_TRAIN     = 120     # min rows to train the regression
REG_MIN_PRED_COLS = 2       # min predictors present to predict a missing day
REG_MAX_RAIN_MM   = None    # e.g. 300 to clip extreme predictions
REG_ROUND         = 4       # rounding of filled values (None = no rounding)

# Days still missing after the regression (DL 'Rain' column only):
#   "swat" -> use SWAT precipitation of that HRU (PRECIPmm); "none" -> leave blank
#   (blank days are skipped by the DL scripts).
# 'Rain_source' records gauge / regression / SWAT for every day.
RAIN_FILL = "swat"

# ------------------------------------------------------------
# SWAT PRECIPITATION FILE (pcp1.pcp)
# ------------------------------------------------------------
MAKE_PCP  = True
PCP_FILE  = os.path.join(OUTPUT_DIR, "pcp1.pcp")   # new file (does not overwrite the SWAT one)
PCP_START = "1990-01-01"
PCP_END   = None          # None = last date in the rain files
# (station, latitude, longitude, elevation m) -- same order/values as your current pcp1.pcp
PCP_STATIONS = [
    ("GALR0048", 31.8, -83.7, 131),
    ("GALR0043", 31.7, -83.7, 130),
    ("GALR0044", 31.7, -83.7, 130),
    ("GALR0030", 31.7, -83.7, 126),
    ("GALR0032", 31.7, -83.6, 126),
    ("GALR0016", 31.6, -83.6, 122),
    ("GALR0008", 31.5, -83.6, 120),
    ("GALR0022", 31.6, -83.7, 123),
]
# Days still missing after the regression fill are written as -99.0
# (SWAT's missing code; SWAT's weather generator then fills them).
# Existing pcp file used by your SWAT run, for comparison (None to skip)
EXISTING_PCP = os.path.join(BASE_DIR, "Model22", "pcp1.pcp")

# ------------------------------------------------------------
# SOIL-WATER OUTLIER REPLACEMENT (mois_avg)
# ------------------------------------------------------------
MOIS_REPLACE         = True
MOIS_VALID_RANGE     = (0.0, 1.0)   # values outside are outliers (tighten to e.g. (0.0, 0.6) if wanted)
MOIS_N_NEIGHBORS     = 5            # mean of the closest N valid days (3 or 5)
MOIS_MAX_DISTANCE_D  = 10           # only use neighbours within +/- this many days; else set blank

# ============================================================
# COLUMN DEFINITIONS
# ============================================================
SENSOR_RENAME = {
    # cleaned names
    "SiteIdentifier": "SiteIdentifier",
    "Date_Time": "Date_Time",
    "soil_mois_2in": "soil_mois_2in",
    "soil_mois_8in": "soil_mois_8in",
    "soil_mois_12in": "soil_mois_12in",
    "soil_tmp_2in": "soil_tmp_2in",
    "soil_tmp_8in": "soil_tmp_8in",
    "soil_tmp_12in": "soil_tmp_12in",
    "rainfall_daily": "rainfall_daily",
    # original long names
    "Site Identifier": "SiteIdentifier",
    "Date&Time": "Date_Time",
    'Soil moisture, soil, 2" depth, cubic centimeters per cubic centimeter': "soil_mois_2in",
    'Soil moisture, soil, 8" depth, cubic centimeters per cubic centimeter': "soil_mois_8in",
    'Soil moisture, soil, 12" depth, cubic centimeters per cubic centimeter': "soil_mois_12in",
    'Temperature, soil, 2" depth, degrees Celsius': "soil_tmp_2in",
    'Temperature, soil, 8" depth, degrees Celsius': "soil_tmp_8in",
    'Temperature, soil, 12" depth, degrees Celsius': "soil_tmp_12in",
    "Rainfall, no media, daily, millimeters per day": "rainfall_daily",
}
SENSOR_REQUIRED = ["SiteIdentifier", "Date_Time",
                   "soil_mois_2in", "soil_mois_8in", "soil_mois_12in",
                   "soil_tmp_2in", "soil_tmp_8in", "soil_tmp_12in",
                   "rainfall_daily"]
SENSOR_NUMERIC = SENSOR_REQUIRED[2:]

HRU_ALL_COLS = ['LULC', 'HRU', 'GIS', 'SUB', 'MON_MGT',
                'AREAkm2', 'PRECIPmm', 'PETmm', 'ETmm', 'PERCmm',
                'GW_RCHGmm', 'REVAPmm', 'SA_STmm', 'SURQ_GENmm',
                'LATQGENmm', 'WYLDmm', 'DAILYCN', 'TMP_AVdgC', 'TMP_MXdgC', 'TMP_MNdgCS',
                'SOL_TMPdgCS', 'SOLARMJ/m2', 'LAI', 'VSM1mm/mm', 'VSM2mm/mm', 'VSM3mm/mm']

# HRU columns kept in the DL input table
HRU_KEEP_COLS = ['LULC', 'HRU', 'GIS', 'SUB', 'PRECIPmm', 'PETmm', 'ETmm', 'PERCmm',
                 'GW_RCHGmm', 'REVAPmm', 'SA_STmm', 'SURQ_GENmm',
                 'LATQGENmm', 'WYLDmm', 'DAILYCN', 'TMP_AVdgC', 'TMP_MXdgC', 'TMP_MNdgCS',
                 'SOL_TMPdgCS', 'SOLARMJ/m2', 'LAI', 'VSM1mm/mm', 'VSM2mm/mm', 'VSM3mm/mm']

SENSOR_KEEP_COLS = ['mois_avg']   # DL target

# ============================================================
# DATA CHECK SETTINGS
# ============================================================
RUN_DATA_CHECK = True
QC_REPORT_FILE = os.path.join(OUTPUT_DIR, f"QC_report_{MODEL_NAME}.xlsx")

# Physically plausible bounds (min, max). Values outside are flagged "out_of_bounds".
PHYSICAL_BOUNDS = {
    "mois_avg":    (0.0, 0.60),   # volumetric soil water, m3/m3
    "Rain":        (0.0, 300.0),
    "PRECIPmm":    (0.0, 300.0),
    "PETmm":       (0.0, 15.0),
    "ETmm":        (0.0, 15.0),
    "PERCmm":      (0.0, 300.0),
    "GW_RCHGmm":   (0.0, 300.0),
    "REVAPmm":     (0.0, 15.0),
    "SURQ_GENmm":  (0.0, 300.0),
    "LATQGENmm":   (0.0, 300.0),
    "WYLDmm":      (0.0, 300.0),
    "DAILYCN":     (0.0, 100.0),
    "TMP_AVdgC":   (-20.0, 45.0),
    "TMP_MXdgC":   (-20.0, 50.0),
    "TMP_MNdgCS":  (-25.0, 40.0),
    "SOL_TMPdgCS": (-10.0, 45.0),
    "SOLARMJ/m2":  (0.0, 35.0),
    "LAI":         (0.0, 10.0),
    "VSM1mm/mm":   (0.0, 1.0),
    "VSM2mm/mm":   (0.0, 1.0),
    "VSM3mm/mm":   (0.0, 1.0),
}

# Statistical outliers (robust z-score, using median and MAD).
# Applied only to continuous variables; rainfall and runoff-type fluxes are
# zero-heavy and skewed, so a z-score would flag every storm.
ROBUST_Z_VARS   = ["mois_avg", "ETmm", "PETmm", "TMP_AVdgC", "TMP_MXdgC",
                   "TMP_MNdgCS", "SOL_TMPdgCS", "SOLARMJ/m2", "LAI", "DAILYCN"]
ROBUST_Z_THRESH = 4.0

# Sensor soil-water checks (target variable)
TARGET_COL        = "mois_avg"
RAIN_COL          = "Rain"     # site rain gauge
SPIKE_JUMP        = 0.05       # daily rise in m3/m3 ...
SPIKE_MAX_RAIN_MM = 1.0        # ... with less rain than this today and yesterday -> "spike_no_rain"
FLATLINE_DAYS     = 10         # identical value for >= this many days -> "flatline" (stuck sensor)

# Removing flagged values
# Workflow: run once with APPLY_REMOVALS = False -> open the QC report, put 1 in
# "remove (1 = yes)" for values to drop, SAVE THE EDITED REPORT UNDER EDITED_QC_FILE
# (so a re-run does not overwrite your marks) -> set APPLY_REMOVALS = True and re-run.
APPLY_REMOVALS = False
EDITED_QC_FILE = os.path.join(OUTPUT_DIR, f"QC_report_{MODEL_NAME}_EDITED.xlsx")
CLEAN_FILE     = os.path.join(OUTPUT_DIR, f"1-Inputs_{MODEL_NAME}_clean.xlsx")   # point DL scripts here


# ============================================================
# RAIN GAUGES: read, Rainfall_All_bySite.xlsx, pcp1.pcp
# ============================================================
def _parse_dates(s):
    d = pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    if d.isna().mean() > 0.5:                       # other export format
        d = pd.to_datetime(s, errors="coerce")
    return d.dt.normalize()


def build_rain_table(csv_files):
    """Read the STEWARDS rain CSVs -> wide table (index Date, one column per
    station, mm/day). The missing flag becomes NaN."""
    parts = []
    for f in csv_files:
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        site_col = next(c for c in df.columns if "Site Identifier" in c)
        dt_col   = next(c for c in df.columns if "Date" in c)
        rain_col = next(c for c in df.columns if "Rainfall" in c)
        d = pd.DataFrame({
            "station": df[site_col].astype(str).str.strip(),
            "Date": _parse_dates(df[dt_col]),
            "rain": pd.to_numeric(df[rain_col], errors="coerce"),
        }).dropna(subset=["Date"])
        d.loc[d["rain"] == RAIN_MISSING_FLAG, "rain"] = np.nan
        d.loc[d["rain"] < 0, "rain"] = np.nan
        print(f"  {os.path.basename(f)}: {d['station'].nunique()} stations, "
              f"{d['Date'].min().date()} to {d['Date'].max().date()}\n"
              f"      columns used: '{site_col}', '{dt_col}', '{rain_col}'\n"
              f"      stations: {', '.join(sorted(d['station'].unique()))}")
        parts.append(d)
    long = pd.concat(parts).drop_duplicates(["station", "Date"], keep="first")
    wide = long.pivot(index="Date", columns="station", values="rain").sort_index()
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    wide.index.name = "Date"
    return wide


def fill_rain_regression(wide):
    """Fill missing gauge days by linear regression on the REG_N_PREDICTORS most
    correlated gauges (logic of missing_fill.py). Returns the filled table, a
    per-day flag table, the regression equations and a log of filled values."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    df = wide.copy()
    filled = wide.copy()
    sites = list(df.columns)
    flags = pd.DataFrame("OBS", index=df.index, columns=sites)
    diagnostics, reg_rows, log = [], [], []

    for target in sites:
        corrs, overlaps = {}, {}
        for other in sites:
            if other == target:
                continue
            ov = df[[target, other]].dropna()
            if len(ov) >= REG_MIN_OVERLAP:
                r = ov[target].corr(ov[other])
                if pd.notna(r):
                    corrs[other], overlaps[other] = float(r), len(ov)
        flags.loc[df[target].isna(), target] = "STILL_MISS"
        if not df[target].isna().any():
            diagnostics.append({"Site": target, "status": "complete (nothing to fill)"})
            continue
        if len(corrs) < REG_N_PREDICTORS:
            diagnostics.append({"Site": target, "status": "not_enough_correlated_stations",
                                "n_correlated": len(corrs)})
            continue

        top = sorted(corrs, key=lambda k: abs(corrs[k]), reverse=True)[:REG_N_PREDICTORS]
        train = filled[[target] + top].dropna()
        if len(train) < REG_MIN_TRAIN:
            diagnostics.append({"Site": target, "status": "insufficient_training",
                                "train_days": len(train), "predictors": ", ".join(top)})
            continue

        model = LinearRegression().fit(train[top].values, train[target].values)
        r2 = float(r2_score(train[target].values, model.predict(train[top].values)))
        b0, betas = float(model.intercept_), [float(b) for b in model.coef_]
        eq = f"{target} = {b0:.6f}" + "".join(f" + ({b:.6f})*{s}" for b, s in zip(betas, top))
        row = {"Target": target, "Intercept_b0": b0, "Train_days": len(train),
               "Train_R2": r2, "Equation": eq}
        for k, s in enumerate(top, 1):
            row.update({f"Predictor_{k}": s, f"Beta_{k}": betas[k - 1],
                        f"Corr_{k}": corrs[s], f"OverlapDays_{k}": overlaps[s]})
        reg_rows.append(row)

        miss = df[target].isna()
        Xp = df.loc[miss, top]
        Xp = Xp[Xp.notna().sum(axis=1) >= REG_MIN_PRED_COLS]
        if Xp.empty:
            diagnostics.append({"Site": target, "status": "no_predictable_rows",
                                "predictors": ", ".join(top), "train_r2": r2})
            continue
        y = model.predict(Xp.fillna(train[top].mean()).values)
        y = np.maximum(y, 0.0)
        if REG_MAX_RAIN_MM is not None:
            y = np.clip(y, 0.0, float(REG_MAX_RAIN_MM))
        if REG_ROUND is not None:
            y = np.round(y.astype(float), int(REG_ROUND))
        filled.loc[Xp.index, target] = y
        flags.loc[Xp.index, target] = "FILLED_CORR_REG"
        for d, v in zip(Xp.index, y):
            log.append({"Date": d, "Target": target, "Filled_Value": float(v), "Equation": eq})
        diagnostics.append({"Site": target, "status": "filled", "predictors": ", ".join(top),
                            "train_days": len(train), "train_r2": r2, "filled_points": len(Xp),
                            "still_missing": int(filled[target].isna().sum())})

    print(f"  Regression fill: {len(log)} gauge-days filled; "
          f"{int(filled.isna().sum().sum())} still missing")
    return (filled, flags, pd.DataFrame(diagnostics), pd.DataFrame(reg_rows),
            pd.DataFrame(log, columns=["Date", "Target", "Filled_Value", "Equation"]))


def write_rain_all(wide, path, filled=None, fill_flags=None, diag=None, reg=None, log=None):
    summ = pd.DataFrame({
        "first_date": wide.apply(lambda s: s.first_valid_index()),
        "last_date":  wide.apply(lambda s: s.last_valid_index()),
        "n_days":     wide.notna().sum(),
        "n_missing":  wide.isna().sum(),
        "mean_annual_mm": (wide.sum() / (wide.notna().sum() / 365.25)).round(0),
    })
    summ.index.name = "station"
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        wide.reset_index().to_excel(w, sheet_name="Rainfall_All", index=False)      # observed only
        summ.reset_index().to_excel(w, sheet_name="Station_summary", index=False)
        if filled is not None:
            filled.reset_index().to_excel(w, sheet_name="Rain_Filled", index=False)
            fill_flags.reset_index().to_excel(w, sheet_name="Fill_Flags", index=False)
            diag.to_excel(w, sheet_name="Diagnostics", index=False)
            reg.to_excel(w, sheet_name="Regression_Equations", index=False)
            log.to_excel(w, sheet_name="Filled_Values_Log", index=False)
    print(f"✓ Rainfall table ({wide.shape[1]} stations) → {path}")


def read_pcp(path):
    """Read a SWAT pcp file -> DataFrame (index Date, one column per station)."""
    with open(path, "r") as f:
        lines = f.read().splitlines()
    ids = [s.strip() for s in lines[0][9:].split(",") if s.strip()]
    rows = []
    for line in lines[4:]:
        if len(line) < 7 + 5 * len(ids):
            continue
        rows.append([pd.to_datetime(line[:7], format="%Y%j")] +
                    [float(line[7 + 5 * i: 12 + 5 * i]) for i in range(len(ids))])
    return pd.DataFrame(rows, columns=["Date"] + ids).set_index("Date")


def write_pcp(wide, path):
    """Write a SWAT pcp file (fixed format: yyyyddd + f5.1 per station)."""
    ids = [s for s, *_ in PCP_STATIONS]
    missing_st = [s for s in ids if s not in wide.columns]
    if missing_st:
        raise ValueError(f"pcp stations not found in the rain files: {missing_st}\n"
                         f"Stations found in the rain files: {sorted(wide.columns)}\n"
                         f"Check that RAIN_CSV_FILES includes the files with these stations.")

    end = pd.Timestamp(PCP_END) if PCP_END else wide.index.max()
    dates = pd.date_range(PCP_START, end, freq="D")
    data = wide.reindex(dates)[ids].copy()

    # days still missing -> SWAT missing code
    fill_log = [{"station": s, "Date": d, "value": -99.0}
                for s in ids for d in data.index[data[s].isna()]]
    # round half up (0.25 -> 0.3), as in the original pcp file
    data = np.floor(data * 10 + 0.5 + 1e-9) / 10
    data = data.fillna(-99.0)
    if (data > 999.9).any().any():
        raise ValueError("Rain > 999.9 mm cannot be written in the 5-character pcp format.")

    header = [
        "Station  " + ",".join(ids) + ",",
        "Lati   " + "".join(f"{lat:5.1f}" for _, lat, _, _ in PCP_STATIONS),
        "Long   " + "".join(f"{lon:5.1f}" for _, _, lon, _ in PCP_STATIONS),
        "Elev   " + "".join(f"{el:5.0f}" for _, _, _, el in PCP_STATIONS),
    ]
    body = [d.strftime("%Y%j") + "".join(f"{v:5.1f}" for v in row)
            for d, row in zip(data.index, data.to_numpy())]
    with open(path, "w", newline="\r\n") as f:      # Windows line endings, as SWAT files usually have
        f.write("\n".join(header + body) + "\n")
    print(f"✓ pcp file: {len(ids)} stations, {dates[0].date()} to {dates[-1].date()}, "
          f"{len(fill_log)} days written as -99 → {path}")
    return pd.DataFrame(fill_log, columns=["station", "Date", "value"])


def compare_pcp(new_path, old_path):
    """Day-by-day comparison of the new pcp with the one used in the SWAT run."""
    new, old = read_pcp(new_path), read_pcp(old_path)
    rows = []
    for s in new.columns:
        if s not in old.columns:
            continue
        j = pd.concat([new[s], old[s]], axis=1, keys=["new", "old"]).dropna()
        diff = (j["new"] - j["old"]).abs()
        rows.append({"station": s, "days_compared": len(j),
                     "days_identical(<=0.05mm)": int((diff <= 0.051).sum()),
                     "days_different": int((diff > 0.051).sum()),
                     "max_abs_diff_mm": round(diff.max(), 1),
                     "annual_total_new_mm": round(j["new"].clip(lower=0).sum() / (len(j) / 365.25), 0),
                     "annual_total_old_mm": round(j["old"].clip(lower=0).sum() / (len(j) / 365.25), 0)})
    out = pd.DataFrame(rows)
    print("\nNew pcp vs existing pcp (should be (nearly) identical if the same rain files are used):")
    print(out.to_string(index=False))
    return out


# ============================================================
# SENSOR / SWAT READERS
# ============================================================
_CACHE = {}   # large files are read once and reused for every site


def load_and_daily_aggregate_sensor(sensor_csv, sensor_id):
    if sensor_csv not in _CACHE:
        print("  reading sensor file (once) ...", flush=True)
        _CACHE[sensor_csv] = pd.read_csv(sensor_csv, low_memory=False)
    df = _CACHE[sensor_csv].copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df.rename(columns={c: SENSOR_RENAME[c] for c in df.columns if c in SENSOR_RENAME})

    missing = [c for c in SENSOR_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required sensor columns: {missing}\n"
                         f"Available columns: {df.columns.tolist()}")

    df = df[df["SiteIdentifier"] == sensor_id].copy()
    df["Date_Time"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    df = df.dropna(subset=["Date_Time"]).sort_values("Date_Time")

    for col in SENSOR_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan

    # NOTE: unchanged from the original script -- fills ALL gaps (no length limit).
    # (Rain for the DL models comes from the rain-gauge files, not from this column.)
    df[SENSOR_NUMERIC] = df[SENSOR_NUMERIC].interpolate(method="nearest", limit_direction="both")

    df["Date"] = df["Date_Time"].dt.normalize()
    daily = df.groupby("Date", as_index=False).agg({
        "soil_mois_2in": "mean",
        "soil_mois_8in": "mean",
        "soil_mois_12in": "mean",
        "soil_tmp_2in": "mean",
        "soil_tmp_8in": "mean",
        "soil_tmp_12in": "mean",
        "rainfall_daily": "sum",
    })
    daily = daily.rename(columns={"rainfall_daily": "rainfall_mm"})
    daily["mois_avg"] = daily[["soil_mois_2in", "soil_mois_8in", "soil_mois_12in"]].mean(axis=1)
    daily["tmp_avg"] = daily[["soil_tmp_2in", "soil_tmp_8in", "soil_tmp_12in"]].mean(axis=1)

    return daily[["Date",
                  "soil_mois_2in", "soil_mois_8in", "soil_mois_12in",
                  "soil_tmp_2in", "soil_tmp_8in", "soil_tmp_12in",
                  "rainfall_mm", "tmp_avg", "mois_avg"]]


def _read_hru_all(hru_path):
    """Parse output.hru once, keeping only the HRUs listed in SITES."""
    wanted = {str(h) for _, _, h in SITES}
    rows = []
    with open(hru_path, "r") as f:
        for _ in range(9):          # skip SWAT header lines
            next(f)
        for line in f:
            parts = line.split()
            if len(parts) > 1 and parts[1] in wanted:
                rows.append(parts[:len(HRU_ALL_COLS)])
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No rows for HRUs {sorted(wanted)} found in {hru_path}")
    if df.shape[1] < len(HRU_ALL_COLS):
        raise ValueError(f"output.hru parsed columns ({df.shape[1]}) < expected ({len(HRU_ALL_COLS)}).")
    df.columns = HRU_ALL_COLS
    return df


def read_hru_for_target(hru_path, target_hru):
    key = ("hru", hru_path)
    if key not in _CACHE:
        print("  reading output.hru (once) ...", flush=True)
        _CACHE[key] = _read_hru_all(hru_path)
    df = _CACHE[key]
    df = df[df["HRU"] == str(target_hru)].copy()
    numeric_cols = HRU_ALL_COLS[5:]   # AREAkm2 onward
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return df.reset_index(drop=True)


def _read_swr_all(swr_path):
    """Parse output.swr once, keeping only the HRUs listed in SITES."""
    wanted = {str(h) for _, _, h in SITES}
    rows = []
    with open(swr_path, "r") as f:
        for _ in range(3):          # skip SWAT header lines
            next(f)
        for line in f:
            parts = line.split()
            if len(parts) > 1 and parts[1] in wanted:
                rows.append(parts[:8])
    return pd.DataFrame(rows)


def read_swr_for_target(swr_path, target_hru):
    key = ("swr", swr_path)
    if key not in _CACHE:
        print("  reading output.swr (once) ...", flush=True)
        _CACHE[key] = _read_swr_all(swr_path)
    df = _CACHE[key].copy()
    # output.swr has Day, HRU, GIS + one column per soil layer (number of layers varies)
    df = df.reindex(columns=range(8))          # pad missing layer columns with NaN
    df.columns = ["Day", "HRU", "GIS", "1", "2", "3", "4", "5"]
    numeric_cols = ["Day", "HRU", "1", "2", "3", "4", "5"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df[df["HRU"] == int(target_hru)].copy()

    df["SW_10_mm"] = df["1"]
    df["SW_1_mm"] = df["2"]
    df["SW_2_mm"] = df["3"]
    df["SW_10_v"] = df["1"] / SWR_LAYER_DEPTH_MM["1"]
    df["SW_1_v"] = df["2"] / SWR_LAYER_DEPTH_MM["2"]
    df["SW_2_v"] = df["3"] / SWR_LAYER_DEPTH_MM["3"]

    return df[["Day", "HRU", "SW_10_mm", "SW_1_mm", "SW_2_mm",
               "SW_10_v", "SW_1_v", "SW_2_v"]].reset_index(drop=True)


# ============================================================
# SOIL-WATER OUTLIER REPLACEMENT
# ============================================================
MOIS_REPLACED_LOG = []   # filled per site, written to the QC report


def replace_mois_outliers(df, site_label, col="mois_avg"):
    """Replace values outside MOIS_VALID_RANGE with the mean of the closest
    MOIS_N_NEIGHBORS valid days (within MOIS_MAX_DISTANCE_D days)."""
    lo, hi = MOIS_VALID_RANGE
    s = df[col]
    out_mask = s.notna() & ((s < lo) | (s > hi))
    if not out_mask.any():
        return df
    valid = s.notna() & ~out_mask
    vdates = df.loc[valid, "Date"].to_numpy()
    vvals = s[valid].to_numpy()

    for i in df.index[out_mask]:
        d0 = df.at[i, "Date"]
        dist = np.abs((vdates - np.datetime64(d0)) / np.timedelta64(1, "D"))
        near = np.argsort(dist, kind="stable")[:MOIS_N_NEIGHBORS]
        near = near[dist[near] <= MOIS_MAX_DISTANCE_D]
        original = s[i]
        if len(near):
            new = float(vvals[near].mean())
            nb_dates = ", ".join(pd.to_datetime(vdates[near]).sort_values().strftime("%Y-%m-%d"))
            action = f"replaced by mean of {len(near)} closest valid days"
        else:
            new, nb_dates = np.nan, ""
            action = f"set blank (no valid day within {MOIS_MAX_DISTANCE_D} d)"
        df.at[i, col] = new
        MOIS_REPLACED_LOG.append({"site": site_label, "Date": d0, "original": original,
                                  "new_value": new, "action": action,
                                  "neighbour_dates": nb_dates})
    print(f"  mois_avg: {int(out_mask.sum())} values outside {MOIS_VALID_RANGE} replaced")
    return df


# ============================================================
# PER-SITE PROCESSING
# ============================================================
def run_one_site(site_label, sensor_id, target_hru, rain_wide, rain_filled):
    output_excel = os.path.join(OUTPUT_DIR, f"SWAT_FINAL_{sensor_id}_{target_hru}_{SCENARIO_NAME}.xlsx")
    output_combined = os.path.join(OUTPUT_DIR, f"DL_In_{site_label}_Hru_{target_hru}_{SCENARIO_NAME}.xlsx")

    print(f"\n=== Processing {site_label} | sensor={sensor_id} | HRU={target_hru} ===")

    sensor_daily = load_and_daily_aggregate_sensor(SENSOR_FILE, sensor_id)
    hru_df = read_hru_for_target(HRU_FILE, target_hru)
    swr_df = read_swr_for_target(SWR_FILE, target_hru) if USE_SWR else None

    # Intermediate workbook: sensor, HRU and SWR slices for checking
    with pd.ExcelWriter(output_excel, engine="openpyxl") as w:
        sensor_daily.to_excel(w, sheet_name=f"Sensor_{site_label}", index=False)
        hru_df.to_excel(w, sheet_name=site_label, index=False)
        if swr_df is not None:
            swr_df.to_excel(w, sheet_name=f"SWR_{site_label}", index=False)

    # DL input table: SWAT HRU outputs (full SWAT span) + sensor target
    dates = pd.date_range(start=DATE_START, periods=len(hru_df), freq="D")
    combined_df = hru_df[HRU_KEEP_COLS].copy()
    combined_df.insert(0, "Date", dates)
    combined_df = pd.merge(combined_df, sensor_daily[["Date"] + SENSOR_KEEP_COLS],
                           on="Date", how=MERGE_HOW)

    # Site rain gauge -> 'Rain' (matched by date)
    gauge = RAIN_GAUGE.get(site_label)
    if gauge is None or gauge not in rain_wide.columns:
        raise ValueError(f"No rain gauge for {site_label} (RAIN_GAUGE = {gauge}) in the rain files.")
    observed = rain_wide[gauge].reindex(combined_df["Date"]).to_numpy()
    combined_df["Rain"] = rain_filled[gauge].reindex(combined_df["Date"]).to_numpy()
    combined_df["Rain_gauge"] = gauge
    combined_df["Rain_source"] = np.where(~np.isnan(observed), "gauge",
                                          np.where(combined_df["Rain"].notna(), "regression", "missing"))
    miss = combined_df["Rain"].isna()
    n_reg = int((combined_df["Rain_source"] == "regression").sum())
    if RAIN_FILL == "swat":
        combined_df.loc[miss, "Rain"] = combined_df.loc[miss, "PRECIPmm"]
        combined_df.loc[miss, "Rain_source"] = "SWAT"
    in_sensor = combined_df["mois_avg"].notna()
    print(f"  Rain: gauge {gauge}; {n_reg} days filled by regression; {int(miss.sum())} still missing "
          f"({int((miss & in_sensor).sum())} within the soil-water record) "
          f"-> {'filled from SWAT PRECIPmm' if RAIN_FILL == 'swat' else 'left blank'}")

    if MOIS_REPLACE:
        combined_df = replace_mois_outliers(combined_df, site_label)

    if INCLUDE_SWR and swr_df is not None:
        swr = swr_df[["SW_10_v", "SW_1_v", "SW_2_v"]].copy()
        swr.insert(0, "Date", dates[:len(swr)])   # assumes same daily ordering as HRU
        combined_df = pd.merge(combined_df, swr, on="Date", how=MERGE_HOW)

    combined_df.to_excel(output_combined, sheet_name=f"In_{site_label}_Hru_{target_hru}", index=False)
    print(f"✓ {site_label}: rows = {len(combined_df)} (merge='{MERGE_HOW}') → {output_combined}")
    return output_combined


def combine_site_files(site_files, output_file):
    """Write each per-site DL input table to one workbook (one sheet per site)."""
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        for file_path in site_files:
            df = pd.read_excel(file_path, sheet_name=0)
            sheet_name = os.path.splitext(os.path.basename(file_path))[0][:31]  # Excel limit
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"Added: {sheet_name}")
    print(f"\nCombined file saved as: {output_file}")


# ============================================================
# DATA CHECK
# ============================================================
def _runs(mask):
    """Return (start_idx, end_idx) of consecutive True runs in a boolean Series."""
    m = mask.to_numpy()
    runs, start = [], None
    for i, v in enumerate(m):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(m) - 1))
    return runs


def check_site(df, site_label):
    """Return (summary_rows, flag_rows, gap_rows) for one site's DL input table."""
    df = df.sort_values("Date").reset_index(drop=True)
    num_cols = [c for c in df.columns
                if c not in ("Date", "LULC", "HRU", "GIS", "SUB", "Rain_gauge", "Rain_source")
                and pd.api.types.is_numeric_dtype(df[c])]

    summary, flags, gaps = [], [], []

    def add_flag(idx, col, reason, detail=""):
        for i in idx:
            flags.append({"site": site_label, "Date": df.at[i, "Date"], "variable": col,
                          "value": df.at[i, col], "reason": reason, "detail": detail,
                          "remove (1 = yes)": ""})

    # Target: summarise only the sensor period (first to last observation)
    target_valid = df[TARGET_COL].notna() if TARGET_COL in df else pd.Series(False, index=df.index)
    sensor_period = pd.Series(False, index=df.index)
    if target_valid.any():
        sensor_period.loc[target_valid.idxmax():target_valid[::-1].idxmax()] = True

    for col in num_cols:
        s = df[col]
        n_flag_before = len(flags)

        # 1) physical bounds
        if col in PHYSICAL_BOUNDS:
            lo, hi = PHYSICAL_BOUNDS[col]
            bad = s[(s < lo) | (s > hi)].index
            add_flag(bad, col, "out_of_bounds", f"allowed [{lo}, {hi}]")

        # 2) robust z-score
        if col in ROBUST_Z_VARS and s.notna().sum() > 10:
            med = s.median()
            mad = (s - med).abs().median()
            if mad > 0:
                z = 0.6745 * (s - med) / mad
                bad = z[z.abs() > ROBUST_Z_THRESH].index
                for i in bad:
                    add_flag([i], col, "robust_z", f"z = {z[i]:.1f}")

        # 3) target-specific: spikes without rain, flatlines, gaps
        if col == TARGET_COL:
            if RAIN_COL in df:
                rise = s.diff()
                rain2 = df[RAIN_COL].fillna(0) + df[RAIN_COL].shift(1).fillna(0)
                bad = s[(rise > SPIKE_JUMP) & (rain2 < SPIKE_MAX_RAIN_MM)].index
                for i in bad:
                    add_flag([i], col, "spike_no_rain",
                             f"rise = {rise[i]:.3f}, rain (2 d) = {rain2[i]:.1f} mm")

            same = s.notna() & (s.diff() == 0)
            for a, b in _runs(same):
                start = a - 1 if a > 0 else a            # include the first day of the run
                if b - start + 1 >= FLATLINE_DAYS:
                    add_flag(range(start, b + 1), col, "flatline",
                             f"{b - start + 1} days at {s[b]:.4f}")

            # gaps inside the sensor record (not before first / after last observation)
            if target_valid.any():
                for a, b in _runs(s.isna() & sensor_period):
                    gaps.append({"site": site_label, "variable": col,
                                 "gap_start": df.at[a, "Date"], "gap_end": df.at[b, "Date"],
                                 "length_days": b - a + 1})

        s_sum = s[sensor_period] if col == TARGET_COL else s
        summary.append({
            "site": site_label, "variable": col,
            "first_date": df.loc[s.notna(), "Date"].min(),
            "last_date": df.loc[s.notna(), "Date"].max(),
            "n_valid": int(s_sum.notna().sum()),
            "n_missing": int(s_sum.isna().sum()),
            "pct_missing": round(100 * s_sum.isna().mean(), 2) if len(s_sum) else np.nan,
            "min": s.min(), "p01": s.quantile(0.01), "median": s.median(),
            "mean": s.mean(), "p99": s.quantile(0.99), "max": s.max(), "std": s.std(),
            "n_zero": int((s == 0).sum()),
            "n_flagged": len(flags) - n_flag_before,
        })

    return summary, flags, gaps


def rain_vs_swat(sheets):
    """Gauge rain vs SWAT precipitation per site: annual totals and the daily
    lag with the highest correlation (should be 0; otherwise DATE_START is off)."""
    annual, lags = [], []
    for sheet, df in sheets.items():
        if not {"Rain", "PRECIPmm"}.issubset(df.columns):
            continue
        d = df[df.get("Rain_source", "gauge") == "gauge"] if "Rain_source" in df else df
        yr = d.groupby(d["Date"].dt.year).agg(gauge_mm=("Rain", "sum"),
                                              swat_mm=("PRECIPmm", "sum"),
                                              gauge_days=("Rain", "size"))
        yr["gauge/swat"] = (yr["gauge_mm"] / yr["swat_mm"]).round(2)
        yr.insert(0, "site", sheet)
        annual.append(yr.reset_index(names="year"))

        g = df["Rain"].where(df.get("Rain_source", "gauge") == "gauge")
        r = {k: g.corr(df["PRECIPmm"].shift(k)) for k in range(-3, 4)}
        best = max(r, key=lambda k: -np.inf if pd.isna(r[k]) else r[k])
        lags.append({"site": sheet, **{f"r_lag{k:+d}": round(v, 3) for k, v in r.items()},
                     "best_lag_days": best,
                     "status": "OK" if best == 0 else "CHECK DATE_START / gauge"})
    return (pd.concat(annual) if annual else pd.DataFrame()), pd.DataFrame(lags)


def run_data_check(combined_file, report_file, extra_sheets=None):
    sheets = pd.read_excel(combined_file, sheet_name=None)
    all_sum, all_flags, all_gaps = [], [], []
    for sheet, df in sheets.items():
        df["Date"] = pd.to_datetime(df["Date"])
        s, f, g = check_site(df, sheet)
        all_sum += s; all_flags += f; all_gaps += g

    summary = pd.DataFrame(all_sum)
    flags = pd.DataFrame(all_flags, columns=["site", "Date", "variable", "value", "reason",
                                             "detail", "remove (1 = yes)"])
    counts = (flags.groupby(["site", "variable", "reason"]).size()
              .unstack("reason", fill_value=0).reset_index()) if len(flags) else pd.DataFrame()
    # one row per value, listing every reason it was flagged for
    if len(flags):
        flags = (flags.groupby(["site", "variable", "Date"], as_index=False)
                 .agg({"value": "first",
                       "reason": lambda x: "; ".join(dict.fromkeys(x)),
                       "detail": lambda x: "; ".join(v for v in dict.fromkeys(x) if v),
                       "remove (1 = yes)": "first"}))
    flags = flags.sort_values(["site", "variable", "Date"]).reset_index(drop=True)
    gaps = pd.DataFrame(all_gaps, columns=["site", "variable", "gap_start", "gap_end", "length_days"])
    replaced = pd.DataFrame(MOIS_REPLACED_LOG, columns=["site", "Date", "original", "new_value",
                                                        "action", "neighbour_dates"])
    rain_annual, rain_lag = rain_vs_swat(sheets)

    with pd.ExcelWriter(report_file, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="Summary", index=False)
        counts.to_excel(w, sheet_name="Flag_counts", index=False)
        flags.to_excel(w, sheet_name="Flags", index=False)
        gaps.to_excel(w, sheet_name="Target_gaps", index=False)
        replaced.to_excel(w, sheet_name="Mois_replaced", index=False)
        rain_lag.to_excel(w, sheet_name="Rain_lag_check", index=False)
        rain_annual.to_excel(w, sheet_name="Rain_gauge_vs_SWAT", index=False)
        for name, tbl in (extra_sheets or {}).items():
            if tbl is not None and len(tbl):
                tbl.to_excel(w, sheet_name=name[:31], index=False)
        for ws in w.sheets.values():                     # readable: freeze header, add filters
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

    print(f"\nData check → {report_file}")
    print(f"  mois_avg values replaced: {len(replaced)}")
    if len(rain_lag):
        print("  Gauge rain vs SWAT precipitation (best lag should be 0):")
        print(rain_lag[["site", "r_lag+0", "best_lag_days", "status"]].to_string(index=False))
    print(f"  {len(flags)} flagged values, {len(gaps)} gaps in the target")
    if len(counts):
        print(counts.to_string(index=False))


def apply_removals(combined_file, report_file, clean_file):
    """Set to NaN every value marked 1 in the 'remove (1 = yes)' column of the
    report's Flags sheet, and save a cleaned copy of the combined workbook."""
    flags = pd.read_excel(report_file, sheet_name="Flags")
    marked = flags[pd.to_numeric(flags["remove (1 = yes)"], errors="coerce") == 1].copy()
    marked["Date"] = pd.to_datetime(marked["Date"])
    sheets = pd.read_excel(combined_file, sheet_name=None)

    log = []
    for sheet, df in sheets.items():
        df["Date"] = pd.to_datetime(df["Date"])
        for _, r in marked[marked["site"] == sheet].iterrows():
            hit = df["Date"] == r["Date"]
            if r["variable"] in df.columns and hit.any():
                df.loc[hit, r["variable"]] = np.nan
                log.append({"site": sheet, "Date": r["Date"], "variable": r["variable"],
                            "removed_value": r["value"], "reason": r["reason"]})
        sheets[sheet] = df

    with pd.ExcelWriter(clean_file, engine="openpyxl") as w:
        for sheet, df in sheets.items():
            df.to_excel(w, sheet_name=sheet, index=False)
        pd.DataFrame(log).to_excel(w, sheet_name="Removed_log", index=False)
    print(f"\nRemoved {len(log)} values → {clean_file}")


# ============================================================
# PRE-FLIGHT CHECK (stops early with a clear message)
# ============================================================
def preflight():
    print("Python:", sys.version.split()[0], "|", sys.executable)
    problems = []
    files = [("BASE_DIR", BASE_DIR), ("SENSOR_FILE", SENSOR_FILE), ("HRU_FILE", HRU_FILE)]
    if USE_SWR:
        files.append(("SWR_FILE", SWR_FILE))
    files += [(f"RAIN_CSV_FILES[{i}]", f) for i, f in enumerate(RAIN_CSV_FILES)]
    for label, path in files:
        ok = os.path.exists(path)
        print(f"  {'OK     ' if ok else 'MISSING'} {label}: {path}")
        if not ok:
            problems.append(f"{label} not found: {path}")
    missing_map = [s for s, _, _ in SITES if s not in RAIN_GAUGE]
    if missing_map:
        problems.append(f"No RAIN_GAUGE entry for: {missing_map}")
    for pkg in ["openpyxl", "scipy", "sklearn"]:      # scipy is needed by interpolate(method="nearest")
        try:
            __import__(pkg)
        except ImportError:
            problems.append(f"Python package '{pkg}' is not installed (pip install {pkg})")
    if problems:
        raise SystemExit("\nSTOPPED:\n - " + "\n - ".join(problems))


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    preflight()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # (a) rain gauges
    print("\nReading rain gauge files ...")
    rain_wide = build_rain_table(RAIN_CSV_FILES)
    if RAIN_REG_FILL:
        rain_filled, fflags, fdiag, freg, flog = fill_rain_regression(rain_wide)
        write_rain_all(rain_wide, RAIN_ALL_FILE, rain_filled, fflags, fdiag, freg, flog)
    else:
        rain_filled = rain_wide
        write_rain_all(rain_wide, RAIN_ALL_FILE)
    pcp_filled, pcp_compare = None, None
    if MAKE_PCP:
        pcp_filled = write_pcp(rain_filled, PCP_FILE)
        if EXISTING_PCP and os.path.exists(EXISTING_PCP):
            pcp_compare = compare_pcp(PCP_FILE, EXISTING_PCP)
        elif EXISTING_PCP:
            print(f"  (existing pcp not found for comparison: {EXISTING_PCP})")

    # (b)-(c) per site
    site_files, failures = [], []
    for site_label, sensor_id, target_hru in SITES:
        try:
            site_files.append(run_one_site(site_label, sensor_id, target_hru, rain_wide, rain_filled))
        except Exception as e:
            failures.append((site_label, str(e)))
            print(f"✗ Failed: {site_label} → {e}")

    if failures:
        print("\nSites with errors:")
        for s, err in failures:
            print(f" - {s}: {err}")

    # (d) combine
    if site_files:
        combine_site_files(site_files, COMBINED_FILE)

    # (e) data check
    if RUN_DATA_CHECK and os.path.exists(COMBINED_FILE):
        run_data_check(COMBINED_FILE, QC_REPORT_FILE,
                       extra_sheets={"PCP_minus99_days": pcp_filled,
                                     "PCP_new_vs_existing": pcp_compare})

    # (f) optional removals
    if APPLY_REMOVALS:
        apply_removals(COMBINED_FILE, EDITED_QC_FILE, CLEAN_FILE)
