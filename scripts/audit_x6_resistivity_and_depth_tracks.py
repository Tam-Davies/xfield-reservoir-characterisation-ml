
from pathlib import Path
import warnings

import lasio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

if ROOT.name == "scripts":
    ROOT = ROOT.parent

RAW_DIR = ROOT / "data" / "raw" / "las" 
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs" / "notebook06_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WELLS = [f"X-{i}" for i in range(1, 7)]

# Notebook 06 exported interpreted data.
INTERPRETED_FILE = (
    OUTPUT_DIR.parent.parent
    / "xfield_notebook06_interpreted_logs.csv"
)

# Fallback: search common project locations.
if not INTERPRETED_FILE.exists():
    candidates = [
        PROCESSED_DIR / "xfield_notebook06_interpreted_logs.csv",
        ROOT / "xfield_notebook06_interpreted_logs.csv",
    ]
    INTERPRETED_FILE = next(
        (p for p in candidates if p.exists()), None
    )


# ============================================================
# HELPERS
# ============================================================

def curve_dictionary(las):
    return {
        str(c.mnemonic).strip().upper(): c
        for c in las.curves
    }


def read_curve(las, mnemonic):
    cmap = curve_dictionary(las)

    if mnemonic.upper() not in cmap:
        return None

    values = np.asarray(
        las[mnemonic.upper()], dtype=float
    ).copy()

    null_value = getattr(las.well.NULL, "value", None)

    if null_value is not None:
        values[values == float(null_value)] = np.nan

    values[~np.isfinite(values)] = np.nan

    return values


def curve_unit(las, mnemonic):
    cmap = curve_dictionary(las)

    if mnemonic.upper() not in cmap:
        return None

    return str(cmap[mnemonic.upper()].unit).strip()


def curve_description(las, mnemonic):
    cmap = curve_dictionary(las)

    if mnemonic.upper() not in cmap:
        return None

    return str(cmap[mnemonic.upper()].descr).strip()


def valid_resistivity(values):
    if values is None:
        return np.array([], dtype=float)

    return values[np.isfinite(values) & (values > 0)]


def safe_percent(numerator, denominator):
    return (
        100 * numerator / denominator
        if denominator else np.nan
    )


# ============================================================
# 1. TRACE RESISTIVITY MAPPING IN ALL SIX LAS FILES
# ============================================================

resistivity_audit = []
sample_audit = []
las_frames = {}

for well in WELLS:

    las_path = RAW_DIR / f"Well{well}.las"

    if not las_path.exists():
        raise FileNotFoundError(las_path)

    las = lasio.read(str(las_path), ignore_data=False)

    depth = read_curve(las, "DEPT")

    if depth is None:
        depth = read_curve(las, "DEPTH")

    if depth is None:
        raise ValueError(f"{well}: no depth curve found")

    # X-6 uses I6FR.
    if well == "X-6":
        primary_name = "I6FR"
        secondary_name = None
    else:
        primary_name = "RT"
        secondary_name = "LL9D"

    primary = read_curve(las, primary_name)

    secondary = (
        read_curve(las, secondary_name)
        if secondary_name else None
    )

    if primary is None:
        primary = np.full(len(depth), np.nan)

    if secondary is None:
        secondary = np.full(len(depth), np.nan)

    if len(primary) != len(depth):
        raise ValueError(
            f"{well}: {primary_name} length differs from depth"
        )

    if len(secondary) != len(depth):
        raise ValueError(
            f"{well}: {secondary_name} length differs from depth"
        ) if secondary_name else None

    primary_valid = valid_resistivity(primary)

    secondary_valid = valid_resistivity(secondary)

    # Primary curve has priority.
    combined = primary.copy()

    fallback = (
        ~np.isfinite(combined)
        & np.isfinite(secondary)
        & (secondary > 0)
    )

    combined[fallback] = secondary[fallback]

    source = np.full(len(depth), "MISSING", dtype=object)

    source[
        np.isfinite(primary) & (primary > 0)
    ] = primary_name

    if secondary_name:
        source[fallback] = secondary_name

    combined_valid = valid_resistivity(combined)

    # X-6-specific reporting.
    if well == "X-6":
        i6fr = primary
        fallback_count = 0
    else:
        i6fr = np.full(len(depth), np.nan)
        fallback_count = int(fallback.sum())

    las_frames[well] = pd.DataFrame({
        "DEPT": depth,
        "PRIMARY_RESISTIVITY": primary,
        "SECONDARY_RESISTIVITY": secondary,
        "COMBINED_RESISTIVITY": combined,
        "SOURCE": source,
    })

    resistivity_audit.append({
        "WELL": well,
        "PRIMARY_CURVE": primary_name,
        "PRIMARY_UNIT": curve_unit(las, primary_name),
        "PRIMARY_DESCRIPTION": curve_description(las, primary_name),
        "PRIMARY_VALID_N": len(primary_valid),
        "SECONDARY_CURVE": secondary_name,
        "SECONDARY_UNIT": (
            curve_unit(las, secondary_name)
            if secondary_name else None
        ),
        "SECONDARY_VALID_N": len(secondary_valid),
        "FALLBACK_SAMPLES": fallback_count,
        "COMBINED_VALID_N": len(combined_valid),
        "COMBINED_MISSING_N": int(
            np.sum(~np.isfinite(combined) | (combined <= 0))
        ),
        "COMBINED_MISSING_PCT": safe_percent(
            np.sum(~np.isfinite(combined) | (combined <= 0)),
            len(depth)
        ),
        "DEPTH_SAMPLES": len(depth),
    })

    sample_audit.append(pd.DataFrame({
        "WELL": well,
        "DEPT": depth,
        "PRIMARY": primary,
        "SECONDARY": secondary,
        "COMBINED": combined,
        "SOURCE": source,
    }))


resistivity_audit = pd.DataFrame(resistivity_audit)

resistivity_audit.to_csv(
    OUTPUT_DIR / "resistivity_curve_audit.csv",
    index=False
)

pd.concat(sample_audit, ignore_index=True).to_csv(
    OUTPUT_DIR / "resistivity_sample_source_audit.csv",
    index=False
)

print("\nRESISTIVITY AUDIT")
print(resistivity_audit.to_string(index=False))


# ============================================================
# 2. X-6 I6FR UNIT AND VALUE DIAGNOSTICS
# ============================================================

las = lasio.read(
    str(RAW_DIR / "WellX-6.las"),
    ignore_data=False
)

i6fr = read_curve(las, "I6FR")
depth = read_curve(las, "DEPT")

if depth is None:
    depth = read_curve(las, "DEPTH")

if i6fr is None:
    raise ValueError("X-6 I6FR is missing")

valid = np.isfinite(i6fr) & (i6fr > 0)

x6_report = {
    "curve": "I6FR",
    "unit": curve_unit(las, "I6FR"),
    "description": curve_description(las, "I6FR"),
    "samples": len(i6fr),
    "valid_positive": int(valid.sum()),
    "missing_or_nonpositive": int((~valid).sum()),
    "valid_percentage": safe_percent(valid.sum(), len(i6fr)),
    "minimum": np.nanmin(i6fr[valid]) if valid.any() else np.nan,
    "median": np.nanmedian(i6fr[valid]) if valid.any() else np.nan,
    "maximum": np.nanmax(i6fr[valid]) if valid.any() else np.nan,
}

print("\nX-6 I6FR DIAGNOSTICS")
for key, value in x6_report.items():
    print(f"{key}: {value}")

pd.DataFrame([x6_report]).to_csv(
    OUTPUT_DIR / "X6_I6FR_diagnostics.csv",
    index=False
)


# ============================================================
# 3. DEPTH ALIGNMENT AND LOG QUALITY CHECKS
# ============================================================

alignment_rows = []
anomaly_rows = []

for well in WELLS:

    las = lasio.read(
        str(RAW_DIR / f"Well{well}.las"),
        ignore_data=False
    )

    depth = read_curve(las, "DEPT")

    if depth is None:
        depth = read_curve(las, "DEPTH")

    depth_valid = depth[np.isfinite(depth)]
    depth_diff = np.diff(depth_valid)

    alignment_rows.append({
        "WELL": well,
        "SAMPLE_COUNT": len(depth),
        "DEPTH_MISSING": int(np.isnan(depth).sum()),
        "DEPTH_MIN": np.nanmin(depth),
        "DEPTH_MAX": np.nanmax(depth),
        "MEDIAN_DEPTH_STEP": (
            np.nanmedian(depth_diff)
            if len(depth_diff) else np.nan
        ),
        "NONPOSITIVE_DEPTH_STEPS": int(
            np.sum(depth_diff <= 0)
        ),
        "DEPTH_STEP_DEVIATIONS": int(
            np.sum(
                ~np.isclose(
                    depth_diff,
                    0.5,
                    atol=0.05
                )
            )
        ),
    })

    for curve in [
        "GR", "DENS", "CNL", "SONI",
        "RT", "LL9D", "I6FR"
    ]:

        values = read_curve(las, curve)

        if values is None:
            continue

        if len(values) != len(depth):
            raise ValueError(
                f"{well}: {curve} is not aligned to depth"
            )

        if curve == "GR":
            anomaly = (values < 0) | (values > 300)
        elif curve == "DENS":
            anomaly = (values < 1.5) | (values > 3.2)
        elif curve == "CNL":
            anomaly = (values < -20) | (values > 100)
        elif curve == "SONI":
            anomaly = (values < 40) | (values > 250)
        else:
            anomaly = values <= 0

        anomaly &= np.isfinite(values)

        anomaly_rows.append({
            "WELL": well,
            "CURVE": curve,
            "VALID_N": int(np.isfinite(values).sum()),
            "MISSING_N": int(np.isnan(values).sum()),
            "ANOMALOUS_N": int(anomaly.sum()),
            "MIN": np.nanmin(values) if np.isfinite(values).any() else np.nan,
            "MEDIAN": np.nanmedian(values) if np.isfinite(values).any() else np.nan,
            "MAX": np.nanmax(values) if np.isfinite(values).any() else np.nan,
        })


alignment = pd.DataFrame(alignment_rows)
anomalies = pd.DataFrame(anomaly_rows)

alignment.to_csv(
    OUTPUT_DIR / "depth_alignment_audit.csv",
    index=False
)

anomalies.to_csv(
    OUTPUT_DIR / "log_anomaly_audit.csv",
    index=False
)

print("\nDEPTH ALIGNMENT")
print(alignment.to_string(index=False))

print("\nLOG ANOMALIES")
print(anomalies.to_string(index=False))


# ============================================================
# 4. INSPECT NOTEBOOK 06 INTERPRETED DATA
# ============================================================

if INTERPRETED_FILE is None or not INTERPRETED_FILE.exists():

    warnings.warn(
        "Notebook 06 interpreted CSV not found. "
        "Raw LAS diagnostics and plots will still be generated."
    )

    interpreted = None

else:
    interpreted = pd.read_csv(INTERPRETED_FILE)

    print("\nINTERPRETED DATA LOADED")
    print("File:", INTERPRETED_FILE)
    print("Shape:", interpreted.shape)

    required = [
        "WELL", "DEPT", "PHID", "PHIE",
        "VSH_LARIONOV_OLD_FIELD",
        "SW_ARCHIE_RAW", "SW_SIMANDOUX_RAW"
    ]

    missing_columns = [
        c for c in required if c not in interpreted.columns
    ]

    if missing_columns:
        print("Missing interpreted columns:", missing_columns)


# ============================================================
# 5. SIX-WELL DEPTH TRACKS
# ============================================================

for well in WELLS:

    las = lasio.read(
        str(RAW_DIR / f"Well{well}.las"),
        ignore_data=False
    )

    depth = read_curve(las, "DEPT")

    if depth is None:
        depth = read_curve(las, "DEPTH")

    curves = {
        "GR": read_curve(las, "GR"),
        "DENS": read_curve(las, "DENS"),
        "CNL": read_curve(las, "CNL"),
        "SONI": read_curve(las, "SONI"),
    }

    if well == "X-6":
        curves["RESISTIVITY"] = read_curve(las, "I6FR")
    else:
        curves["RESISTIVITY"] = read_curve(las, "RT")

    g = None

    if interpreted is not None:
        g = interpreted[
            interpreted["WELL"] == well
        ].sort_values("DEPT")

    fig, axes = plt.subplots(
        1, 7,
        figsize=(22, 12),
        sharey=True
    )

    # GR
    axes[0].plot(curves["GR"], depth, lw=0.7)
    axes[0].set_title("GR")
    axes[0].set_xlabel("API")

    # Resistivity
    axes[1].semilogx(
        np.where(curves["RESISTIVITY"] > 0,
                 curves["RESISTIVITY"], np.nan),
        depth,
        lw=0.7
    )
    axes[1].set_title(
        "I6FR" if well == "X-6" else "RT"
    )
    axes[1].set_xlabel("Ω·m")

    # Density
    axes[2].plot(curves["DENS"], depth, lw=0.7)
    axes[2].set_title("RHOB")
    axes[2].set_xlabel("g/cc")

    # Neutron
    axes[3].plot(curves["CNL"], depth, lw=0.7)
    axes[3].set_title("CNL")
    axes[3].set_xlabel("Original units")

    # Sonic
    axes[4].plot(curves["SONI"], depth, lw=0.7)
    axes[4].set_title("SONI")
    axes[4].set_xlabel("μs/ft")

    # Porosity and shale
    if g is not None and "PHID" in g.columns:

        axes[5].plot(g.PHID, g.DEPT, label="PHID")
        axes[5].plot(g.PHIE, g.DEPT, label="PHIE")
        axes[5].plot(
            g.VSH_LARIONOV_OLD_FIELD,
            g.DEPT,
            label="VSH"
        )

        axes[5].legend(fontsize=7)

    axes[5].set_title("Porosity / VSH")
    axes[5].set_xlabel("v/v")

    # Water saturation
    if g is not None and "SW_SIMANDOUX_RAW" in g.columns:

        axes[6].plot(
            g.SW_ARCHIE_RAW,
            g.DEPT,
            label="Archie"
        )

        axes[6].plot(
            g.SW_SIMANDOUX_RAW,
            g.DEPT,
            label="Simandoux"
        )

        axes[6].axvline(
            1,
            color="black",
            linestyle=":",
            lw=0.8
        )

        axes[6].legend(fontsize=7)

    axes[6].set_title("Water saturation")
    axes[6].set_xlabel("Sw")

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_ylim(
            np.nanmax(depth),
            np.nanmin(depth)
        )

    axes[0].set_ylabel("Measured depth (ft)")

    fig.suptitle(
        f"{well} — depth track audit",
        fontsize=14
    )

    plt.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{well}_depth_track_audit.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 6. X-6 POROSITY AND SATURATION ANOMALY CHECKS
# ============================================================

if interpreted is not None:

    x6 = interpreted[
        interpreted["WELL"] == "X-6"
    ].copy()

    checks = []

    for col in [
        "PHID",
        "PHIE",
        "VSH_LARIONOV_OLD_FIELD",
        "SW_ARCHIE_RAW",
        "SW_SIMANDOUX_RAW"
    ]:

        if col not in x6.columns:
            continue

        values = pd.to_numeric(
            x6[col], errors="coerce"
        )

        checks.append({
            "CURVE": col,
            "VALID_N": int(values.notna().sum()),
            "MISSING_N": int(values.isna().sum()),
            "MIN": values.min(),
            "P10": values.quantile(0.10),
            "MEDIAN": values.median(),
            "P90": values.quantile(0.90),
            "MAX": values.max(),
            "BELOW_ZERO_N": int((values < 0).sum()),
            "ABOVE_ONE_N": int((values > 1).sum()),
        })

    x6_checks = pd.DataFrame(checks)

    x6_checks.to_csv(
        OUTPUT_DIR / "X6_porosity_saturation_audit.csv",
        index=False
    )

    print("\nX-6 POROSITY AND SATURATION")
    print(x6_checks.to_string(index=False))


print("\nAUDIT COMPLETE")
print("Results saved to:", OUTPUT_DIR)
