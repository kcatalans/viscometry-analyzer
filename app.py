import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from io import BytesIO, StringIO
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Viscometry Analyzer",
    page_icon="📉",
    layout="wide",
)

st.title("Viscometry Analyzer")

st.markdown(
    """
Upload a **Kinexus/rSpace viscometry CSV file**.

The application extracts the shear rate, shear stress, and shear
viscosity, generates flow curves, fits a power-law model, identifies
an approximately constant-viscosity range, and classifies the observed
flow behavior.
"""
)


# ============================================================
# CANONICAL COLUMN NAMES USED INTERNALLY
# ============================================================

POINT_COL = "Point Index"
SAMPLE_COL = "Sample Description"
ACTION_COL = "Action Name"

TIME_SEQUENCE_COL = "Time (sequence)(s)"
TIME_ACTION_COL = "Time (action)(s)"
TEMPERATURE_COL = "Temperature(°C)"

SHEAR_STRESS_COL = "Shear stress(Pa)"
SHEAR_RATE_COL = "Shear rate(s-1)"
VISCOSITY_COL = "Shear viscosity(Pa s)"

NORMAL_FORCE_COL = "Normal force(N)"
NORMAL_STRESS_COL = "First normal stress difference(Pa)"
GAP_COL = "Gap(mm)"
TORQUE_COL = "Torque(N m)"
ANGULAR_VELOCITY_COL = "Angular velocity(rad/s)"
STEADY_STATE_COL = "Steady state"
POSITION_COL = "Absolute position(rad)"
NOTES_COL = "Point Notes"


# ============================================================
# TEXT AND COLUMN HELPERS
# ============================================================

def normalize_text(value):
    """
    Normalize characters commonly found in rSpace column names.
    """

    text = str(value)

    replacements = {
        "\ufeff": "",
        "\u00a0": " ",
        "−": "-",
        "–": "-",
        "⁻": "-",
        "¹": "1",
        "·": " ",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return " ".join(text.split()).strip()


def canonicalize_column_name(column):
    """
    Map common Kinexus/rSpace column-name variants to one internal name.
    """

    original = normalize_text(column)
    compact = original.lower().replace(" ", "")

    if compact in {"pointindex", "point", "index"}:
        return POINT_COL

    if compact == "sampledescription":
        return SAMPLE_COL

    if compact == "actionname":
        return ACTION_COL

    if compact in {"time(sequence)(s)", "time(sequence)s"}:
        return TIME_SEQUENCE_COL

    if compact in {"time(action)(s)", "time(action)s"}:
        return TIME_ACTION_COL

    if compact in {"temperature(°c)", "temperature(c)"}:
        return TEMPERATURE_COL

    if compact.startswith("shearstress"):
        return SHEAR_STRESS_COL

    if compact.startswith("shearrate"):
        return SHEAR_RATE_COL

    if (
        compact.startswith("shearviscosity")
        or compact.startswith("viscosity")
    ):
        return VISCOSITY_COL

    if compact.startswith("normalforce"):
        return NORMAL_FORCE_COL

    if compact.startswith("firstnormalstressdifference"):
        return NORMAL_STRESS_COL

    if compact.startswith("gap"):
        return GAP_COL

    if compact.startswith("torque"):
        return TORQUE_COL

    if compact.startswith("angularvelocity"):
        return ANGULAR_VELOCITY_COL

    if compact in {"steadystate", "steady-state"}:
        return STEADY_STATE_COL

    if compact.startswith("absoluteposition"):
        return POSITION_COL

    if compact == "pointnotes":
        return NOTES_COL

    return original


# ============================================================
# CSV IMPORT
# ============================================================

def decode_uploaded_file(uploaded_file):
    """
    Decode an uploaded CSV using common rSpace encodings.
    """

    raw_bytes = uploaded_file.getvalue()

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1",
    ]:
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError("The CSV encoding could not be identified.")


def find_viscometry_header(lines):
    """
    Locate the header containing point index, shear rate,
    shear stress, and shear viscosity.

    This supports rSpace exports containing multiple tables.
    """

    for index, line in enumerate(lines):

        normalized = normalize_text(line).lower()

        required_terms = [
            "point index",
            "shear rate",
            "shear stress",
            "shear viscosity",
        ]

        if all(term in normalized for term in required_terms):
            return index

    return None


def read_viscometry_csv(uploaded_file):
    """
    Read the valid viscometry table from an rSpace CSV.
    """

    text = decode_uploaded_file(uploaded_file)
    lines = text.splitlines()

    header_index = find_viscometry_header(lines)

    if header_index is None:
        raise ValueError(
            "No table containing shear rate, shear stress, and "
            "shear viscosity was found."
        )

    table_text = "\n".join(lines[header_index:])

    df = pd.read_csv(
        StringIO(table_text),
        sep=";",
        dtype=str,
        engine="python",
    )

    df.columns = [
        canonicalize_column_name(column)
        for column in df.columns
    ]

    df = df.dropna(how="all")

    # Remove repeated header rows
    if POINT_COL in df.columns:

        is_repeated_header = (
            df[POINT_COL]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("point index")
        )

        df = df.loc[~is_repeated_header].copy()

    return df


def convert_numeric(series):
    """
    Convert decimal-comma and decimal-point values to numbers.
    """

    cleaned = (
        series
        .astype(str)
        .str.strip()
        .str.replace("\u00a0", "", regex=False)
        .str.replace(",", ".", regex=False)
        .replace(
            {
                "": np.nan,
                "nan": np.nan,
                "None": np.nan,
            }
        )
    )

    return pd.to_numeric(cleaned, errors="coerce")


def clean_viscometry_data(df):
    """
    Convert measurement columns to numeric and retain complete,
    physically valid flow-curve rows.
    """

    cleaned = df.copy()

    numeric_columns = [
        POINT_COL,
        TIME_SEQUENCE_COL,
        TIME_ACTION_COL,
        TEMPERATURE_COL,
        SHEAR_STRESS_COL,
        SHEAR_RATE_COL,
        VISCOSITY_COL,
        NORMAL_FORCE_COL,
        NORMAL_STRESS_COL,
        GAP_COL,
        TORQUE_COL,
        ANGULAR_VELOCITY_COL,
        STEADY_STATE_COL,
        POSITION_COL,
    ]

    for column in numeric_columns:

        if column in cleaned.columns:
            cleaned[column] = convert_numeric(cleaned[column])

    cleaned = cleaned.dropna(
        subset=[
            SHEAR_RATE_COL,
            SHEAR_STRESS_COL,
            VISCOSITY_COL,
        ]
    )

    cleaned = cleaned[
        (cleaned[SHEAR_RATE_COL] > 0)
        & (cleaned[SHEAR_STRESS_COL] > 0)
        & (cleaned[VISCOSITY_COL] > 0)
    ]

    # The uploaded rSpace file may contain the valid table twice.
    cleaned = cleaned.drop_duplicates(
        subset=[
            SHEAR_RATE_COL,
            SHEAR_STRESS_COL,
            VISCOSITY_COL,
        ],
        keep="first",
    )

    cleaned = (
        cleaned
        .sort_values(SHEAR_RATE_COL)
        .reset_index(drop=True)
    )

    return cleaned


# ============================================================
# REGRESSION HELPERS
# ============================================================

def linear_regression(x, y):
    """
    Ordinary least-squares linear regression using NumPy.

    Returns slope, intercept, predicted values, and R².
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2:
        return None

    slope, intercept = np.polyfit(x, y, 1)
    predicted = intercept + slope * x

    residual_sum = np.sum((y - predicted) ** 2)
    total_sum = np.sum((y - np.mean(y)) ** 2)

    if total_sum == 0:
        r_squared = 1.0
    else:
        r_squared = 1 - residual_sum / total_sum

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "predicted": predicted,
        "r_squared": float(r_squared),
    }


def fit_power_law(df):
    """
    Fit the power-law model:

        shear stress = K × shear rate^n

    using log10-transformed ordinary least squares.
    """

    x = df[SHEAR_RATE_COL].to_numpy(dtype=float)
    stress = df[SHEAR_STRESS_COL].to_numpy(dtype=float)

    log_x = np.log10(x)
    log_stress = np.log10(stress)

    fit = linear_regression(log_x, log_stress)

    if fit is None:
        return None

    flow_index = fit["slope"]
    log_k = fit["intercept"]
    consistency_index = 10 ** log_k

    predicted_stress = (
        consistency_index
        * x ** flow_index
    )

    return {
        "K": float(consistency_index),
        "n": float(flow_index),
        "r_squared": fit["r_squared"],
        "predicted_stress": predicted_stress,
    }


def classify_flow_behavior(
    flow_index,
    r_squared,
    newtonian_tolerance,
    minimum_fit_r_squared,
):
    """
    Classify the observed flow behavior from the power-law index.

    The classification is explicitly tied to the measured range
    and the selected thresholds.
    """

    if r_squared < minimum_fit_r_squared:

        return {
            "classification": "Inconclusive",
            "description": (
                "The power-law fit does not meet the selected "
                "minimum R² criterion."
            ),
        }

    lower_limit = 1.0 - newtonian_tolerance
    upper_limit = 1.0 + newtonian_tolerance

    if lower_limit <= flow_index <= upper_limit:

        return {
            "classification": (
                "Approximately Newtonian within the measured range"
            ),
            "description": (
                "The fitted flow-behavior index is sufficiently "
                "close to 1 according to the selected tolerance."
            ),
        }

    if flow_index < lower_limit:

        return {
            "classification": "Shear-thinning",
            "description": (
                "The fitted flow-behavior index is below the "
                "selected Newtonian interval."
            ),
        }

    return {
        "classification": "Shear-thickening",
        "description": (
            "The fitted flow-behavior index is above the "
            "selected Newtonian interval."
        ),
    }


# ============================================================
# PLATEAU / CONSTANT-VISCOSITY RANGE
# ============================================================

def find_viscosity_plateau(
    df,
    minimum_points,
    maximum_cv_percent,
    maximum_absolute_log_slope,
):
    """
    Find the widest contiguous shear-rate interval satisfying:

    1. At least the selected minimum number of points.
    2. Viscosity CV <= selected maximum.
    3. Absolute slope of log10(viscosity) vs log10(shear rate)
       <= selected maximum.

    The widest interval in logarithmic shear-rate space is selected.
    """

    x = df[SHEAR_RATE_COL].to_numpy(dtype=float)
    viscosity = df[VISCOSITY_COL].to_numpy(dtype=float)

    best_result = None

    for start in range(len(df)):

        minimum_end = start + minimum_points - 1

        for end in range(minimum_end, len(df)):

            segment_x = x[start:end + 1]
            segment_viscosity = viscosity[start:end + 1]

            mean_viscosity = np.mean(segment_viscosity)

            if mean_viscosity <= 0:
                continue

            if len(segment_viscosity) > 1:
                sd_viscosity = np.std(
                    segment_viscosity,
                    ddof=1,
                )
            else:
                sd_viscosity = 0.0

            cv_percent = (
                sd_viscosity
                / mean_viscosity
                * 100
            )

            fit = linear_regression(
                np.log10(segment_x),
                np.log10(segment_viscosity),
            )

            if fit is None:
                continue

            log_slope = fit["slope"]

            meets_criteria = (
                cv_percent <= maximum_cv_percent
                and abs(log_slope)
                <= maximum_absolute_log_slope
            )

            if not meets_criteria:
                continue

            log_span = np.log10(
                segment_x[-1] / segment_x[0]
            )

            number_of_points = end - start + 1

            candidate = {
                "start_index": start,
                "end_index": end,
                "minimum_rate": float(segment_x[0]),
                "maximum_rate": float(segment_x[-1]),
                "mean_viscosity": float(mean_viscosity),
                "sd_viscosity": float(sd_viscosity),
                "cv_percent": float(cv_percent),
                "log_slope": float(log_slope),
                "slope_r_squared": float(
                    fit["r_squared"]
                ),
                "number_of_points": number_of_points,
                "log_span": float(log_span),
            }

            if best_result is None:

                best_result = candidate

            elif candidate["log_span"] > best_result["log_span"]:

                best_result = candidate

            elif (
                np.isclose(
                    candidate["log_span"],
                    best_result["log_span"],
                )
                and candidate["number_of_points"]
                > best_result["number_of_points"]
            ):

                best_result = candidate

    return best_result


# ============================================================
# REFERENCE VALUES
# ============================================================

def nearest_shear_rate_value(df, target_rate):
    """
    Extract the measurement nearest a requested shear rate.
    """

    index = (
        df[SHEAR_RATE_COL] - target_rate
    ).abs().idxmin()

    row = df.loc[index]

    return {
        "target_rate": float(target_rate),
        "measured_rate": float(row[SHEAR_RATE_COL]),
        "viscosity": float(row[VISCOSITY_COL]),
        "stress": float(row[SHEAR_STRESS_COL]),
    }


def create_png(fig):
    """
    Convert a Matplotlib figure into a 300-dpi PNG buffer.
    """

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=300,
        bbox_inches="tight",
    )

    buffer.seek(0)

    return buffer


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload Kinexus/rSpace viscometry CSV",
    type=["csv"],
)


if uploaded_file is not None:

    # ========================================================
    # IMPORT AND VALIDATION
    # ========================================================

    try:

        raw_df = read_viscometry_csv(uploaded_file)

    except Exception as error:

        st.error("The viscometry table could not be read.")
        st.code(str(error))
        st.stop()


    required_columns = [
        SHEAR_RATE_COL,
        SHEAR_STRESS_COL,
        VISCOSITY_COL,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in raw_df.columns
    ]

    if missing_columns:

        st.error(
            "The following required columns were not found:"
        )

        for column in missing_columns:
            st.write(f"- {column}")

        st.write("Detected columns:")
        st.write(raw_df.columns.tolist())

        st.stop()


    df_plot = clean_viscometry_data(raw_df)

    if len(df_plot) < 3:

        st.error(
            "At least three complete positive data points are "
            "required for the flow analysis."
        )

        st.stop()


    st.success(
        "Viscometry data detected successfully."
    )


    # ========================================================
    # SAMPLE INFORMATION
    # ========================================================

    filename_sample = Path(uploaded_file.name).stem
    sample_name = filename_sample

    if SAMPLE_COL in df_plot.columns:

        sample_values = (
            df_plot[SAMPLE_COL]
            .dropna()
            .astype(str)
            .str.strip()
        )

        sample_values = sample_values[
            sample_values != ""
        ].unique()

        if len(sample_values) > 0:

            candidate_name = sample_values[0]

            if (
                "enter sample description"
                not in candidate_name.lower()
            ):
                sample_name = candidate_name


    rate_min = float(
        df_plot[SHEAR_RATE_COL].min()
    )

    rate_max = float(
        df_plot[SHEAR_RATE_COL].max()
    )

    viscosity_at_minimum_rate = float(
        df_plot.iloc[0][VISCOSITY_COL]
    )

    viscosity_at_maximum_rate = float(
        df_plot.iloc[-1][VISCOSITY_COL]
    )

    viscosity_change_percent = (
        (
            viscosity_at_maximum_rate
            - viscosity_at_minimum_rate
        )
        / viscosity_at_minimum_rate
        * 100
    )


    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:

        st.metric(
            "Sample",
            sample_name,
        )

    with summary_col2:

        st.metric(
            "Valid data points",
            len(df_plot),
        )

    with summary_col3:

        st.metric(
            "Shear-rate range",
            f"{rate_min:g}–{rate_max:g} s⁻¹",
        )


    # ========================================================
    # CLEANED DATA PREVIEW
    # ========================================================

    with st.expander("Show cleaned viscometry data"):

        preview_columns = [
            column
            for column in [
                POINT_COL,
                SHEAR_RATE_COL,
                SHEAR_STRESS_COL,
                VISCOSITY_COL,
                TEMPERATURE_COL,
                TORQUE_COL,
                STEADY_STATE_COL,
            ]
            if column in df_plot.columns
        ]

        preview_df = df_plot[
            preview_columns
        ].copy()

        preview_df = preview_df.rename(
            columns={
                SHEAR_RATE_COL: "Shear rate (s⁻¹)",
                SHEAR_STRESS_COL: "Shear stress (Pa)",
                VISCOSITY_COL: "Viscosity (Pa·s)",
                TEMPERATURE_COL: "Temperature (°C)",
                TORQUE_COL: "Torque (N·m)",
            }
        )

        st.dataframe(
            preview_df,
            use_container_width=True,
            hide_index=True,
        )


    # ========================================================
    # ANALYSIS CRITERIA
    # ========================================================

    st.subheader("Analysis criteria")

    criteria_col1, criteria_col2, criteria_col3, criteria_col4 = (
        st.columns(4)
    )

    with criteria_col1:

        newtonian_tolerance = st.number_input(
            "Newtonian tolerance around n = 1",
            min_value=0.01,
            max_value=0.30,
            value=0.05,
            step=0.01,
            help=(
                "For example, 0.05 classifies n between 0.95 "
                "and 1.05 as approximately Newtonian."
            ),
        )

    with criteria_col2:

        minimum_fit_r_squared = st.number_input(
            "Minimum power-law R²",
            min_value=0.50,
            max_value=1.00,
            value=0.95,
            step=0.01,
        )

    with criteria_col3:

        maximum_plateau_cv = st.number_input(
            "Maximum plateau CV (%)",
            min_value=0.5,
            max_value=25.0,
            value=5.0,
            step=0.5,
        )

    with criteria_col4:

        maximum_plateau_slope = st.number_input(
            "Maximum absolute plateau slope",
            min_value=0.01,
            max_value=0.30,
            value=0.05,
            step=0.01,
            help=(
                "Absolute slope of log(viscosity) versus "
                "log(shear rate)."
            ),
        )


    minimum_plateau_points = st.slider(
        "Minimum points in constant-viscosity range",
        min_value=3,
        max_value=min(15, len(df_plot)),
        value=min(5, len(df_plot)),
        step=1,
    )


    # ========================================================
    # POWER-LAW FIT AND CLASSIFICATION
    # ========================================================

    power_law = fit_power_law(df_plot)

    behavior = classify_flow_behavior(
        flow_index=power_law["n"],
        r_squared=power_law["r_squared"],
        newtonian_tolerance=newtonian_tolerance,
        minimum_fit_r_squared=minimum_fit_r_squared,
    )

    plateau = find_viscosity_plateau(
        df=df_plot,
        minimum_points=minimum_plateau_points,
        maximum_cv_percent=maximum_plateau_cv,
        maximum_absolute_log_slope=maximum_plateau_slope,
    )


    # ========================================================
    # FLOW-BEHAVIOR RESULTS
    # ========================================================

    st.subheader("Flow-behavior analysis")

    result_col1, result_col2, result_col3, result_col4 = (
        st.columns(4)
    )

    with result_col1:

        st.metric(
            "Classification",
            behavior["classification"],
        )

    with result_col2:

        st.metric(
            "Flow index, n",
            f"{power_law['n']:.4f}",
        )

    with result_col3:

        st.metric(
            "Consistency index, K",
            f"{power_law['K']:.5f}",
        )

        st.caption("Unit: Pa·sⁿ")

    with result_col4:

        st.metric(
            "Power-law R²",
            f"{power_law['r_squared']:.4f}",
        )


    st.info(
        f"**Power-law fit:** τ = "
        f"{power_law['K']:.5f} × γ̇"
        f"^{power_law['n']:.4f}. "
        f"**Interpretation:** {behavior['description']}"
    )


    st.caption(
        "The classification applies only to the measured "
        f"{rate_min:g}–{rate_max:g} s⁻¹ range and depends on the "
        "selected thresholds. It is not a universal material label."
    )


    # ========================================================
    # PLATEAU RESULTS
    # ========================================================

    st.markdown(
        "#### Approximately constant-viscosity range"
    )

    if plateau is not None:

        plateau_col1, plateau_col2, plateau_col3, plateau_col4 = (
            st.columns(4)
        )

        with plateau_col1:

            st.metric(
                "Detected range",
                (
                    f"{plateau['minimum_rate']:g}–"
                    f"{plateau['maximum_rate']:g} s⁻¹"
                ),
            )

        with plateau_col2:

            st.metric(
                "Plateau viscosity",
                (
                    f"{plateau['mean_viscosity']:.5f} "
                    f"Pa·s"
                ),
            )

            st.caption(
                f"{plateau['mean_viscosity'] * 1000:.2f} mPa·s"
            )

        with plateau_col3:

            st.metric(
                "Plateau SD",
                (
                    f"{plateau['sd_viscosity']:.5f} "
                    f"Pa·s"
                ),
            )

            st.caption(
                f"CV = {plateau['cv_percent']:.2f}%"
            )

        with plateau_col4:

            st.metric(
                "Points in range",
                plateau["number_of_points"],
            )

            st.caption(
                "Log-log slope = "
                f"{plateau['log_slope']:.4f}"
            )


        st.success(
            "Using the selected criteria, the recommended "
            "constant-viscosity result is "
            f"**{plateau['mean_viscosity']:.5f} ± "
            f"{plateau['sd_viscosity']:.5f} Pa·s** "
            f"over **{plateau['minimum_rate']:g}–"
            f"{plateau['maximum_rate']:g} s⁻¹**."
        )

    else:

        st.warning(
            "No contiguous constant-viscosity range met all "
            "selected criteria. Report viscosity at defined shear "
            "rates rather than one plateau value."
        )


    # ========================================================
    # REFERENCE SHEAR-RATE VALUES
    # ========================================================

    st.markdown("#### Viscosity at reference shear rates")

    reference_targets = [
        0.1,
        1.0,
        10.0,
        100.0,
    ]

    reference_results = [
        nearest_shear_rate_value(
            df_plot,
            target,
        )
        for target in reference_targets
    ]

    reference_columns = st.columns(
        len(reference_results)
    )

    for column, result in zip(
        reference_columns,
        reference_results,
    ):

        with column:

            st.metric(
                f"At {result['target_rate']:g} s⁻¹",
                f"{result['viscosity']:.5f} Pa·s",
            )

            st.caption(
                f"{result['viscosity'] * 1000:.2f} mPa·s"
            )

            if not np.isclose(
                result["target_rate"],
                result["measured_rate"],
                rtol=1e-6,
                atol=1e-9,
            ):

                st.caption(
                    "Nearest measured rate: "
                    f"{result['measured_rate']:g} s⁻¹"
                )


    # ========================================================
    # BASIC SUMMARY
    # ========================================================

    st.markdown("#### Full-range summary")

    full_col1, full_col2, full_col3 = st.columns(3)

    with full_col1:

        st.metric(
            "Viscosity at lowest rate",
            f"{viscosity_at_minimum_rate:.5f} Pa·s",
        )

    with full_col2:

        st.metric(
            "Viscosity at highest rate",
            f"{viscosity_at_maximum_rate:.5f} Pa·s",
        )

    with full_col3:

        st.metric(
            "Full-range change",
            f"{viscosity_change_percent:.1f}%",
        )


   # ========================================================
# AUXILIARY MEASUREMENT INFORMATION
# ========================================================

with st.expander("Measurement conditions and data checks"):

    auxiliary_columns = st.columns(4)

    temperature_mean = np.nan

    # ----------------------------------------------------
    # TEMPERATURE
    # ----------------------------------------------------

    if TEMPERATURE_COL in df_plot.columns:

        temperature = df_plot[
            TEMPERATURE_COL
        ].dropna()

        if not temperature.empty:

            temperature_mean = float(
                temperature.mean()
            )

            temperature_sd = float(
                temperature.std()
            )

            with auxiliary_columns[0]:

                st.metric(
                    "Temperature",
                    f"{temperature_mean:.2f} °C",
                )

                st.caption(
                    f"SD = {temperature_sd:.3f} °C"
                )


    # ----------------------------------------------------
    # GAP
    # ----------------------------------------------------

    if GAP_COL in df_plot.columns:

        gap = df_plot[
            GAP_COL
        ].dropna()

        if not gap.empty:

            with auxiliary_columns[1]:

                st.metric(
                    "Exported mean gap",
                    f"{gap.mean():.4f} mm",
                )


    # ----------------------------------------------------
    # TORQUE
    # ----------------------------------------------------

    if TORQUE_COL in df_plot.columns:

        torque = df_plot[
            TORQUE_COL
        ].dropna()

        if not torque.empty:

            with auxiliary_columns[2]:

                st.metric(
                    "Torque range",
                    (
                        f"{torque.min():.2e}–"
                        f"{torque.max():.2e} N·m"
                    ),
                )


    # ----------------------------------------------------
    # STEADY-STATE VALUE
    # ----------------------------------------------------

    if STEADY_STATE_COL in df_plot.columns:

        steady = df_plot[
            STEADY_STATE_COL
        ].dropna()

        if not steady.empty:

            with auxiliary_columns[3]:

                st.metric(
                    "Mean steady-state value",
                    f"{steady.mean():.4f}",
                )


    # ----------------------------------------------------
    # VISCOSITY CONSISTENCY CHECK
    # ----------------------------------------------------

    calculated_viscosity = (
        df_plot[SHEAR_STRESS_COL]
        / df_plot[SHEAR_RATE_COL]
    )

    relative_difference = (
        (
            calculated_viscosity
            - df_plot[VISCOSITY_COL]
        ).abs()
        / df_plot[VISCOSITY_COL]
        * 100
    )

    st.markdown(
        "##### Viscosity consistency check"
    )

    check_col1, check_col2 = st.columns(2)

    with check_col1:

        st.metric(
            "Median difference",
            f"{relative_difference.median():.4f}%",
        )

    with check_col2:

        st.metric(
            "Maximum difference",
   p recalculates viscosity as shear stress "
        "divided by shear rate and compares the result with "
        "the exported rSpace viscosity."
    )

    # ========================================================
    # PLOT SETTINGS
    # ========================================================

    st.subheader("Plot settings")

    settings_col1, settings_col2, settings_col3 = st.columns(3)

    with settings_col1:

        st.markdown("#### Text")

        overall_title = st.text_input(
            "Figure title",
            "Viscometry Analysis",
        )

        viscosity_title = st.text_input(
            "Viscosity-plot title",
            "Viscosity Flow Curve",
        )

        stress_title = st.text_input(
            "Stress-plot title",
            "Shear Stress Flow Curve",
        )

        show_titles = st.checkbox(
            "Show plot titles",
            value=True,
        )


    with settings_col2:

        st.markdown("#### Axis scales")

        viscosity_x_scale = st.selectbox(
            "Viscosity-plot X scale",
            ["Linear", "Logarithmic"],
            index=1,
        )

        viscosity_y_scale = st.selectbox(
            "Viscosity-plot Y scale",
            ["Linear", "Logarithmic"],
            index=0,
        )

        stress_x_scale = st.selectbox(
            "Stress-plot X scale",
            ["Linear", "Logarithmic"],
            index=1,
        )

        stress_y_scale = st.selectbox(
            "Stress-plot Y scale",
            ["Linear", "Logarithmic"],
            index=1,
        )

        show_grid = st.checkbox(
            "Show grid",
            value=False,
        )


    with settings_col3:

        st.markdown("#### Curve appearance")

        viscosity_color = st.color_picker(
            "Viscosity color",
            "#0000FF",
        )

        stress_color = st.color_picker(
            "Shear-stress color",
            "#FF0000",
        )

        fitted_stress_color = st.color_picker(
            "Power-law fit color",
            "#000000",
        )

        plateau_color = st.color_picker(
            "Plateau highlight color",
            "#90EE90",
        )

        show_markers = st.checkbox(
            "Show data points",
            value=True,
        )

        show_power_law_fit = st.checkbox(
            "Show power-law fit",
            value=True,
        )

        show_plateau = st.checkbox(
            "Highlight detected plateau",
            value=True,
        )


    # ========================================================
    # STYLE DEFAULTS
    # ========================================================

    st.subheader("Style settings")

    style_col1, style_col2, style_col3, style_col4 = st.columns(4)

    with style_col1:

        title_font_size = st.slider(
            "Title font size",
            8,
            30,
            15,
        )

    with style_col2:

        label_font_size = st.slider(
            "Axis-label font size",
            8,
            24,
            15,
        )

    with style_col3:

        tick_font_size = st.slider(
            "Axis-number font size",
            6,
            20,
            15,
        )

    with style_col4:

        legend_font_size = st.slider(
            "Legend font size",
            6,
            20,
            15,
        )


    appearance_col1, appearance_col2 = st.columns(2)

    with appearance_col1:

        line_width = st.slider(
            "Line width",
            min_value=0.5,
            max_value=5.0,
            value=3.0,
            step=0.5,
        )

    with appearance_col2:

        marker_size = st.slider(
            "Marker size",
            min_value=2,
            max_value=12,
            value=7,
        )


    # ========================================================
    # PLOT DATA
    # ========================================================

    shear_rate = df_plot[
        SHEAR_RATE_COL
    ].to_numpy(dtype=float)

    viscosity = df_plot[
        VISCOSITY_COL
    ].to_numpy(dtype=float)

    shear_stress = df_plot[
        SHEAR_STRESS_COL
    ].to_numpy(dtype=float)

    selected_marker = "o" if show_markers else None


    # ========================================================
    # CREATE TWO-PANEL FIGURE
    # ========================================================

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(14, 5.5),
    )

    viscosity_ax = axes[0]
    stress_ax = axes[1]


    # --------------------------------------------------------
    # VISCOSITY PLOT
    # --------------------------------------------------------

    viscosity_ax.plot(
        shear_rate,
        viscosity,
        color=viscosity_color,
        marker=selected_marker,
        markersize=marker_size,
        linewidth=line_width,
        label="Shear viscosity",
    )

    if (
        show_plateau
        and plateau is not None
    ):

        viscosity_ax.axvspan(
            plateau["minimum_rate"],
            plateau["maximum_rate"],
            color=plateau_color,
            alpha=0.25,
            label=(
                "Approximately constant-viscosity range"
            ),
        )

        viscosity_ax.axhline(
            plateau["mean_viscosity"],
            color=viscosity_color,
            linestyle="--",
            linewidth=2,
            label=(
                "Plateau mean = "
                f"{plateau['mean_viscosity']:.5f} Pa·s"
            ),
        )


    viscosity_ax.set_xscale(
        "log"
        if viscosity_x_scale == "Logarithmic"
        else "linear"
    )

    viscosity_ax.set_yscale(
        "log"
        if viscosity_y_scale == "Logarithmic"
        else "linear"
    )

    viscosity_ax.set_xlabel(
        "Shear rate (s⁻¹)",
        fontsize=label_font_size,
    )

    viscosity_ax.set_ylabel(
        "Shear viscosity (Pa·s)",
        fontsize=label_font_size,
    )

    if show_titles:

        viscosity_ax.set_title(
            viscosity_title,
            fontsize=title_font_size,
        )

    viscosity_ax.tick_params(
        axis="both",
        labelsize=tick_font_size,
        direction="out",
    )

    viscosity_ax.legend(
        frameon=False,
        fontsize=legend_font_size,
    )


    # --------------------------------------------------------
    # SHEAR-STRESS PLOT
    # --------------------------------------------------------

    stress_ax.plot(
        shear_rate,
        shear_stress,
        color=stress_color,
        marker=selected_marker,
        markersize=marker_size,
        linewidth=line_width,
        label="Measured shear stress",
    )

    if show_power_law_fit:

        stress_ax.plot(
            shear_rate,
            power_law["predicted_stress"],
            color=fitted_stress_color,
            linestyle="--",
            linewidth=2,
            label=(
                "Power-law fit: "
                f"n = {power_law['n']:.3f}, "
                f"R² = {power_law['r_squared']:.4f}"
            ),
        )


    stress_ax.set_xscale(
        "log"
        if stress_x_scale == "Logarithmic"
        else "linear"
    )

    stress_ax.set_yscale(
        "log"
        if stress_y_scale == "Logarithmic"
        else "linear"
    )

    stress_ax.set_xlabel(
        "Shear rate (s⁻¹)",
        fontsize=label_font_size,
    )

    stress_ax.set_ylabel(
        "Shear stress (Pa)",
        fontsize=label_font_size,
    )

    if show_titles:

        stress_ax.set_title(
            stress_title,
            fontsize=title_font_size,
        )

    stress_ax.tick_params(
        axis="both",
        labelsize=tick_font_size,
        direction="out",
    )

    stress_ax.legend(
        frameon=False,
        fontsize=legend_font_size,
    )


    # --------------------------------------------------------
    # GENERAL FIGURE STYLE
    # --------------------------------------------------------

    for axis in axes:

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

        if show_grid:

            axis.grid(
                True,
                which="both",
                alpha=0.25,
            )


    if show_titles and overall_title.strip():

        fig.suptitle(
            overall_title,
            fontsize=title_font_size,
            y=1.02,
        )


    fig.tight_layout()


    # ========================================================
    # DISPLAY AND DOWNLOAD COMBINED FIGURE
    # ========================================================

    st.subheader("Viscometry plots")

    st.pyplot(
        fig,
        use_container_width=True,
    )

    combined_png = create_png(fig)

    st.download_button(
        "Download combined plot as PNG (300 dpi)",
        data=combined_png,
        file_name="viscometry_analysis.png",
        mime="image/png",
    )


    # ========================================================
    # INDIVIDUAL FIGURE DOWNLOADS
    # ========================================================

    individual_col1, individual_col2 = st.columns(2)


    # Viscosity-only plot
    fig_viscosity, ax_viscosity = plt.subplots(
        figsize=(8, 5.5)
    )

    ax_viscosity.plot(
        shear_rate,
        viscosity,
        color=viscosity_color,
        marker=selected_marker,
        markersize=marker_size,
        linewidth=line_width,
        label="Shear viscosity",
    )

    if show_plateau and plateau is not None:

        ax_viscosity.axvspan(
            plateau["minimum_rate"],
            plateau["maximum_rate"],
            color=plateau_color,
            alpha=0.25,
        )

        ax_viscosity.axhline(
            plateau["mean_viscosity"],
            color=viscosity_color,
            linestyle="--",
            linewidth=2,
            label=(
                f"Mean = "
                f"{plateau['mean_viscosity']:.5f} Pa·s"
            ),
        )

    ax_viscosity.set_xscale(
        "log"
        if viscosity_x_scale == "Logarithmic"
        else "linear"
    )

    ax_viscosity.set_yscale(
        "log"
        if viscosity_y_scale == "Logarithmic"
        else "linear"
    )

    ax_viscosity.set_xlabel(
        "Shear rate (s⁻¹)",
        fontsize=label_font_size,
    )

    ax_viscosity.set_ylabel(
        "Shear viscosity (Pa·s)",
        fontsize=label_font_size,
    )

    if show_titles:

        ax_viscosity.set_title(
            viscosity_title,
            fontsize=title_font_size,
        )

    ax_viscosity.tick_params(
        labelsize=tick_font_size
    )

    ax_viscosity.legend(
        frameon=False,
        fontsize=legend_font_size,
    )

    ax_viscosity.spines["top"].set_visible(False)
    ax_viscosity.spines["right"].set_visible(False)

    if show_grid:
        ax_viscosity.grid(
            True,
            which="both",
            alpha=0.25,
        )

    fig_viscosity.tight_layout()


    # Stress-only plot
    fig_stress, ax_stress = plt.subplots(
        figsize=(8, 5.5)
    )

    ax_stress.plot(
        shear_rate,
        shear_stress,
        color=stress_color,
        marker=selected_marker,
        markersize=marker_size,
        linewidth=line_width,
        label="Measured shear stress",
    )

    if show_power_law_fit:

        ax_stress.plot(
            shear_rate,
            power_law["predicted_stress"],
            color=fitted_stress_color,
            linestyle="--",
            linewidth=2,
            label=(
                f"Power law: n = "
                f"{power_law['n']:.3f}"
            ),
        )

    ax_stress.set_xscale(
        "log"
        if stress_x_scale == "Logarithmic"
        else "linear"
    )

    ax_stress.set_yscale(
        "log"
        if stress_y_scale == "Logarithmic"
        else "linear"
    )

    ax_stress.set_xlabel(
        "Shear rate (s⁻¹)",
        fontsize=label_font_size,
    )

    ax_stress.set_ylabel(
        "Shear stress (Pa)",
        fontsize=label_font_size,
    )

    if show_titles:

        ax_stress.set_title(
            stress_title,
            fontsize=title_font_size,
        )

    ax_stress.tick_params(
        labelsize=tick_font_size
    )

    ax_stress.legend(
        frameon=False,
        fontsize=legend_font_size,
    )

    ax_stress.spines["top"].set_visible(False)
    ax_stress.spines["right"].set_visible(False)

    if show_grid:
        ax_stress.grid(
            True,
            which="both",
            alpha=0.25,
        )

    fig_stress.tight_layout()


    with individual_col1:

        viscosity_png = create_png(
            fig_viscosity
        )

        st.download_button(
            "Download viscosity plot",
            data=viscosity_png,
            file_name="viscosity_flow_curve.png",
            mime="image/png",
        )


    with individual_col2:

        stress_png = create_png(
            fig_stress
        )

        st.download_button(
            "Download shear-stress plot",
            data=stress_png,
            file_name="shear_stress_flow_curve.png",
            mime="image/png",
        )


    # ========================================================
    # SUGGESTED REPORTING
    # ========================================================

    st.subheader("Suggested reporting")

    reporting_text = (
        f"Viscometry was performed over a shear-rate range of "
        f"{rate_min:g}–{rate_max:g} s⁻¹. "
        f"The shear stress data were fitted using the power-law "
        f"model τ = Kγ̇ⁿ, giving K = "
        f"{power_law['K']:.5f} Pa·sⁿ, "
        f"n = {power_law['n']:.4f}, and "
        f"R² = {power_law['r_squared']:.4f}. "
        f"Using a Newtonian tolerance of ±"
        f"{newtonian_tolerance:.2f} around n = 1, the observed "
        f"behavior was classified as "
        f"{behavior['classification'].lower()}."
    )

    if plateau is not None:

        reporting_text += (
            f" An approximately constant-viscosity range was "
            f"identified from "
            f"{plateau['minimum_rate']:g} to "
            f"{plateau['maximum_rate']:g} s⁻¹, with a mean "
            f"viscosity of "
            f"{plateau['mean_viscosity']:.5f} ± "
            f"{plateau['sd_viscosity']:.5f} Pa·s "
            f"(CV = {plateau['cv_percent']:.2f}%)."
        )

    reporting_text += (
        f" Across the complete measured range, viscosity changed "
        f"from {viscosity_at_minimum_rate:.5f} Pa·s at "
        f"{rate_min:g} s⁻¹ to "
        f"{viscosity_at_maximum_rate:.5f} Pa·s at "
        f"{rate_max:g} s⁻¹."
    )

    st.info(reporting_text)


    # ========================================================
    # EXPORT ANALYSIS SUMMARY
    # ========================================================

    summary_rows = [
        {
            "Parameter": "Minimum shear rate",
            "Value": rate_min,
            "Unit": "s-1",
        },
        {
            "Parameter": "Maximum shear rate",
            "Value": rate_max,
            "Unit": "s-1",
        },
        {
            "Parameter": "Power-law consistency index K",
            "Value": power_law["K"],
            "Unit": "Pa s^n",
        },
        {
            "Parameter": "Power-law flow index n",
            "Value": power_law["n"],
            "Unit": "-",
        },
        {
            "Parameter": "Power-law R squared",
            "Value": power_law["r_squared"],
            "Unit": "-",
        },
        {
            "Parameter": "Flow classification",
            "Value": behavior["classification"],
            "Unit": "",
        },
        {
            "Parameter": "Viscosity at minimum rate",
            "Value": viscosity_at_minimum_rate,
            "Unit": "Pa s",
        },
        {
            "Parameter": "Viscosity at maximum rate",
            "Value": viscosity_at_maximum_rate,
            "Unit": "Pa s",
        },
        {
            "Parameter": "Full-range viscosity change",
            "Value": viscosity_change_percent,
            "Unit": "%",
        },
    ]


    if plateau is not None:

        summary_rows.extend(
            [
                {
                    "Parameter": "Plateau minimum rate",
                    "Value": plateau["minimum_rate"],
                    "Unit": "s-1",
                },
                {
                    "Parameter": "Plateau maximum rate",
                    "Value": plateau["maximum_rate"],
                    "Unit": "s-1",
                },
                {
                    "Parameter": "Plateau mean viscosity",
                    "Value": plateau["mean_viscosity"],
                    "Unit": "Pa s",
                },
                {
                    "Parameter": "Plateau viscosity SD",
                    "Value": plateau["sd_viscosity"],
                    "Unit": "Pa s",
                },
                {
                    "Parameter": "Plateau viscosity CV",
                    "Value": plateau["cv_percent"],
                    "Unit": "%",
                },
                {
                    "Parameter": "Plateau log-log slope",
                    "Value": plateau["log_slope"],
                    "Unit": "-",
                },
                {
                    "Parameter": "Plateau points",
                    "Value": plateau["number_of_points"],
                    "Unit": "points",
                },
            ]
        )


    for result in reference_results:

        summary_rows.append(
            {
                "Parameter": (
                    "Viscosity nearest "
                    f"{result['target_rate']:g} s-1"
                ),
                "Value": result["viscosity"],
                "Unit": "Pa s",
            }
        )

        summary_rows.append(
            {
                "Parameter": (
                    "Actual measured rate nearest "
                    f"{result['target_rate']:g} s-1"
                ),
                "Value": result["measured_rate"],
                "Unit": "s-1",
            }
        )


    analysis_summary = pd.DataFrame(
        summary_rows
    )

    analysis_csv = (
        analysis_summary
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        "Download analysis summary as CSV",
        data=analysis_csv,
        file_name="viscometry_analysis_summary.csv",
        mime="text/csv",
    )


    # ========================================================
    # EXPORT CLEANED DATA WITH MODEL VALUES
    # ========================================================

    cleaned_export = df_plot.copy()

    cleaned_export[
        "Power-law fitted shear stress(Pa)"
    ] = power_law["predicted_stress"]

    cleaned_export[
        "Calculated viscosity from stress/rate(Pa s)"
    ] = (
        cleaned_export[SHEAR_STRESS_COL]
        / cleaned_export[SHEAR_RATE_COL]
    )

    cleaned_export[
        "Inside detected plateau"
    ] = False

    if plateau is not None:

        plateau_mask = (
            (
                cleaned_export[SHEAR_RATE_COL]
                >= plateau["minimum_rate"]
            )
            & (
                cleaned_export[SHEAR_RATE_COL]
                <= plateau["maximum_rate"]
            )
        )

        cleaned_export.loc[
            plateau_mask,
            "Inside detected plateau"
        ] = True


    cleaned_csv = (
        cleaned_export
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        "Download cleaned data with fitted values",
        data=cleaned_csv,
        file_name="cleaned_viscometry_with_fit.csv",
        mime="text/csv",
    )


    # Free figure memory
    plt.close(fig)
    plt.close(fig_viscosity)
    plt.close(fig_stress)
