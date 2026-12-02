import io
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score


# ============================================================
# Streamlit configuration
# ============================================================

st.set_page_config(
    page_title="Viscometry Analysis",
    page_icon="📈",
    layout="wide",
)

st.title("Viscometry Analysis")
st.caption(
    "Analysis of viscosity and shear-stress flow curves, including "
    "power-law fitting, Newtonian fitting, plateau analysis and flow classification."
)


# ============================================================
# Helper functions
# ============================================================

def clean_column_name(column):
    """Return a normalized column name for automatic column recognition."""
    column = str(column)
    column = column.replace("\n", " ")
    column = column.replace("γ̇", "shear rate")
    column = column.replace("τ", "shear stress")
    column = column.replace("η", "viscosity")
    column = re.sub(r"\s+", " ", column)
    return column.strip().lower()


def read_kinexus_csv(uploaded_file):
    """
    Read common Kinexus/rSpace CSV exports.

    Supports:
    - semicolon or comma separators
    - decimal commas or decimal points
    - metadata lines before the table header
    """
    raw = uploaded_file.getvalue()

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    lines = text.splitlines()

    header_index = None

    header_keywords = [
        "shear rate",
        "shear stress",
        "shear viscosity",
        "viscosity",
        "point index",
    ]

    for index, line in enumerate(lines):
        lower_line = line.lower()

        if (
            any(keyword in lower_line for keyword in header_keywords)
            and (";" in line or "," in line or "\t" in line)
        ):
            header_index = index
            break

    if header_index is None:
        header_index = 0

    table_text = "\n".join(lines[header_index:])

    candidate_settings = [
        {"sep": ";", "decimal": ","},
        {"sep": ";", "decimal": "."},
        {"sep": ",", "decimal": "."},
        {"sep": "\t", "decimal": ","},
        {"sep": "\t", "decimal": "."},
    ]

    best_dataframe = None
    best_score = -1

    for settings in candidate_settings:
        try:
            dataframe = pd.read_csv(
                io.StringIO(table_text),
                sep=settings["sep"],
                decimal=settings["decimal"],
                engine="python",
            )

            dataframe = dataframe.dropna(axis=1, how="all")
            dataframe = dataframe.dropna(axis=0, how="all")

            score = dataframe.shape[1]

            normalized_columns = [
                clean_column_name(column)
                for column in dataframe.columns
            ]

            for column in normalized_columns:
                if "shear rate" in column:
                    score += 10
                if "shear stress" in column:
                    score += 10
                if "viscosity" in column:
                    score += 10

            if score > best_score:
                best_score = score
                best_dataframe = dataframe

        except Exception:
            continue

    if best_dataframe is None or best_dataframe.empty:
        raise ValueError("The CSV file could not be read.")

    # Remove completely empty and unnamed columns
    best_dataframe = best_dataframe.dropna(axis=1, how="all")

    best_dataframe = best_dataframe.loc[
        :,
        ~best_dataframe.columns.astype(str).str.contains(
            "^Unnamed",
            case=False,
            regex=True,
        ),
    ]

    return best_dataframe


def find_column(dataframe, required_terms, excluded_terms=None):
    """
    Automatically find a column containing all required terms.

    Example:
        required_terms=["shear", "rate"]
    """
    if excluded_terms is None:
        excluded_terms = []

    for column in dataframe.columns:
        normalized = clean_column_name(column)

        if (
            all(term in normalized for term in required_terms)
            and not any(term in normalized for term in excluded_terms)
        ):
            return column

    return None


def convert_numeric(series):
    """
    Convert a pandas Series to numeric.

    Handles:
    - decimal commas
    - decimal points
    - spaces
    - scientific notation
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace("\u00a0", "", regex=False)
    cleaned = cleaned.str.replace(" ", "", regex=False)

    comma_present = cleaned.str.contains(",", regex=False).any()
    point_present = cleaned.str.contains(".", regex=False).any()

    if comma_present and point_present:
        # Assume European thousands separators such as 1.234,56
        cleaned = cleaned.str.replace(".", "", regex=False)
        cleaned = cleaned.str.replace(",", ".", regex=False)

    elif comma_present:
        cleaned = cleaned.str.replace(",", ".", regex=False)

    cleaned = cleaned.str.replace(
        r"[^0-9eE+\-.]",
        "",
        regex=True,
    )

    return pd.to_numeric(cleaned, errors="coerce")


def power_law_model(shear_rate, consistency_index, flow_index):
    """
    Ostwald-de Waele power-law model:

        shear stress = K * shear rate**n
    """
    return consistency_index * np.power(shear_rate, flow_index)


def fit_direct_power_law(shear_rate, shear_stress):
    """
    Fit tau = K * gamma_dot**n directly in the original stress units.

    Returns:
        K
        n
        R² in original stress units
        predicted stress
    """
    valid = (
        np.isfinite(shear_rate)
        & np.isfinite(shear_stress)
        & (shear_rate > 0)
        & (shear_stress > 0)
    )

    x = np.asarray(shear_rate[valid], dtype=float)
    y = np.asarray(shear_stress[valid], dtype=float)

    if len(x) < 3:
        return None

    log_slope, log_intercept = np.polyfit(
        np.log(x),
        np.log(y),
        1,
    )

    initial_n = float(np.clip(log_slope, 0.05, 2.5))
    initial_k = float(np.exp(log_intercept))

    try:
        parameters, _ = curve_fit(
            power_law_model,
            x,
            y,
            p0=[initial_k, initial_n],
            bounds=([0.0, 0.01], [np.inf, 3.0]),
            maxfev=50000,
        )

        consistency_index = float(parameters[0])
        flow_index = float(parameters[1])

    except Exception:
        consistency_index = initial_k
        flow_index = initial_n

    predicted = power_law_model(
        x,
        consistency_index,
        flow_index,
    )

    r_squared = r2_score(y, predicted)

    return {
        "K": consistency_index,
        "n": flow_index,
        "r2": float(r_squared),
        "x": x,
        "y": y,
        "predicted": predicted,
    }


def fit_log_power_law(shear_rate, shear_stress):
    """
    Fit the linearized power-law model:

        ln(tau) = ln(K) + n*ln(gamma_dot)

    This fit is included as a diagnostic comparison.
    """
    valid = (
        np.isfinite(shear_rate)
        & np.isfinite(shear_stress)
        & (shear_rate > 0)
        & (shear_stress > 0)
    )

    x = np.asarray(shear_rate[valid], dtype=float)
    y = np.asarray(shear_stress[valid], dtype=float)

    if len(x) < 3:
        return None

    log_x = np.log(x)
    log_y = np.log(y)

    flow_index, log_k = np.polyfit(log_x, log_y, 1)

    consistency_index = float(np.exp(log_k))
    flow_index = float(flow_index)

    predicted = power_law_model(
        x,
        consistency_index,
        flow_index,
    )

    predicted_log = np.log(predicted)
    r_squared_log = r2_score(log_y, predicted_log)
    r_squared_original = r2_score(y, predicted)

    return {
        "K": consistency_index,
        "n": flow_index,
        "r2_log": float(r_squared_log),
        "r2_original": float(r_squared_original),
        "x": x,
        "y": y,
        "predicted": predicted,
    }


def fit_newtonian_model(shear_rate, shear_stress):
    """
    Fit the Newtonian relationship through the origin:

        shear stress = viscosity * shear rate

    The fitted slope is the dynamic viscosity.
    """
    valid = (
        np.isfinite(shear_rate)
        & np.isfinite(shear_stress)
        & (shear_rate >= 0)
        & (shear_stress >= 0)
    )

    x = np.asarray(shear_rate[valid], dtype=float)
    y = np.asarray(shear_stress[valid], dtype=float)

    if len(x) < 2 or np.sum(x**2) == 0:
        return None

    viscosity = float(np.sum(x * y) / np.sum(x**2))
    predicted = viscosity * x

    r_squared = r2_score(y, predicted)

    rmse = float(
        np.sqrt(
            np.mean(
                np.square(y - predicted)
            )
        )
    )

    return {
        "viscosity": viscosity,
        "r2": float(r_squared),
        "rmse": rmse,
        "x": x,
        "y": y,
        "predicted": predicted,
    }


def linear_interpolated_value(x, y, target):
    """
    Interpolate y at a requested x value.

    No extrapolation is performed outside the measured range.
    """
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x_valid = np.asarray(x[valid], dtype=float)
    y_valid = np.asarray(y[valid], dtype=float)

    if len(x_valid) < 2:
        return np.nan

    order = np.argsort(x_valid)
    x_valid = x_valid[order]
    y_valid = y_valid[order]

    if target < np.min(x_valid) or target > np.max(x_valid):
        return np.nan

    return float(np.interp(target, x_valid, y_valid))


def detect_viscosity_plateau(
    shear_rate,
    viscosity,
    minimum_points=5,
    maximum_cv_percent=3.0,
    maximum_slope_per_decade_percent=5.0,
):
    """
    Detect a stable high-shear viscosity plateau.

    The algorithm evaluates every possible contiguous tail of the dataset.
    A candidate must:
    - contain at least minimum_points
    - have a CV below the selected limit
    - have a small viscosity slope versus log10(shear rate)

    The longest valid high-shear tail is selected.
    """
    valid = (
        np.isfinite(shear_rate)
        & np.isfinite(viscosity)
        & (shear_rate > 0)
        & (viscosity > 0)
    )

    x = np.asarray(shear_rate[valid], dtype=float)
    y = np.asarray(viscosity[valid], dtype=float)

    if len(x) < minimum_points:
        return None

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    best_candidate = None

    for start in range(0, len(x) - minimum_points + 1):
        candidate_x = x[start:]
        candidate_y = y[start:]

        if len(candidate_x) < minimum_points:
            continue

        mean_viscosity = float(np.mean(candidate_y))
        standard_deviation = float(
            np.std(candidate_y, ddof=1)
        )

        if mean_viscosity <= 0:
            continue

        cv_percent = (
            standard_deviation
            / mean_viscosity
            * 100.0
        )

        if np.ptp(np.log10(candidate_x)) == 0:
            continue

        slope, _ = np.polyfit(
            np.log10(candidate_x),
            candidate_y,
            1,
        )

        slope_per_decade_percent = (
            slope
            / mean_viscosity
            * 100.0
        )

        relative_change_percent = (
            (candidate_y[-1] - candidate_y[0])
            / candidate_y[0]
            * 100.0
        )

        if (
            cv_percent <= maximum_cv_percent
            and abs(slope_per_decade_percent)
            <= maximum_slope_per_decade_percent
        ):
            best_candidate = {
                "x": candidate_x,
                "y": candidate_y,
                "start_rate": float(candidate_x[0]),
                "end_rate": float(candidate_x[-1]),
                "mean": mean_viscosity,
                "sd": standard_deviation,
                "cv_percent": float(cv_percent),
                "slope_per_decade_percent": float(
                    slope_per_decade_percent
                ),
                "relative_change_percent": float(
                    relative_change_percent
                ),
                "number_of_points": int(len(candidate_x)),
            }

            # The first valid candidate is the longest valid tail.
            break

    return best_candidate


def calculate_main_range_change(shear_rate, viscosity):
    """
    Calculate the viscosity change over the central measured range.

    The lowest 10% of shear-rate points are excluded to reduce the effect of
    startup points or measurements near the instrument's low-torque limit.
    """
    valid = (
        np.isfinite(shear_rate)
        & np.isfinite(viscosity)
        & (shear_rate > 0)
        & (viscosity > 0)
    )

    x = np.asarray(shear_rate[valid], dtype=float)
    y = np.asarray(viscosity[valid], dtype=float)

    if len(x) < 4:
        return None

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    start_index = max(
        0,
        int(np.floor(0.10 * len(x))),
    )

    x_analysis = x[start_index:]
    y_analysis = y[start_index:]

    if len(x_analysis) < 2:
        return None

    relative_change_percent = (
        (y_analysis[-1] - y_analysis[0])
        / y_analysis[0]
        * 100.0
    )

    log_slope, _ = np.polyfit(
        np.log10(x_analysis),
        np.log10(y_analysis),
        1,
    )

    return {
        "start_rate": float(x_analysis[0]),
        "end_rate": float(x_analysis[-1]),
        "start_viscosity": float(y_analysis[0]),
        "end_viscosity": float(y_analysis[-1]),
        "relative_change_percent": float(
            relative_change_percent
        ),
        "log_viscosity_slope": float(log_slope),
    }


def classify_flow_behavior(
    flow_index,
    plateau_result,
    trend_result,
    newtonian_n_tolerance=0.05,
    trend_threshold_percent=10.0,
):
    """
    Classify the sample using both:
    - power-law flow index n
    - measured viscosity trend
    - presence or absence of a stable plateau

    This prevents classification from depending on n alone.
    """
    if trend_result is None:
        if flow_index < 1.0 - newtonian_n_tolerance:
            return (
                "Shear thinning",
                "Classification based mainly on the power-law flow index.",
            )

        if flow_index > 1.0 + newtonian_n_tolerance:
            return (
                "Shear thickening",
                "Classification based mainly on the power-law flow index.",
            )

        return (
            "Approximately Newtonian",
            "The power-law flow index is close to 1.",
        )

    viscosity_change = trend_result[
        "relative_change_percent"
    ]

    stable_plateau = plateau_result is not None

    if (
        stable_plateau
        and abs(flow_index - 1.0)
        <= newtonian_n_tolerance
    ):
        return (
            "Approximately Newtonian",
            "A stable viscosity plateau was detected and the flow index is close to 1.",
        )

    if (
        viscosity_change <= -trend_threshold_percent
        or flow_index < 1.0 - newtonian_n_tolerance
    ):
        return (
            "Shear thinning",
            "Viscosity decreases with shear rate and/or the flow index is below the Newtonian range.",
        )

    if (
        viscosity_change >= trend_threshold_percent
        or flow_index > 1.0 + newtonian_n_tolerance
    ):
        return (
            "Shear thickening",
            "Viscosity increases with shear rate and/or the flow index is above the Newtonian range.",
        )

    return (
        "Approximately Newtonian",
        "Only a small viscosity change was observed and the flow index is close to 1.",
    )


def safe_file_name(name):
    """Convert a title into a safe download filename."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    cleaned = cleaned.strip("_")

    if not cleaned:
        cleaned = "viscometry_analysis"

    return cleaned


# ============================================================
# File upload
# ============================================================

uploaded_file = st.file_uploader(
    "Upload a Kinexus/rSpace viscometry CSV file",
    type=["csv", "txt"],
)

if uploaded_file is None:
    st.info("Upload a CSV file to begin the analysis.")
    st.stop()


# ============================================================
# Read uploaded data
# ============================================================

try:
    raw_dataframe = read_kinexus_csv(uploaded_file)

except Exception as error:
    st.error(f"The file could not be read: {error}")
    st.stop()


# ============================================================
# Automatic column detection
# ============================================================

automatic_shear_rate = find_column(
    raw_dataframe,
    required_terms=["shear", "rate"],
)

automatic_shear_stress = find_column(
    raw_dataframe,
    required_terms=["shear", "stress"],
    excluded_terms=["modulus"],
)

automatic_viscosity = find_column(
    raw_dataframe,
    required_terms=["viscosity"],
)

all_columns = list(raw_dataframe.columns)

st.sidebar.header("Data columns")

shear_rate_default = (
    all_columns.index(automatic_shear_rate)
    if automatic_shear_rate in all_columns
    else 0
)

shear_rate_column = st.sidebar.selectbox(
    "Shear-rate column",
    options=all_columns,
    index=shear_rate_default,
)

stress_options = ["Calculate from viscosity"] + all_columns

if automatic_shear_stress in all_columns:
    stress_default = (
        all_columns.index(automatic_shear_stress) + 1
    )
else:
    stress_default = 0

shear_stress_selection = st.sidebar.selectbox(
    "Shear-stress column",
    options=stress_options,
    index=stress_default,
)

viscosity_options = ["Calculate from stress"] + all_columns

if automatic_viscosity in all_columns:
    viscosity_default = (
        all_columns.index(automatic_viscosity) + 1
    )
else:
    viscosity_default = 0

viscosity_selection = st.sidebar.selectbox(
    "Viscosity column",
    options=viscosity_options,
    index=viscosity_default,
)


# ============================================================
# Prepare analysis data
# ============================================================

shear_rate = convert_numeric(
    raw_dataframe[shear_rate_column]
)

if viscosity_selection != "Calculate from stress":
    viscosity = convert_numeric(
        raw_dataframe[viscosity_selection]
    )
else:
    viscosity = None

if shear_stress_selection != "Calculate from viscosity":
    shear_stress = convert_numeric(
        raw_dataframe[shear_stress_selection]
    )
else:
    shear_stress = None

if viscosity is None and shear_stress is None:
    st.error(
        "Select either a measured viscosity column or a measured "
        "shear-stress column."
    )
    st.stop()

if viscosity is None:
    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):
        viscosity = shear_stress / shear_rate

if shear_stress is None:
    shear_stress = viscosity * shear_rate

analysis_dataframe = pd.DataFrame(
    {
        "Shear rate (s^-1)": shear_rate,
        "Viscosity (Pa.s)": viscosity,
        "Shear stress (Pa)": shear_stress,
    }
)

analysis_dataframe = analysis_dataframe.replace(
    [np.inf, -np.inf],
    np.nan,
)

analysis_dataframe = analysis_dataframe.dropna(
    subset=[
        "Shear rate (s^-1)",
        "Viscosity (Pa.s)",
        "Shear stress (Pa)",
    ]
)

analysis_dataframe = analysis_dataframe[
    (analysis_dataframe["Shear rate (s^-1)"] > 0)
    & (analysis_dataframe["Viscosity (Pa.s)"] > 0)
    & (analysis_dataframe["Shear stress (Pa)"] > 0)
]

analysis_dataframe = analysis_dataframe.sort_values(
    "Shear rate (s^-1)"
).reset_index(drop=True)

if len(analysis_dataframe) < 3:
    st.error(
        "At least three valid positive measurement points are required."
    )
    st.stop()

x = analysis_dataframe[
    "Shear rate (s^-1)"
].to_numpy(dtype=float)

viscosity_values = analysis_dataframe[
    "Viscosity (Pa.s)"
].to_numpy(dtype=float)

stress_values = analysis_dataframe[
    "Shear stress (Pa)"
].to_numpy(dtype=float)


# ============================================================
# Analysis settings
# ============================================================

st.sidebar.header("Analysis settings")

minimum_plateau_points = st.sidebar.number_input(
    "Minimum plateau points",
    min_value=3,
    max_value=max(3, len(analysis_dataframe)),
    value=min(5, len(analysis_dataframe)),
    step=1,
)

maximum_plateau_cv = st.sidebar.number_input(
    "Maximum plateau CV (%)",
    min_value=0.5,
    max_value=20.0,
    value=3.0,
    step=0.5,
)

maximum_plateau_slope = st.sidebar.number_input(
    "Maximum plateau slope (% per decade)",
    min_value=1.0,
    max_value=30.0,
    value=5.0,
    step=1.0,
)

newtonian_n_tolerance = st.sidebar.number_input(
    "Newtonian n tolerance",
    min_value=0.01,
    max_value=0.20,
    value=0.05,
    step=0.01,
    help=(
        "With 0.05, n values from 0.95 to 1.05 are considered "
        "close to Newtonian, provided the viscosity trend also supports it."
    ),
)

trend_threshold = st.sidebar.number_input(
    "Significant viscosity change (%)",
    min_value=2.0,
    max_value=50.0,
    value=10.0,
    step=1.0,
)


# ============================================================
# Perform fitting and classification
# ============================================================

direct_power_fit = fit_direct_power_law(
    x,
    stress_values,
)

log_power_fit = fit_log_power_law(
    x,
    stress_values,
)

newtonian_fit = fit_newtonian_model(
    x,
    stress_values,
)

plateau_result = detect_viscosity_plateau(
    x,
    viscosity_values,
    minimum_points=int(minimum_plateau_points),
    maximum_cv_percent=float(maximum_plateau_cv),
    maximum_slope_per_decade_percent=float(
        maximum_plateau_slope
    ),
)

trend_result = calculate_main_range_change(
    x,
    viscosity_values,
)

if direct_power_fit is None:
    st.error("The power-law fit could not be calculated.")
    st.stop()

flow_classification, classification_reason = (
    classify_flow_behavior(
        flow_index=direct_power_fit["n"],
        plateau_result=plateau_result,
        trend_result=trend_result,
        newtonian_n_tolerance=float(
            newtonian_n_tolerance
        ),
        trend_threshold_percent=float(
            trend_threshold
        ),
    )
)


# ============================================================
# Plot settings
# ============================================================

st.sidebar.header("Plot settings")

plot_title = st.sidebar.text_input(
    "Main title",
    value="Viscometry Analysis",
)

viscosity_title = st.sidebar.text_input(
    "Viscosity plot title",
    value="Viscosity Flow Curve",
)

stress_title = st.sidebar.text_input(
    "Stress plot title",
    value="Shear Stress Flow Curve",
)

x_label = st.sidebar.text_input(
    "X-axis label",
    value="Shear rate (s⁻¹)",
)

viscosity_y_label = st.sidebar.text_input(
    "Viscosity Y-axis label",
    value="Shear viscosity (Pa·s)",
)

stress_y_label = st.sidebar.text_input(
    "Stress Y-axis label",
    value="Shear stress (Pa)",
)

viscosity_color = st.sidebar.color_picker(
    "Viscosity color",
    value="#0000FF",
)

stress_color = st.sidebar.color_picker(
    "Measured stress color",
    value="#FF0000",
)

power_fit_color = st.sidebar.color_picker(
    "Power-law fit color",
    value="#000000",
)

newtonian_fit_color = st.sidebar.color_picker(
    "Newtonian fit color",
    value="#008000",
)

plateau_color = st.sidebar.color_picker(
    "Plateau shading color",
    value="#90EE90",
)

line_width = st.sidebar.number_input(
    "Line width",
    min_value=0.5,
    max_value=10.0,
    value=3.0,
    step=0.5,
)

marker_size = st.sidebar.number_input(
    "Marker size",
    min_value=1.0,
    max_value=20.0,
    value=7.0,
    step=1.0,
)

font_size = st.sidebar.number_input(
    "Base text size",
    min_value=8,
    max_value=30,
    value=15,
    step=1,
)

x_scale = st.sidebar.selectbox(
    "X-axis scale",
    options=["linear", "log"],
    index=0,
)

viscosity_y_scale = st.sidebar.selectbox(
    "Viscosity Y-axis scale",
    options=["linear", "log"],
    index=0,
)

stress_y_scale = st.sidebar.selectbox(
    "Stress Y-axis scale",
    options=["linear", "log"],
    index=0,
)

show_power_fit = st.sidebar.checkbox(
    "Show direct nonlinear power-law fit",
    value=True,
)

show_newtonian_fit = st.sidebar.checkbox(
    "Show Newtonian fit",
    value=False,
)

show_plateau = st.sidebar.checkbox(
    "Show detected viscosity plateau",
    value=True,
)

show_grid = st.sidebar.checkbox(
    "Show grid",
    value=False,
)


# ============================================================
# Display summary
# ============================================================

st.subheader("Analysis summary")

metric_columns = st.columns(5)

metric_columns[0].metric(
    "Flow behavior",
    flow_classification,
)

metric_columns[1].metric(
    "Flow index, n",
    f"{direct_power_fit['n']:.4f}",
)

metric_columns[2].metric(
    "Consistency index, K",
    f"{direct_power_fit['K']:.5g}",
)

metric_columns[3].metric(
    "Power-law R²",
    f"{direct_power_fit['r2']:.5f}",
)

metric_columns[4].metric(
    "Newtonian-fit viscosity",
    f"{newtonian_fit['viscosity']:.5g} Pa·s",
)

st.write(classification_reason)

st.caption(
    "K is the power-law consistency index. Its units are Pa·sⁿ. "
    "K is equal to viscosity only when n = 1."
)


# ============================================================
# Representative viscosity reporting
# ============================================================

representative_rates = [1.0, 10.0, 50.0, 100.0]

representative_rows = []

for rate in representative_rates:
    value = linear_interpolated_value(
        x,
        viscosity_values,
        rate,
    )

    if np.isfinite(value):
        representative_rows.append(
            {
                "Shear rate (s^-1)": rate,
                "Viscosity (Pa.s)": value,
                "Viscosity (mPa.s)": value * 1000.0,
            }
        )

representative_dataframe = pd.DataFrame(
    representative_rows
)

left_summary, right_summary = st.columns(2)

with left_summary:
    st.markdown("#### Power-law parameters")

    power_law_table = pd.DataFrame(
        {
            "Parameter": [
                "Direct nonlinear K",
                "Direct nonlinear n",
                "Direct nonlinear R²",
                "Log-linearized K",
                "Log-linearized n",
                "Log-space R²",
                "Log-fit R² in original units",
            ],
            "Value": [
                direct_power_fit["K"],
                direct_power_fit["n"],
                direct_power_fit["r2"],
                log_power_fit["K"],
                log_power_fit["n"],
                log_power_fit["r2_log"],
                log_power_fit["r2_original"],
            ],
        }
    )

    st.dataframe(
        power_law_table,
        use_container_width=True,
        hide_index=True,
    )

with right_summary:
    st.markdown("#### Representative viscosities")

    if not representative_dataframe.empty:
        st.dataframe(
            representative_dataframe.style.format(
                {
                    "Shear rate (s^-1)": "{:.1f}",
                    "Viscosity (Pa.s)": "{:.5f}",
                    "Viscosity (mPa.s)": "{:.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info(
            "The measured range does not include the standard "
            "reference shear rates."
        )


# ============================================================
# Plateau and trend information
# ============================================================

st.markdown("#### Viscosity trend and plateau analysis")

trend_columns = st.columns(4)

if trend_result is not None:
    trend_columns[0].metric(
        "Trend range",
        (
            f"{trend_result['start_rate']:.3g}–"
            f"{trend_result['end_rate']:.3g} s⁻¹"
        ),
    )

    trend_columns[1].metric(
        "Viscosity change",
        f"{trend_result['relative_change_percent']:.2f}%",
    )

    trend_columns[2].metric(
        "Initial viscosity",
        (
            f"{trend_result['start_viscosity']:.5f} "
            "Pa·s"
        ),
    )

    trend_columns[3].metric(
        "Final viscosity",
        (
            f"{trend_result['end_viscosity']:.5f} "
            "Pa·s"
        ),
    )

if plateau_result is not None:
    st.success(
        "A stable high-shear viscosity plateau was detected from "
        f"{plateau_result['start_rate']:.3g} to "
        f"{plateau_result['end_rate']:.3g} s⁻¹."
    )

    plateau_columns = st.columns(5)

    plateau_columns[0].metric(
        "Plateau mean",
        f"{plateau_result['mean']:.5f} Pa·s",
    )

    plateau_columns[1].metric(
        "Plateau SD",
        f"{plateau_result['sd']:.5f} Pa·s",
    )

    plateau_columns[2].metric(
        "Plateau CV",
        f"{plateau_result['cv_percent']:.2f}%",
    )

    plateau_columns[3].metric(
        "Slope per decade",
        (
            f"{plateau_result['slope_per_decade_percent']:.2f}%"
        ),
    )

    plateau_columns[4].metric(
        "Plateau points",
        plateau_result["number_of_points"],
    )

else:
    st.warning(
        "No stable high-shear viscosity plateau met the selected "
        "CV and slope criteria. For a shear-thinning sample, report "
        "K, n and viscosity at defined shear rates instead of one "
        "overall mean viscosity."
    )


# ============================================================
# Generate plots
# ============================================================

plt.rcParams.update(
    {
        "font.size": font_size,
        "axes.titlesize": font_size + 2,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
    }
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(16, 6.5),
)

figure.suptitle(
    plot_title,
    fontsize=font_size + 5,
    y=1.02,
)

viscosity_axis = axes[0]
stress_axis = axes[1]


# ---------------- Viscosity plot ----------------

viscosity_axis.plot(
    x,
    viscosity_values,
    color=viscosity_color,
    marker="o",
    linewidth=line_width,
    markersize=marker_size,
    label="Measured shear viscosity",
)

if (
    show_plateau
    and plateau_result is not None
):
    viscosity_axis.axvspan(
        plateau_result["start_rate"],
        plateau_result["end_rate"],
        color=plateau_color,
        alpha=0.25,
        label="Detected viscosity plateau",
    )

    viscosity_axis.axhline(
        plateau_result["mean"],
        color=viscosity_color,
        linestyle="--",
        linewidth=max(1.5, line_width * 0.8),
        label=(
            f"Plateau mean = "
            f"{plateau_result['mean']:.5f} Pa·s"
        ),
    )

viscosity_axis.set_title(
    viscosity_title,
)

viscosity_axis.set_xlabel(
    x_label,
)

viscosity_axis.set_ylabel(
    viscosity_y_label,
)

viscosity_axis.set_xscale(
    x_scale,
)

viscosity_axis.set_yscale(
    viscosity_y_scale,
)

viscosity_axis.grid(
    show_grid,
    alpha=0.3,
)

viscosity_axis.legend()


# ---------------- Stress plot ----------------

stress_axis.plot(
    x,
    stress_values,
    color=stress_color,
    marker="o",
    linewidth=line_width,
    markersize=marker_size,
    label="Measured shear stress",
)

smooth_x = np.geomspace(
    np.min(x),
    np.max(x),
    500,
)

if show_power_fit:
    smooth_power_stress = power_law_model(
        smooth_x,
        direct_power_fit["K"],
        direct_power_fit["n"],
    )

    stress_axis.plot(
        smooth_x,
        smooth_power_stress,
        color=power_fit_color,
        linestyle="--",
        linewidth=max(1.5, line_width * 0.8),
        label=(
            "Power law: "
            f"K = {direct_power_fit['K']:.4g}, "
            f"n = {direct_power_fit['n']:.4f}, "
            f"R² = {direct_power_fit['r2']:.4f}"
        ),
    )

if show_newtonian_fit:
    smooth_newtonian_stress = (
        newtonian_fit["viscosity"]
        * smooth_x
    )

    stress_axis.plot(
        smooth_x,
        smooth_newtonian_stress,
        color=newtonian_fit_color,
        linestyle=":",
        linewidth=max(1.5, line_width * 0.8),
        label=(
            "Newtonian fit: "
            f"η = {newtonian_fit['viscosity']:.5f} Pa·s, "
            f"R² = {newtonian_fit['r2']:.4f}"
        ),
    )

stress_axis.set_title(
    stress_title,
)

stress_axis.set_xlabel(
    x_label,
)

stress_axis.set_ylabel(
    stress_y_label,
)

stress_axis.set_xscale(
    x_scale,
)

stress_axis.set_yscale(
    stress_y_scale,
)

stress_axis.grid(
    show_grid,
    alpha=0.3,
)

stress_axis.legend()

figure.tight_layout()


# ============================================================
# Display and download plot
# ============================================================

st.subheader("Viscometry plots")

st.pyplot(
    figure,
    use_container_width=True,
)

plot_buffer = io.BytesIO()

figure.savefig(
    plot_buffer,
    format="png",
    dpi=300,
    bbox_inches="tight",
)

plot_buffer.seek(0)

download_name = safe_file_name(plot_title)

st.download_button(
    label="Download plot as PNG (300 dpi)",
    data=plot_buffer,
    file_name=f"{download_name}.png",
    mime="image/png",
)


# ============================================================
# Residual diagnostics
# ============================================================

with st.expander("Fit diagnostics and residual plot"):
    predicted_direct = power_law_model(
        x,
        direct_power_fit["K"],
        direct_power_fit["n"],
    )

    residuals = stress_values - predicted_direct

    residual_figure, residual_axis = plt.subplots(
        figsize=(9, 4.5)
    )

    residual_axis.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.5,
    )

    residual_axis.scatter(
        x,
        residuals,
        color=stress_color,
        s=marker_size**2,
    )

    residual_axis.set_xscale(x_scale)

    residual_axis.set_xlabel(
        x_label
    )

    residual_axis.set_ylabel(
        "Stress residual (Pa)"
    )

    residual_axis.set_title(
        "Direct power-law fit residuals"
    )

    residual_axis.grid(
        show_grid,
        alpha=0.3,
    )

    residual_figure.tight_layout()

    st.pyplot(
        residual_figure,
        use_container_width=True,
    )

    residual_table = analysis_dataframe.copy()

    residual_table[
        "Power-law predicted stress (Pa)"
    ] = predicted_direct

    residual_table[
        "Power-law residual (Pa)"
    ] = residuals

    residual_table[
        "Power-law relative error (%)"
    ] = (
        residuals
        / stress_values
        * 100.0
    )

    st.dataframe(
        residual_table,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# Data tables and downloads
# ============================================================

with st.expander("Processed data"):
    st.dataframe(
        analysis_dataframe.style.format(
            {
                "Shear rate (s^-1)": "{:.6g}",
                "Viscosity (Pa.s)": "{:.6g}",
                "Shear stress (Pa)": "{:.6g}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

processed_csv = analysis_dataframe.to_csv(
    index=False,
).encode("utf-8")

st.download_button(
    label="Download processed data as CSV",
    data=processed_csv,
    file_name=f"{download_name}_processed_data.csv",
    mime="text/csv",
)


# ============================================================
# Export analysis summary
# ============================================================

summary_rows = [
    {
        "Parameter": "Flow classification",
        "Value": flow_classification,
        "Unit": "",
    },
    {
        "Parameter": "Classification reason",
        "Value": classification_reason,
        "Unit": "",
    },
    {
        "Parameter": "Direct power-law K",
        "Value": direct_power_fit["K"],
        "Unit": "Pa.s^n",
    },
    {
        "Parameter": "Direct power-law n",
        "Value": direct_power_fit["n"],
        "Unit": "",
    },
    {
        "Parameter": "Direct power-law R squared",
        "Value": direct_power_fit["r2"],
        "Unit": "",
    },
    {
        "Parameter": "Log-linearized power-law K",
        "Value": log_power_fit["K"],
        "Unit": "Pa.s^n",
    },
    {
        "Parameter": "Log-linearized power-law n",
        "Value": log_power_fit["n"],
        "Unit": "",
    },
    {
        "Parameter": "Log-space R squared",
        "Value": log_power_fit["r2_log"],
        "Unit": "",
    },
    {
        "Parameter": "Newtonian-fit viscosity",
        "Value": newtonian_fit["viscosity"],
        "Unit": "Pa.s",
    },
    {
        "Parameter": "Newtonian-fit R squared",
        "Value": newtonian_fit["r2"],
        "Unit": "",
    },
]

if trend_result is not None:
    summary_rows.extend(
        [
            {
                "Parameter": "Viscosity trend start rate",
                "Value": trend_result["start_rate"],
                "Unit": "s^-1",
            },
            {
                "Parameter": "Viscosity trend end rate",
                "Value": trend_result["end_rate"],
                "Unit": "s^-1",
            },
            {
                "Parameter": "Viscosity change",
                "Value": trend_result[
                    "relative_change_percent"
                ],
                "Unit": "%",
            },
        ]
    )

if plateau_result is not None:
    summary_rows.extend(
        [
            {
                "Parameter": "Plateau start",
                "Value": plateau_result["start_rate"],
                "Unit": "s^-1",
            },
            {
                "Parameter": "Plateau end",
                "Value": plateau_result["end_rate"],
                "Unit": "s^-1",
            },
            {
                "Parameter": "Plateau mean viscosity",
                "Value": plateau_result["mean"],
                "Unit": "Pa.s",
            },
            {
                "Parameter": "Plateau viscosity SD",
                "Value": plateau_result["sd"],
                "Unit": "Pa.s",
            },
            {
                "Parameter": "Plateau CV",
                "Value": plateau_result["cv_percent"],
                "Unit": "%",
            },
        ]
    )

for row in representative_rows:
    summary_rows.append(
        {
            "Parameter": (
                f"Viscosity at "
                f"{row['Shear rate (s^-1)']:g} s^-1"
            ),
            "Value": row["Viscosity (Pa.s)"],
            "Unit": "Pa.s",
        }
    )

summary_dataframe = pd.DataFrame(summary_rows)

summary_csv = summary_dataframe.to_csv(
    index=False,
).encode("utf-8")

st.download_button(
    label="Download analysis summary as CSV",
    data=summary_csv,
    file_name=f"{download_name}_analysis_summary.csv",
    mime="text/csv",
)
