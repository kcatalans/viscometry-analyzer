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

    The lowest 10% of shear-rate points are excluded
