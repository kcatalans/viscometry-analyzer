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

The application automatically identifies the viscometry table,
extracts shear rate, shear stress, and shear viscosity, and generates
a customizable flow curve.
"""
)


# ============================================================
# EXPECTED COLUMN NAMES
# ============================================================

POINT_COL = "Point Index"
SAMPLE_COL = "Sample Description"
ACTION_COL = "Action Name"

TIME_SEQUENCE_COL = "Time (sequence)(s)"
TIME_ACTION_COL = "Time (action)(s)"
TEMPERATURE_COL = "Temperature(°C)"

SHEAR_STRESS_COL = "Shear stress(Pa)"
SHEAR_VISCOSITY_COL = "Shear viscosity(Pa s)"

NORMAL_FORCE_COL = "Normal force(N)"
FIRST_NORMAL_STRESS_COL = "First normal stress difference(Pa)"
GAP_COL = "Gap(mm)"
TORQUE_COL = "Torque(N m)"

ANGULAR_VELOCITY_COL = "Angular velocity(rad/s)"
STEADY_STATE_COL = "Steady state"
ABSOLUTE_POSITION_COL = "Absolute position(rad)"
POINT_NOTES_COL = "Point Notes"


# ============================================================
# COLUMN-NAME NORMALIZATION
# ============================================================

def normalize_text(text):
    """
    Normalize characters and spacing in column names.
    """

    text = str(text)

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

    text = " ".join(text.split())

    return text.strip()


def canonicalize_column_name(column):
    """
    Convert possible Kinexus column-name variations to consistent names.
    """

    original = normalize_text(column)
    compact = original.lower().replace(" ", "")

    if compact in {
        "pointindex",
        "point",
        "index"
    }:
        return POINT_COL

    if compact == "sampledescription":
        return SAMPLE_COL

    if compact == "actionname":
        return ACTION_COL

    if compact in {
        "time(sequence)(s)",
        "time(sequence)s"
    }:
        return TIME_SEQUENCE_COL

    if compact in {
        "time(action)(s)",
        "time(action)s"
    }:
        return TIME_ACTION_COL

    if compact in {
        "temperature(°c)",
        "temperature(c)"
    }:
        return TEMPERATURE_COL

    if compact in {
        "shearstress(pa)",
        "shearstress"
    }:
        return SHEAR_STRESS_COL

    # Support:
    # Shear rate(s-1)
    # Shear rate(s^-1)
    # Shear rate(1/s)
    # Shear rate(s⁻¹)
    if (
        compact.startswith("shearrate")
        or compact in {"rate(1/s)", "shearrate"}
    ):
        return "Shear rate(s-1)"

    if compact in {
        "shearviscosity(pas)",
        "shearviscosity(pa.s)",
        "shearviscosity(pa*s)",
        "viscosity(pas)",
        "viscosity"
    }:
        return SHEAR_VISCOSITY_COL

    if compact == "normalforce(n)":
        return NORMAL_FORCE_COL

    if compact == "firstnormalstressdifference(pa)":
        return FIRST_NORMAL_STRESS_COL

    if compact in {
        "gap(mm)",
        "gap"
    }:
        return GAP_COL

    if compact in {
        "torque(nm)",
        "torque(n.m)"
    }:
        return TORQUE_COL

    if compact in {
        "angularvelocity(rad/s)",
        "angularvelocity"
    }:
        return ANGULAR_VELOCITY_COL

    if compact in {
        "steadystate",
        "steady-state"
    }:
        return STEADY_STATE_COL

    if compact in {
        "absoluteposition(rad)",
        "absoluteposition"
    }:
        return ABSOLUTE_POSITION_COL

    if compact == "pointnotes":
        return POINT_NOTES_COL

    return original


# Use an ASCII canonical name internally
SHEAR_RATE_COL = "Shear rate(s-1)"


# ============================================================
# CSV READING
# ============================================================

def decode_uploaded_file(uploaded_file):
    """
    Decode an uploaded CSV using common Kinexus/rSpace encodings.
    """

    raw_bytes = uploaded_file.getvalue()

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1",
    ]

    for encoding in encodings:
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(
        "The CSV encoding could not be identified."
    )


def find_viscometry_header(lines):
    """
    Find the table header containing shear rate and shear viscosity.

    This is required because some rSpace exports contain more than
    one table in the same CSV file.
    """

    candidate_indexes = []

    for index, line in enumerate(lines):

        normalized_line = normalize_text(line).lower()

        contains_shear_rate = (
            "shear rate" in normalized_line
        )

        contains_shear_viscosity = (
            "shear viscosity" in normalized_line
        )

        contains_point_index = (
            "point index" in normalized_line
        )

        if (
            contains_shear_rate
            and contains_shear_viscosity
            and contains_point_index
        ):
            candidate_indexes.append(index)

    if not candidate_indexes:
        return None

    # Use the first correct viscometry table.
    # Later repeated headers are removed after import.
    return candidate_indexes[0]


def read_viscometry_csv(uploaded_file):
    """
    Read the correct viscometry table from a Kinexus/rSpace CSV.

    Supports:
    - semicolon separators
    - decimal commas
    - multiple tables in one CSV
    - repeated header rows
    """

    text = decode_uploaded_file(uploaded_file)

    lines = text.splitlines()

    header_index = find_viscometry_header(lines)

    if header_index is None:
        raise ValueError(
            "No table containing both shear rate and shear "
            "viscosity was found in the CSV."
        )

    relevant_text = "\n".join(
        lines[header_index:]
    )

    df = pd.read_csv(
        StringIO(relevant_text),
        sep=";",
        decimal=",",
        dtype=str,
        engine="python"
    )

    df.columns = [
        canonicalize_column_name(column)
        for column in df.columns
    ]

    # Remove completely empty rows
    df = df.dropna(
        how="all"
    )

    # Remove a repeated header if the same table occurs twice
    if POINT_COL in df.columns:

        point_as_text = (
            df[POINT_COL]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        repeated_header_mask = (
            point_as_text == "point index"
        )

        df = df.loc[
            ~repeated_header_mask
        ].copy()

    return df


# ============================================================
# NUMERIC CLEANING
# ============================================================

def convert_to_numeric(series):
    """
    Convert Kinexus/rSpace numerical strings to numeric values.

    Supports decimal comma and scientific notation.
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

    return pd.to_numeric(
        cleaned,
        errors="coerce"
    )


def clean_viscometry_data(df):
    """
    Convert available measurement columns to numeric data and
    retain rows containing valid shear rate and viscosity.
    """

    cleaned = df.copy()

    numeric_columns = [
        POINT_COL,
        TIME_SEQUENCE_COL,
        TIME_ACTION_COL,
        TEMPERATURE_COL,
        SHEAR_STRESS_COL,
        SHEAR_RATE_COL,
        SHEAR_VISCOSITY_COL,
        NORMAL_FORCE_COL,
        FIRST_NORMAL_STRESS_COL,
        GAP_COL,
        TORQUE_COL,
        ANGULAR_VELOCITY_COL,
        STEADY_STATE_COL,
        ABSOLUTE_POSITION_COL,
    ]

    for column in numeric_columns:

        if column in cleaned.columns:

            cleaned[column] = convert_to_numeric(
                cleaned[column]
            )

    required_columns = [
        SHEAR_RATE_COL,
        SHEAR_VISCOSITY_COL,
    ]

    cleaned = cleaned.dropna(
        subset=required_columns
    )

    cleaned = cleaned[
        cleaned[SHEAR_RATE_COL] > 0
    ]

    cleaned = cleaned[
        cleaned[SHEAR_VISCOSITY_COL] > 0
    ]

    cleaned = (
        cleaned
        .sort_values(
            by=SHEAR_RATE_COL,
            ascending=True
        )
        .drop_duplicates(
            subset=[
                SHEAR_RATE_COL,
                SHEAR_VISCOSITY_COL
            ],
            keep="first"
        )
        .reset_index(drop=True)
    )

    return cleaned


# ============================================================
# ANALYSIS FUNCTIONS
# ============================================================

def nearest_value(df, target_shear_rate):
    """
    Return the measurement nearest a selected shear rate.
    """

    index = (
        df[SHEAR_RATE_COL] - target_shear_rate
    ).abs().idxmin()

    row = df.loc[index]

    return {
        "target_shear_rate": float(target_shear_rate),
        "measured_shear_rate": float(
            row[SHEAR_RATE_COL]
        ),
        "viscosity_pa_s": float(
            row[SHEAR_VISCOSITY_COL]
        ),
    }


def calculate_percent_change(first_value, final_value):
    """
    Calculate percent change from the first to final value.
    """

    if first_value == 0:
        return np.nan

    return (
        (final_value - first_value)
        / first_value
        * 100
    )


def calculate_consistency_check(df):
    """
    Compare exported viscosity with shear stress / shear rate.
    """

    if SHEAR_STRESS_COL not in df.columns:
        return None

    valid = df.dropna(
        subset=[
            SHEAR_STRESS_COL,
            SHEAR_RATE_COL,
            SHEAR_VISCOSITY_COL,
        ]
    ).copy()

    valid = valid[
        valid[SHEAR_RATE_COL] > 0
    ]

    if valid.empty:
        return None

    valid["Calculated viscosity (Pa s)"] = (
        valid[SHEAR_STRESS_COL]
        / valid[SHEAR_RATE_COL]
    )

    valid["Relative difference (%)"] = (
        (
            valid["Calculated viscosity (Pa s)"]
            - valid[SHEAR_VISCOSITY_COL]
        ).abs()
        / valid[SHEAR_VISCOSITY_COL]
        * 100
    )

    return valid


def classify_flow_behavior(percent_change):
    """
    Provide a descriptive classification only.

    This is not a constitutive-model fit.
    """

    if np.isnan(percent_change):
        return "Could not determine"

    if percent_change <= -10:
        return "Viscosity decreased across the sweep"

    if percent_change >= 10:
        return "Viscosity increased across the sweep"

    return "Viscosity remained comparatively stable across the sweep"


def create_png(fig):
    """
    Save a Matplotlib figure into a PNG buffer.
    """

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=300,
        bbox_inches="tight"
    )

    buffer.seek(0)

    return buffer


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload Kinexus/rSpace viscometry CSV",
    type=["csv"]
)


if uploaded_file is not None:

    # ========================================================
    # READ AND VALIDATE FILE
    # ========================================================

    try:

        raw_df = read_viscometry_csv(
            uploaded_file
        )

    except Exception as error:

        st.error(
            "The viscometry table could not be read."
        )

        st.code(
            str(error)
        )

        st.stop()


    required_columns = [
        SHEAR_RATE_COL,
        SHEAR_VISCOSITY_COL,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in raw_df.columns
    ]

    if missing_columns:

        st.error(
            "The required viscometry columns were not found."
        )

        st.write(
            "Missing columns:"
        )

        for column in missing_columns:
            st.write(f"- {column}")

        st.write(
            "Columns detected:"
        )

        st.write(
            raw_df.columns.tolist()
        )

        st.stop()


    df_plot = clean_viscometry_data(
        raw_df
    )

    if df_plot.empty:

        st.error(
            "No valid positive shear-rate and viscosity data "
            "were found."
        )

        st.stop()


    st.success(
        "Viscometry data detected successfully."
    )


    # ========================================================
    # SAMPLE INFORMATION
    # ========================================================

    sample_name = Path(
        uploaded_file.name
    ).stem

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

            sample_from_file = sample_values[0]

            if (
                "enter sample description"
                in sample_from_file.lower()
            ):
                sample_from_file = sample_name

        else:
            sample_from_file = sample_name

    else:
        sample_from_file = sample_name


    shear_rate_min = float(
        df_plot[SHEAR_RATE_COL].min()
    )

    shear_rate_max = float(
        df_plot[SHEAR_RATE_COL].max()
    )

    number_of_points = len(
        df_plot
    )


    summary_col1, summary_col2, summary_col3 = st.columns(3)


    with summary_col1:

        st.metric(
            "Sample",
            sample_from_file
        )


    with summary_col2:

        st.metric(
            "Valid data points",
            number_of_points
        )


    with summary_col3:

        st.metric(
            "Shear-rate range",
            f"{shear_rate_min:g}–{shear_rate_max:g} s⁻¹"
        )


    # ========================================================
    # CLEANED DATA PREVIEW
    # ========================================================

    with st.expander(
        "Show cleaned viscometry data"
    ):

        preview_columns = [
            column
            for column in [
                POINT_COL,
                SHEAR_RATE_COL,
                SHEAR_STRESS_COL,
                SHEAR_VISCOSITY_COL,
                TEMPERATURE_COL,
                TORQUE_COL,
                STEADY_STATE_COL,
            ]
            if column in df_plot.columns
        ]

        preview = df_plot[
            preview_columns
        ].copy()

        preview = preview.rename(
            columns={
                SHEAR_RATE_COL: "Shear rate (s⁻¹)",
                SHEAR_STRESS_COL: "Shear stress (Pa)",
                SHEAR_VISCOSITY_COL: "Viscosity (Pa·s)",
                TEMPERATURE_COL: "Temperature (°C)",
                TORQUE_COL: "Torque (N·m)",
            }
        )

        st.dataframe(
            preview,
            use_container_width=True,
            hide_index=True
        )


    # ========================================================
    # VISCOSITY ANALYSIS
    # ========================================================

    st.subheader(
        "Viscometry analysis"
    )


    viscosity_min = float(
        df_plot[SHEAR_VISCOSITY_COL].min()
    )

    viscosity_max = float(
        df_plot[SHEAR_VISCOSITY_COL].max()
    )

    viscosity_mean = float(
        df_plot[SHEAR_VISCOSITY_COL].mean()
    )

    viscosity_sd = float(
        df_plot[SHEAR_VISCOSITY_COL].std()
    )


    first_viscosity = float(
        df_plot.iloc[0][SHEAR_VISCOSITY_COL]
    )

    final_viscosity = float(
        df_plot.iloc[-1][SHEAR_VISCOSITY_COL]
    )


    viscosity_change = calculate_percent_change(
        first_viscosity,
        final_viscosity
    )


    analysis_col1, analysis_col2, analysis_col3, analysis_col4 = (
        st.columns(4)
    )


    with analysis_col1:

        st.metric(
            "Initial viscosity",
            f"{first_viscosity:.5f} Pa·s",
            help=(
                f"Viscosity at the lowest measured shear rate, "
                f"{shear_rate_min:g} s⁻¹."
            )
        )

        st.caption(
            f"{first_viscosity * 1000:.2f} mPa·s"
        )


    with analysis_col2:

        st.metric(
            "Final viscosity",
            f"{final_viscosity:.5f} Pa·s",
            help=(
                f"Viscosity at the highest measured shear rate, "
                f"{shear_rate_max:g} s⁻¹."
            )
        )

        st.caption(
            f"{final_viscosity * 1000:.2f} mPa·s"
        )


    with analysis_col3:

        st.metric(
            "Viscosity change",
            f"{viscosity_change:.1f}%",
            help=(
                "Relative change from the lowest to the highest "
                "measured shear rate."
            )
        )


    with analysis_col4:

        st.metric(
            "Mean viscosity",
            f"{viscosity_mean:.5f} Pa·s"
        )

        st.caption(
            f"Mean ± SD: "
            f"{viscosity_mean:.5f} ± "
            f"{viscosity_sd:.5f} Pa·s"
        )


    flow_description = classify_flow_behavior(
        viscosity_change
    )

    st.info(
        f"**Observed trend:** {flow_description}. "
        f"Viscosity changed from "
        f"{first_viscosity * 1000:.2f} mPa·s at "
        f"{shear_rate_min:g} s⁻¹ to "
        f"{final_viscosity * 1000:.2f} mPa·s at "
        f"{shear_rate_max:g} s⁻¹."
    )


    # ========================================================
    # REFERENCE SHEAR RATES
    # ========================================================

    st.markdown(
        "#### Viscosity at reference shear rates"
    )


    reference_targets = [
        0.1,
        1.0,
        10.0,
        100.0,
    ]

    reference_results = [
        nearest_value(
            df_plot,
            target
        )
        for target in reference_targets
    ]


    reference_columns = st.columns(
        len(reference_results)
    )


    for column, result in zip(
        reference_columns,
        reference_results
    ):

        with column:

            st.metric(
                f"At {result['target_shear_rate']:g} s⁻¹",
                (
                    f"{result['viscosity_pa_s']:.5f} "
                    f"Pa·s"
                )
            )

            st.caption(
                f"{result['viscosity_pa_s'] * 1000:.2f} mPa·s"
            )

            if not np.isclose(
                result["measured_shear_rate"],
                result["target_shear_rate"],
                rtol=1e-6,
                atol=1e-9
            ):

                st.caption(
                    "Nearest measured rate: "
                    f"{result['measured_shear_rate']:g} s⁻¹"
                )


    # ========================================================
    # TEMPERATURE AND QUALITY INFORMATION
    # ========================================================

    with st.expander(
        "Measurement quality and auxiliary data"
    ):

        quality_columns = st.columns(4)


        if TEMPERATURE_COL in df_plot.columns:

            temperature_data = df_plot[
                TEMPERATURE_COL
            ].dropna()

            if not temperature_data.empty:

                temperature_mean = float(
                    temperature_data.mean()
                )

                temperature_sd = float(
                    temperature_data.std()
                )

                temperature_min = float(
                    temperature_data.min()
                )

                temperature_max = float(
                    temperature_data.max()
                )

                with quality_columns[0]:

                    st.metric(
                        "Mean temperature",
                        f"{temperature_mean:.2f} °C"
                    )

                    st.caption(
                        f"{temperature_min:.2f}–"
                        f"{temperature_max:.2f} °C"
                    )

            else:
                temperature_mean = np.nan
                temperature_sd = np.nan

        else:
            temperature_mean = np.nan
            temperature_sd = np.nan


        if GAP_COL in df_plot.columns:

            gap_data = df_plot[
                GAP_COL
            ].dropna()

            if not gap_data.empty:

                gap_mean = float(
                    gap_data.mean()
                )

                with quality_columns[1]:

                    st.metric(
                        "Mean exported gap",
                        f"{gap_mean:.4f} mm"
                    )

                    st.caption(
                        "Displayed exactly as exported by rSpace."
                    )

            else:
                gap_mean = np.nan

        else:
            gap_mean = np.nan


        if STEADY_STATE_COL in df_plot.columns:

            steady_data = df_plot[
                STEADY_STATE_COL
            ].dropna()

            if not steady_data.empty:

                steady_mean = float(
                    steady_data.mean()
                )

                steady_min = float(
                    steady_data.min()
                )

                steady_max = float(
                    steady_data.max()
                )

                with quality_columns[2]:

                    st.metric(
                        "Mean steady-state value",
                        f"{steady_mean:.4f}"
                    )

                    st.caption(
                        f"Range: "
                        f"{steady_min:.4f}–"
                        f"{steady_max:.4f}"
                    )

            else:
                steady_mean = np.nan

        else:
            steady_mean = np.nan


        if TORQUE_COL in df_plot.columns:

            torque_data = df_plot[
                TORQUE_COL
            ].dropna()

            if not torque_data.empty:

                torque_min = float(
                    torque_data.min()
                )

                torque_max = float(
                    torque_data.max()
                )

                with quality_columns[3]:

                    st.metric(
                        "Torque range",
                        (
                            f"{torque_min:.2e}–"
                            f"{torque_max:.2e} N·m"
                        )
                    )


        # ----------------------------------------------------
        # CONSTITUTIVE CONSISTENCY CHECK
        # ----------------------------------------------------

        consistency_df = calculate_consistency_check(
            df_plot
        )

        if consistency_df is not None:

            median_difference = float(
                consistency_df[
                    "Relative difference (%)"
                ].median()
            )

            maximum_difference = float(
                consistency_df[
                    "Relative difference (%)"
                ].max()
            )

            st.markdown(
                "##### Viscosity consistency check"
            )

            st.write(
                "The program recalculated viscosity using "
                "**shear stress ÷ shear rate** and compared that "
                "result with the rSpace viscosity column."
            )

            check_col1, check_col2 = st.columns(2)

            with check_col1:

                st.metric(
                    "Median relative difference",
                    f"{median_difference:.3f}%"
                )

            with check_col2:

                st.metric(
                    "Maximum relative difference",
                    f"{maximum_difference:.3f}%"
                )


    # ========================================================
    # PLOT SETTINGS
    # ========================================================

    st.subheader(
        "Plot settings"
    )


    settings_left, settings_middle, settings_right = st.columns(3)


    # --------------------------------------------------------
    # TEXT SETTINGS
    # --------------------------------------------------------

    with settings_left:

        st.markdown(
            "#### Text"
        )

        plot_title = st.text_input(
            "Plot title",
            "Viscosity Flow Curve"
        )

        x_label = st.text_input(
            "X-axis label",
            "Shear rate (s⁻¹)"
        )

        viscosity_unit = st.selectbox(
            "Viscosity unit",
            [
                "Pa·s",
                "mPa·s",
            ],
            index=0
        )

        if viscosity_unit == "Pa·s":

            y_label_default = "Viscosity (Pa·s)"

        else:

            y_label_default = "Viscosity (mPa·s)"

        y_label = st.text_input(
            "Y-axis label",
            y_label_default
        )

        legend_name = st.text_input(
            "Legend name",
            "Shear viscosity"
        )

        show_title = st.checkbox(
            "Show plot title",
            value=True
        )


    # --------------------------------------------------------
    # AXIS SETTINGS
    # --------------------------------------------------------

    with settings_middle:

        st.markdown(
            "#### Axis scale"
        )

        x_scale = st.selectbox(
            "X-axis scale",
            [
                "Linear",
                "Logarithmic",
            ],
            index=1
        )

        y_scale = st.selectbox(
            "Y-axis scale",
            [
                "Linear",
                "Logarithmic",
            ],
            index=0
        )

        show_grid = st.checkbox(
            "Show grid",
            value=False
        )

        show_markers = st.checkbox(
            "Show data points",
            value=True
        )

        show_legend = st.checkbox(
            "Show legend",
            value=True
        )


    # --------------------------------------------------------
    # CURVE APPEARANCE
    # --------------------------------------------------------

    with settings_right:

        st.markdown(
            "#### Curve appearance"
        )

        curve_color = st.color_picker(
            "Viscosity curve color",
            "#0000FF"
        )

        marker_style = st.selectbox(
            "Marker style",
            [
                "Circle",
                "Square",
                "Triangle",
                "Diamond",
            ],
            index=0
        )

        line_style = st.selectbox(
            "Line style",
            [
                "Solid",
                "Dashed",
                "Dotted",
                "Dash-dot",
            ],
            index=0
        )


    # ========================================================
    # FONT SETTINGS
    # ========================================================

    st.subheader(
        "Font sizes"
    )


    font_col1, font_col2, font_col3, font_col4 = st.columns(4)


    with font_col1:

        title_font_size = st.slider(
            "Title font size",
            min_value=8,
            max_value=30,
            value=15
        )


    with font_col2:

        label_font_size = st.slider(
            "Axis-label font size",
            min_value=8,
            max_value=24,
            value=15
        )


    with font_col3:

        tick_font_size = st.slider(
            "Axis-number font size",
            min_value=6,
            max_value=20,
            value=15
        )


    with font_col4:

        legend_font_size = st.slider(
            "Legend font size",
            min_value=6,
            max_value=20,
            value=15
        )


    # ========================================================
    # ADVANCED SETTINGS
    # ========================================================

    with st.expander(
        "Advanced plot settings"
    ):

        line_width = st.slider(
            "Line width",
            min_value=0.5,
            max_value=5.0,
            value=3.0,
            step=0.5
        )

        marker_size = st.slider(
            "Marker size",
            min_value=2,
            max_value=12,
            value=7
        )

        figure_width = st.slider(
            "Figure width",
            min_value=5.0,
            max_value=12.0,
            value=8.0,
            step=0.5
        )

        figure_height = st.slider(
            "Figure height",
            min_value=4.0,
            max_value=9.0,
            value=5.5,
            step=0.5
        )

        custom_limits = st.checkbox(
            "Set custom axis limits",
            value=False
        )


    # =============================================

    x_values = df_plot[
        SHEAR_RATE_COL
    ].copy()


    if viscosity_unit == "Pa·s":

        y_values = df_plot[
            SHEAR_VISCOSITY_COL
        ].copy()

        conversion_factor = 1.0

    else:

        y_values = (
            df_plot[SHEAR_VISCOSITY_COL]
            * 1000
        )

        conversion_factor = 1000.0


    # ========================================================
    # CUSTOM AXIS LIMITS
    # ========================================================

    if custom_limits:

        default_x_min = float(
            x_values.min()
        )

        default_x_max = float(
            x_values.max()
        )

        default_y_min = float(
            y_values.min()
        )

        default_y_max = float(
            y_values.max()
        )


        limit_col1, limit_col2 = st.columns(2)


        with limit_col1:

            x_min = st.number_input(
                "X minimum",
                value=default_x_min,
                format="%.6f"
            )

            x_max = st.number_input(
                "X maximum",
                value=default_x_max,
                format="%.6f"
            )


        with limit_col2:

            y_min = st.number_input(
                "Y minimum",
                value=default_y_min,
                format="%.6f"
            )

            y_max = st.number_input(
                "Y maximum",
                value=default_y_max,
                format="%.6f"
            )


    # ========================================================
    # VALIDATE AXIS SETTINGS
    # ========================================================

    if x_scale == "Logarithmic":

        if (x_values <= 0).any():

            st.error(
                "The shear-rate data contain zero or negative "
                "values and cannot be plotted logarithmically."
            )

            st.stop()


    if y_scale == "Logarithmic":

        if (y_values <= 0).any():

            st.error(
                "The viscosity data contain zero or negative "
                "values and cannot be plotted logarithmically."
            )

            st.stop()


    # ========================================================
    # CREATE FIGURE
    # ========================================================

    marker_map = {
        "Circle": "o",
        "Square": "s",
        "Triangle": "^",
        "Diamond": "D",
    }


    line_style_map = {
        "Solid": "-",
        "Dashed": "--",
        "Dotted": ":",
        "Dash-dot": "-.",
    }


    if show_markers:

        selected_marker = marker_map[
            marker_style
        ]

    else:

        selected_marker = None


    selected_line_style = line_style_map[
        line_style
    ]


    fig, ax = plt.subplots(
        figsize=(
            figure_width,
            figure_height
        )
    )


    ax.plot(
        x_values,
        y_values,
        color=curve_color,
        marker=selected_marker,
        markersize=marker_size,
        linewidth=line_width,
        linestyle=selected_line_style,
        label=legend_name
    )


    # ========================================================
    # AXIS SCALES
    # ========================================================

    if x_scale == "Linear":

        ax.set_xscale(
            "linear"
        )

    else:

        ax.set_xscale(
            "log"
        )


    if y_scale == "Linear":

        ax.set_yscale(
            "linear"
        )

    else:

        ax.set_yscale(
            "log"
        )


    # ========================================================
    # LABELS AND TITLE
    # ========================================================

    ax.set_xlabel(
        x_label,
        fontsize=label_font_size
    )

    ax.set_ylabel(
        y_label,
        fontsize=label_font_size
    )


    if show_title:

        ax.set_title(
            plot_title,
            fontsize=title_font_size
        )


    ax.tick_params(
        axis="both",
        labelsize=tick_font_size,
        direction="out"
    )


    # ========================================================
    # LEGEND
    # ========================================================

    if show_legend:

        ax.legend(
            frameon=False,
            fontsize=legend_font_size
        )


    # ========================================================
    # GRID
    # ========================================================

    if show_grid:

        ax.grid(
            True,
            which="both",
            alpha=0.25
        )


    # ========================================================
    # CUSTOM LIMITS
    # ========================================================

    if custom_limits:

        limits_valid = True


        if x_max <= x_min:

            st.warning(
                "X maximum must be greater than X minimum."
            )

            limits_valid = False


        if y_max <= y_min:

            st.warning(
                "Y maximum must be greater than Y minimum."
            )

            limits_valid = False


        if (
            x_scale == "Logarithmic"
            and x_min <= 0
        ):

            st.warning(
                "X minimum must be greater than zero for a "
                "logarithmic X-axis."
            )

            limits_valid = False


        if (
            y_scale == "Logarithmic"
            and y_min <= 0
        ):

            st.warning(
                "Y minimum must be greater than zero for a "
                "logarithmic Y-axis."
            )

            limits_valid = False


        if limits_valid:

            ax.set_xlim(
                x_min,
                x_max
            )

            ax.set_ylim(
                y_min,
                y_max
            )


    # ========================================================
    # FIGURE STYLE
    # ========================================================

    ax.spines[
        "top"
    ].set_visible(False)

    ax.spines[
        "right"
    ].set_visible(False)

    fig.tight_layout()


    # ========================================================
    # DISPLAY FIGURE
    # ========================================================

    st.subheader(
        "Viscosity flow curve"
    )

    st.pyplot(
        fig,
        use_container_width=False
    )


    # ========================================================
    # DOWNLOAD FIGURE
    # ========================================================

    png_buffer = create_png(
        fig
    )

    st.download_button(
        label="Download plot as PNG (300 dpi)",
        data=png_buffer,
        file_name="viscosity_flow_curve.png",
        mime="image/png"
    )


    # ========================================================
    # ANALYSIS SUMMARY TABLE
    # ========================================================

    reference_export = pd.DataFrame(
        {
            "Target shear rate (s-1)": [
                result["target_shear_rate"]
                for result in reference_results
            ],

            "Measured shear rate (s-1)": [
                result["measured_shear_rate"]
                for result in reference_results
            ],

            "Viscosity (Pa s)": [
                result["viscosity_pa_s"]
                for result in reference_results
            ],

            "Viscosity (mPa s)": [
                result["viscosity_pa_s"] * 1000
                for result in reference_results
            ],
        }
    )


    st.markdown(
        "#### Analysis summary"
    )

    st.dataframe(
        reference_export.round(5),
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # SUGGESTED REPORTING
    # ========================================================

    st.markdown(
        "#### Suggested reporting"
    )


    result_01 = reference_results[0]
    result_1 = reference_results[1]
    result_10 = reference_results[2]
    result_100 = reference_results[3]


    reporting_text = (
        f"Viscosity was measured over a shear-rate range of "
        f"{shear_rate_min:g}–{shear_rate_max:g} s⁻¹ at a mean "
    )


    if not np.isnan(
        temperature_mean
    ):

        reporting_text += (
            f"temperature of {temperature_mean:.2f} °C. "
        )

    else:

        reporting_text += (
            "measurement temperature. "
        )


    reporting_text += (
        f"The measured viscosity was "
        f"{result_01['viscosity_pa_s']:.5f} Pa·s "
        f"({result_01['viscosity_pa_s'] * 1000:.2f} mPa·s) "
        f"near 0.1 s⁻¹, "
        f"{result_1['viscosity_pa_s']:.5f} Pa·s "
        f"near 1 s⁻¹, "
        f"{result_10['viscosity_pa_s']:.5f} Pa·s "
        f"near 10 s⁻¹, and "
        f"{result_100['viscosity_pa_s']:.5f} Pa·s "
        f"near 100 s⁻¹. "
        f"Across the complete measured range, viscosity changed "
        f"by {viscosity_change:.1f}%."
    )


    st.info(
        reporting_text
    )


    # ========================================================
    # DOWNLOAD CLEANED DATA
    # ========================================================

    cleaned_export_columns = [
        column
        for column in [
            POINT_COL,
            SHEAR_RATE_COL,
            SHEAR_STRESS_COL,
            SHEAR_VISCOSITY_COL,
            TEMPERATURE_COL,
            NORMAL_FORCE_COL,
            FIRST_NORMAL_STRESS_COL,
            GAP_COL,
            TORQUE_COL,
            ANGULAR_VELOCITY_COL,
            STEADY_STATE_COL,
            ABSOLUTE_POSITION_COL,
        ]
        if column in df_plot.columns
    ]


    cleaned_export = df_plot[
        cleaned_export_columns
    ].copy()


    cleaned_export = cleaned_export.rename(
        columns={
            SHEAR_RATE_COL: "Shear rate (s-1)",
            SHEAR_STRESS_COL: "Shear stress (Pa)",
            SHEAR_VISCOSITY_COL: "Shear viscosity (Pa s)",
            TEMPERATURE_COL: "Temperature (deg C)",
            NORMAL_FORCE_COL: "Normal force (N)",
            FIRST_NORMAL_STRESS_COL: (
                "First normal stress difference (Pa)"
            ),
            GAP_COL: "Gap (mm)",
            TORQUE_COL: "Torque (N m)",
            ANGULAR_VELOCITY_COL: (
                "Angular velocity (rad s-1)"
            ),
            ABSOLUTE_POSITION_COL: (
                "Absolute position (rad)"
            ),
        }
    )


    cleaned_csv = (
        cleaned_export
        .to_csv(
            index=False
        )
        .encode("utf-8")
    )


    st.download_button(
        label="Download cleaned viscometry data as CSV",
        data=cleaned_csv,
        file_name="cleaned_viscometry_data.csv",
        mime="text/csv"
    )


    # ========================================================
    # DOWNLOAD ANALYSIS SUMMARY
    # ========================================================

    analysis_summary = pd.DataFrame(
        {
            "Parameter": [
                "Minimum measured shear rate",
                "Maximum measured shear rate",
                "Number of valid points",
                "Viscosity at minimum shear rate",
                "Viscosity at maximum shear rate",
                "Mean viscosity",
                "Viscosity SD across shear rates",
                "Minimum viscosity",
                "Maximum viscosity",
                "Viscosity change",
                "Mean temperature",
            ],

            "Value": [
                shear_rate_min,
                shear_rate_max,
                number_of_points,
                first_viscosity,
                final_viscosity,
                viscosity_mean,
                viscosity_sd,
                viscosity_min,
                viscosity_max,
                viscosity_change,
                temperature_mean,
            ],

            "Unit": [
                "s-1",
                "s-1",
                "points",
                "Pa s",
                "Pa s",
                "Pa s",
                "Pa s",
                "Pa s",
                "Pa s",
                "%",
                "deg C",
            ],
        }
    )


    analysis_csv = (
        analysis_summary
        .to_csv(
            index=False
        )
        .encode("utf-8")
    )


    st.download_button(
        label="Download viscometry analysis as CSV",
        data=analysis_csv,
        file_name="viscometry_analysis.csv",
        mime="text/csv"
    )


    # Free Matplotlib memory
    plt.close(fig)
