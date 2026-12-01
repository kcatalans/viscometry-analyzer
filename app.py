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

st.write(
    "Upload a Kinexus/rSpace viscometry CSV to analyze viscosity, "
    "shear stress, flow behavior, and constant-viscosity ranges."
)


# ============================================================
# COLUMN NAMES
# ============================================================

POINT_COL = "Point Index"
SAMPLE_COL = "Sample Description"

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


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):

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

    text = " ".join(text.split())

    return text.strip()


# ============================================================
# STANDARDIZE COLUMN NAMES
# ============================================================

def canonicalize_column_name(column):

    original = normalize_text(column)

    compact = (
        original
        .lower()
        .replace(" ", "")
    )

    if compact in {
        "pointindex",
        "point",
        "index",
    }:
        return POINT_COL

    if compact == "sampledescription":
        return SAMPLE_COL

    if compact in {
        "time(sequence)(s)",
        "time(sequence)s",
    }:
        return TIME_SEQUENCE_COL

    if compact in {
        "time(action)(s)",
        "time(action)s",
    }:
        return TIME_ACTION_COL

    if compact in {
        "temperature(°c)",
        "temperature(c)",
    }:
        return TEMPERATURE_COL

    if compact.startswith("shearstress"):
        return SHEAR_STRESS_COL

    if compact.startswith("shearrate"):
        return SHEAR_RATE_COL

    if compact.startswith("shearviscosity"):
        return VISCOSITY_COL

    if compact.startswith("normalforce"):
        return NORMAL_FORCE_COL

    if compact.startswith(
        "firstnormalstressdifference"
    ):
        return NORMAL_STRESS_COL

    if compact.startswith("gap"):
        return GAP_COL

    if compact.startswith("torque"):
        return TORQUE_COL

    if compact.startswith(
        "angularvelocity"
    ):
        return ANGULAR_VELOCITY_COL

    if compact in {
        "steadystate",
        "steady-state",
    }:
        return STEADY_STATE_COL

    if compact.startswith(
        "absoluteposition"
    ):
        return POSITION_COL

    return original


# ============================================================
# DECODE CSV
# ============================================================

def decode_uploaded_file(uploaded_file):

    raw_data = uploaded_file.getvalue()

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1",
    ]

    for encoding in encodings:

        try:
            return raw_data.decode(
                encoding
            )

        except UnicodeDecodeError:
            continue

    raise ValueError(
        "The CSV encoding could not be identified."
    )


# ============================================================
# FIND THE CORRECT VISCOMETRY TABLE
# ============================================================

def find_viscometry_header(lines):

    for index, line in enumerate(lines):

        normalized = (
            normalize_text(line)
            .lower()
        )

        required_terms = [
            "point index",
            "shear rate",
            "shear stress",
            "shear viscosity",
        ]

        if all(
            term in normalized
            for term in required_terms
        ):
            return index

    return None


# ============================================================
# READ VISCOMETRY CSV
# ============================================================

def read_viscometry_csv(uploaded_file):

    text = decode_uploaded_file(
        uploaded_file
    )

    lines = text.splitlines()

    header_index = find_viscometry_header(
        lines
    )

    if header_index is None:

        raise ValueError(
            "No table containing shear rate, "
            "shear stress, and shear viscosity "
            "was found."
        )

    table_text = "\n".join(
        lines[header_index:]
    )

    dataframe = pd.read_csv(
        StringIO(table_text),
        sep=";",
        dtype=str,
        engine="python",
    )

    dataframe.columns = [
        canonicalize_column_name(column)
        for column in dataframe.columns
    ]

    dataframe = dataframe.dropna(
        how="all"
    )

    # Remove repeated header rows
    if POINT_COL in dataframe.columns:

        repeated_header = (
            dataframe[POINT_COL]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("point index")
        )

        dataframe = dataframe.loc[
            ~repeated_header
        ].copy()

    return dataframe


# ============================================================
# CONVERT NUMBERS
# ============================================================

def convert_numeric(series):

    cleaned = (
        series
        .astype(str)
        .str.strip()
        .str.replace(
            "\u00a0",
            "",
            regex=False,
        )
        .str.replace(
            ",",
            ".",
            regex=False,
        )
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
        errors="coerce",
    )


# ============================================================
# CLEAN DATA
# ============================================================

def clean_data(dataframe):

    result = dataframe.copy()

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

        if column in result.columns:

            result[column] = convert_numeric(
                result[column]
            )

    result = result.dropna(
        subset=[
            SHEAR_RATE_COL,
            SHEAR_STRESS_COL,
            VISCOSITY_COL,
        ]
    )

    result = result[
        (result[SHEAR_RATE_COL] > 0)
        & (result[SHEAR_STRESS_COL] > 0)
        & (result[VISCOSITY_COL] > 0)
    ]

    # Some rSpace files contain
    # the same table twice.
    result = result.drop_duplicates(
        subset=[
            SHEAR_RATE_COL,
            SHEAR_STRESS_COL,
            VISCOSITY_COL,
        ]
    )

    result = (
        result
        .sort_values(
            SHEAR_RATE_COL
        )
        .reset_index(
            drop=True
        )
    )

    return result


# ============================================================
# LINEAR REGRESSION
# ============================================================

def linear_fit(
    x_values,
    y_values,
):

    x_values = np.asarray(
        x_values,
        dtype=float,
    )

    y_values = np.asarray(
        y_values,
        dtype=float,
    )

    slope, intercept = np.polyfit(
        x_values,
        y_values,
        1,
    )

    predicted = (
        intercept
        + slope * x_values
    )

    residual_sum = np.sum(
        (
            y_values
            - predicted
        ) ** 2
    )

    total_sum = np.sum(
        (
            y_values
            - np.mean(y_values)
        ) ** 2
    )

    if total_sum == 0:

        r_squared = 1.0

    else:

        r_squared = (
            1
            - residual_sum / total_sum
        )

    return (
        slope,
        intercept,
        predicted,
        r_squared,
    )


# ============================================================
# POWER-LAW FIT
# ============================================================

def power_law_fit(dataframe):

    shear_rate = dataframe[
        SHEAR_RATE_COL
    ].to_numpy(
        dtype=float
    )

    shear_stress = dataframe[
        SHEAR_STRESS_COL
    ].to_numpy(
        dtype=float
    )

    log_rate = np.log10(
        shear_rate
    )

    log_stress = np.log10(
        shear_stress
    )

    (
        flow_index,
        log_k,
        _,
        r_squared,
    ) = linear_fit(
        log_rate,
        log_stress,
    )

    consistency_index = (
        10 ** log_k
    )

    predicted_stress = (
        consistency_index
        * shear_rate ** flow_index
    )

    return {
        "K": float(
            consistency_index
        ),
        "n": float(
            flow_index
        ),
        "r2": float(
            r_squared
        ),
        "predicted": predicted_stress,
    }


# ============================================================
# FLOW CLASSIFICATION
# ============================================================

def classify_flow(
    flow_index,
    r_squared,
    tolerance,
    minimum_r_squared,
):

    if (
        r_squared
        < minimum_r_squared
    ):

        return (
            "Inconclusive",
            "The power-law fit does not "
            "meet the selected minimum R².",
        )

    lower_limit = (
        1
        - tolerance
    )

    upper_limit = (
        1
        + tolerance
    )

    if (
        lower_limit
        <= flow_index
        <= upper_limit
    ):

        return (
            "Approximately Newtonian",
            "The flow index is within "
            "the selected interval around n = 1.",
        )

    if flow_index < lower_limit:

        return (
            "Shear-thinning",
            "The flow index is below "
            "the selected Newtonian interval.",
        )

    return (
        "Shear-thickening",
        "The flow index is above "
        "the selected Newtonian interval.",
    )


# ============================================================
# FIND CONSTANT-VISCOSITY RANGE
# ============================================================

def find_constant_viscosity_range(
    dataframe,
    minimum_points,
    maximum_cv,
    maximum_absolute_slope,
):

    shear_rate = dataframe[
        SHEAR_RATE_COL
    ].to_numpy(
        dtype=float
    )

    viscosity = dataframe[
        VISCOSITY_COL
    ].to_numpy(
        dtype=float
    )

    best_result = None

    for start in range(
        len(dataframe)
    ):

        first_end = (
            start
            + minimum_points
            - 1
        )

        for end in range(
            first_end,
            len(dataframe),
        ):

            segment_rate = shear_rate[
                start:end + 1
            ]

            segment_viscosity = viscosity[
                start:end + 1
            ]

            mean_viscosity = float(
                np.mean(
                    segment_viscosity
                )
            )

            sd_viscosity = float(
                np.std(
                    segment_viscosity,
                    ddof=1,
                )
            )

            cv_percent = (
                sd_viscosity
                / mean_viscosity
                * 100
            )

            (
                slope,
                _,
                _,
                r_squared,
            ) = linear_fit(
                np.log10(
                    segment_rate
                ),
                np.log10(
                    segment_viscosity
                ),
            )

            meets_criteria = (
                cv_percent
                <= maximum_cv
                and
                abs(slope)
                <= maximum_absolute_slope
            )

            if not meets_criteria:
                continue

            log_span = float(
                np.log10(
                    segment_rate[-1]
                    / segment_rate[0]
                )
            )

            candidate = {
                "minimum_rate": float(
                    segment_rate[0]
                ),
                "maximum_rate": float(
                    segment_rate[-1]
                ),
                "mean_viscosity": mean_viscosity,
                "sd_viscosity": sd_viscosity,
                "cv_percent": float(
                    cv_percent
                ),
                "log_slope": float(
                    slope
                ),
                "slope_r2": float(
                    r_squared
                ),
                "points": len(
                    segment_viscosity
                ),
                "log_span": log_span,
            }

            if best_result is None:

                best_result = candidate

            elif (
                candidate["log_span"]
                > best_result["log_span"]
            ):

                best_result = candidate

            elif (
                np.isclose(
                    candidate["log_span"],
                    best_result["log_span"],
                )
                and
                candidate["points"]
                > best_result["points"]
            ):

                best_result = candidate

    return best_result


# ============================================================
# REFERENCE VALUES
# ============================================================

def nearest_shear_rate(
    dataframe,
    target_rate,
):

    index = (
        dataframe[
            SHEAR_RATE_COL
        ]
        - target_rate
    ).abs().idxmin()

    row = dataframe.loc[
        index
    ]

    return {
        "target_rate": float(
            target_rate
        ),
        "measured_rate": float(
            row[
                SHEAR_RATE_COL
            ]
        ),
        "viscosity": float(
            row[
                VISCOSITY_COL
            ]
        ),
        "stress": float(
            row[
                SHEAR_STRESS_COL
            ]
        ),
    }


# ============================================================
# PNG EXPORT
# ============================================================

def create_png(figure):

    buffer = BytesIO()

    figure.savefig(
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


# ============================================================
# MAIN APPLICATION
# ============================================================

if uploaded_file is not None:

    try:

        raw_dataframe = (
            read_viscometry_csv(
                uploaded_file
            )
        )

    except Exception as error:

        st.error(
            "The viscometry table "
            "could not be read."
        )

        st.code(
            str(error)
        )

        st.stop()


    # ========================================================
    # VALIDATE COLUMNS
    # ========================================================

    required_columns = [
        SHEAR_RATE_COL,
        SHEAR_STRESS_COL,
        VISCOSITY_COL,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column
        not in raw_dataframe.columns
    ]

    if missing_columns:

        st.error(
            "Required columns are missing:"
        )

        for column in missing_columns:
            st.write(
                f"- {column}"
            )

        st.write(
            "Detected columns:"
        )

        st.write(
            raw_dataframe.columns.tolist()
        )

        st.stop()


    dataframe = clean_data(
        raw_dataframe
    )

    if len(dataframe) < 3:

        st.error(
            "At least three complete positive "
            "data points are required."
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

    if SAMPLE_COL in dataframe.columns:

        sample_values = (
            dataframe[
                SAMPLE_COL
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )

        sample_values = sample_values[
            sample_values != ""
        ].unique()

        if len(sample_values) > 0:

            candidate_name = (
                sample_values[0]
            )

            if (
                "enter sample description"
                not in candidate_name.lower()
            ):

                sample_name = (
                    candidate_name
                )


    minimum_rate = float(
        dataframe[
            SHEAR_RATE_COL
        ].min()
    )

    maximum_rate = float(
        dataframe[
            SHEAR_RATE_COL
        ].max()
    )


    summary_columns = st.columns(
        3
    )


    summary_columns[0].metric(
        "Sample",
        sample_name,
    )


    summary_columns[1].metric(
        "Valid data points",
        len(dataframe),
    )


    summary_columns[2].metric(
        "Shear-rate range",
        (
            f"{minimum_rate:g}–"
            f"{maximum_rate:g} s⁻¹"
        ),
    )


    # ========================================================
    # DATA PREVIEW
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
                VISCOSITY_COL,
                TEMPERATURE_COL,
                TORQUE_COL,
                STEADY_STATE_COL,
            ]
            if column
            in dataframe.columns
        ]

        preview = dataframe[
            preview_columns
        ].copy()

        preview = preview.rename(
            columns={
                SHEAR_RATE_COL:
                    "Shear rate (s⁻¹)",
                SHEAR_STRESS_COL:
                    "Shear stress (Pa)",
                VISCOSITY_COL:
                    "Viscosity (Pa·s)",
                TEMPERATURE_COL:
                    "Temperature (°C)",
                TORQUE_COL:
                    "Torque (N·m)",
            }
        )

        st.dataframe(
            preview,
            use_container_width=True,
            hide_index=True,
        )


    # ========================================================
    # ANALYSIS CRITERIA
    # ========================================================

    st.subheader(
        "Analysis criteria"
    )


    criteria_columns = st.columns(
        4
    )


    newtonian_tolerance = (
        criteria_columns[0]
        .number_input(
            "Newtonian tolerance around n = 1",
            min_value=0.01,
            max_value=0.30,
            value=0.05,
            step=0.01,
        )
    )


    minimum_model_r2 = (
        criteria_columns[1]
        .number_input(
            "Minimum power-law R²",
            min_value=0.50,
            max_value=1.00,
            value=0.95,
            step=0.01,
        )
    )


    maximum_plateau_cv = (
        criteria_columns[2]
        .number_input(
            "Maximum plateau CV (%)",
            min_value=0.5,
            max_value=25.0,
            value=5.0,
            step=0.5,
        )
    )


    maximum_plateau_slope = (
        criteria_columns[3]
        .number_input(
            "Maximum absolute plateau slope",
            min_value=0.01,
            max_value=0.30,
            value=0.05,
            step=0.01,
        )
    )


    minimum_plateau_points = st.slider(
        "Minimum points in "
        "constant-viscosity range",
        min_value=3,
        max_value=min(
            15,
            len(dataframe),
        ),
        value=min(
            5,
            len(dataframe),
        ),
    )


    # ========================================================
    # POWER-LAW MODEL
    # ========================================================

    model = power_law_fit(
        dataframe
    )


    (
        classification,
        explanation,
    ) = classify_flow(
        model["n"],
        model["r2"],
        newtonian_tolerance,
        minimum_model_r2,
    )


    plateau = (
        find_constant_viscosity_range(
            dataframe,
            minimum_plateau_points,
            maximum_plateau_cv,
            maximum_plateau_slope,
        )
    )


    # ========================================================
    # FLOW BEHAVIOR RESULTS
    # ========================================================

    st.subheader(
        "Flow-behavior analysis"
    )


    result_columns = st.columns(
        4
    )


    result_columns[0].metric(
        "Classification",
        classification,
    )


    result_columns[1].metric(
        "Flow index, n",
        f"{model['n']:.4f}",
    )


    result_columns[2].metric(
        "Consistency index, K",
        f"{model['K']:.5f}",
    )


    result_columns[2].caption(
        "Unit: Pa·sⁿ"
    )


    result_columns[3].metric(
        "Power-law R²",
        f"{model['r2']:.4f}",
    )


    st.info(
        f"**Power-law fit:** "
        f"τ = {model['K']:.5f} × "
        f"γ̇^{model['n']:.4f}. "
        f"**Interpretation:** "
        f"{explanation}"
    )


    st.caption(
        f"The classification applies only "
        f"to the measured "
        f"{minimum_rate:g}–"
        f"{maximum_rate:g} s⁻¹ range."
    )


    # ========================================================
    # CONSTANT-VISCOSITY RANGE
    # ========================================================

    st.markdown(
        "#### Approximately constant-viscosity range"
    )


    if plateau is not None:

        plateau_columns = st.columns(
            4
        )


        plateau_columns[0].metric(
            "Detected range",
            (
                f"{plateau['minimum_rate']:g}–"
                f"{plateau['maximum_rate']:g} s⁻¹"
            ),
        )


        plateau_columns[1].metric(
            "Mean viscosity",
            (
                f"{plateau['mean_viscosity']:.5f} "
                f"Pa·s"
            ),
        )


        plateau_columns[1].caption(
            (
                f"{plateau['mean_viscosity'] * 1000:.2f} "
                f"mPa·s"
            )
        )


        plateau_columns[2].metric(
            "Viscosity SD",
            (
                f"{plateau['sd_viscosity']:.5f} "
                f"Pa·s"
            ),
        )


        plateau_columns[2].caption(
            (
                f"CV = "
                f"{plateau['cv_percent']:.2f}%"
            )
        )


        plateau_columns[3].metric(
            "Points in range",
            plateau["points"],
        )


        plateau_columns[3].caption(
            (
                f"Log-log slope = "
                f"{plateau['log_slope']:.4f}"
            )
        )


        st.success(
            f"Recommended constant-viscosity "
            f"result: "
            f"**{plateau['mean_viscosity']:.5f} ± "
            f"{plateau['sd_viscosity']:.5f} Pa·s** "
            f"over "
            f"**{plateau['minimum_rate']:g}–"
            f"{plateau['maximum_rate']:g} s⁻¹**."
        )


    else:

        st.warning(
            "No contiguous range met all "
            "selected criteria. "
            "Report viscosity at defined "
            "shear rates instead."
        )


    # ========================================================
    # REFERENCE SHEAR RATES
    # ========================================================

    st.markdown(
        "#### Viscosity at reference shear rates"
    )


    reference_results = [
        nearest_shear_rate(
            dataframe,
            target,
        )
        for target in [
            0.1,
            1.0,
            10.0,
            100.0,
        ]
    ]


    reference_columns = st.columns(
        4
    )


    for index, result in enumerate(
        reference_results
    ):

        reference_columns[index].metric(
            (
                f"At "
                f"{result['target_rate']:g} s⁻¹"
            ),
            (
                f"{result['viscosity']:.5f} "
                f"Pa·s"
            ),
        )


        reference_columns[index].caption(
            (
                f"{result['viscosity'] * 1000:.2f} "
                f"mPa·s"
            )
        )


        reference_columns[index].caption(
            (
                f"Measured at "
                f"{result['measured_rate']:g} s⁻¹"
            )
        )


    # ========================================================
    # FULL-RANGE CHANGE
    # ========================================================

    first_viscosity = float(
        dataframe.iloc[
            0
        ][VISCOSITY_COL]
    )


    last_viscosity = float(
        dataframe.iloc[
            -1
        ][VISCOSITY_COL]
    )


    viscosity_change = (
        (
            last_viscosity
            - first_viscosity
        )
        / first_viscosity
        * 100
    )


    change_columns = st.columns(
        3
    )


    change_columns[0].metric(
        "Viscosity at lowest rate",
        f"{first_viscosity:.5f} Pa·s",
    )


    change_columns[1].metric(
        "Viscosity at highest rate",
        f"{last_viscosity:.5f} Pa·s",
    )


    change_columns[2].metric(
        "Full-range change",
        f"{viscosity_change:.1f}%",
    )


    # ========================================================
    # MEASUREMENT CONDITIONS
    # ========================================================

    with st.expander(
        "Measurement conditions and data checks"
    ):

        condition_columns = st.columns(
            4
        )


        temperature_mean = np.nan


        if TEMPERATURE_COL in dataframe.columns:

            temperature = dataframe[
                TEMPERATURE_COL
            ].dropna()

            if not temperature.empty:

                temperature_mean = float(
                    temperature.mean()
                )

                temperature_sd = float(
                    temperature.std()
                )

                condition_columns[0].metric(
                    "Mean temperature",
                    f"{temperature_mean:.2f} °C",
                )

                condition_columns[0].caption(
                    f"SD = {temperature_sd:.3f} °C"
                )


        if GAP_COL in dataframe.columns:

            gap = dataframe[
                GAP_COL
            ].dropna()

            if not gap.empty:

                condition_columns[1].metric(
                    "Exported mean gap",
                    f"{gap.mean():.4f} mm",
                )


        if TORQUE_COL in dataframe.columns:

            torque = dataframe[
                TORQUE_COL
            ].dropna()

            if not torque.empty:

                condition_columns[2].metric(
                    "Torque range",
                    (
                        f"{torque.min():.2e}–"
                        f"{torque.max():.2e} N·m"
                    ),
                )


        if STEADY_STATE_COL in dataframe.columns:

            steady_state = dataframe[
                STEADY_STATE_COL
            ].dropna()

            if not steady_state.empty:

                condition_columns[3].metric(
                    "Mean steady-state value",
                    f"{steady_state.mean():.4f}",
                )


        calculated_viscosity = (
            dataframe[
                SHEAR_STRESS_COL
            ]
            /
            dataframe[
                SHEAR_RATE_COL
            ]
        )


        relative_difference = (
            (
                calculated_viscosity
                -
                dataframe[
                    VISCOSITY_COL
                ]
            ).abs()
            /
            dataframe[
                VISCOSITY_COL
            ]
            * 100
        )


        st.markdown(
            "##### Viscosity consistency check"
        )


        consistency_columns = st.columns(
            2
        )


        consistency_columns[0].metric(
            "Median relative difference",
            (
                f"{relative_difference.median():.4f}%"
            ),
        )


        consistency_columns[1].metric(
            "Maximum relative difference",
            (
                f"{relative_difference.max():.4f}%"
            ),
        )


    # ========================================================
    # PLOT SETTINGS
    # ========================================================

    st.subheader(
        "Plot settings"
    )


    setting_columns = st.columns(
        3
    )


    # Text settings

    setting_columns[0].markdown(
        "#### Text"
    )


    overall_title = (
        setting_columns[0]
        .text_input(
            "Figure title",
            "Viscometry Analysis",
        )
    )


    viscosity_title = (
        setting_columns[0]
        .text_input(
            "Viscosity-plot title",
            "Viscosity Flow Curve",
        )
    )


    stress_title = (
        setting_columns[0]
        .text_input(
            "Stress-plot title",
            "Shear Stress Flow Curve",
        )
    )


    show_titles = (
        setting_columns[0]
        .checkbox(
            "Show plot titles",
            value=True,
        )
    )


    # Axis settings

    setting_columns[1].markdown(
        "#### Axis scales"
    )


    viscosity_x_scale = (
        setting_columns[1]
        .selectbox(
            "Viscosity X scale",
            [
                "Linear",
                "Logarithmic",
            ],
            index=1,
        )
    )


    viscosity_y_scale = (
        setting_columns[1]
        .selectbox(
            "Viscosity Y scale",
            [
                "Linear",
                "Logarithmic",
            ],
            index=0,
        )
    )


    stress_x_scale = (
        setting_columns[1]
        .selectbox(
            "Stress X scale",
            [
                "Linear",
                "Logarithmic",
            ],
            index=1,
        )
    )


    stress_y_scale = (
        setting_columns[1]
        .selectbox(
            "Stress Y scale",
            [
                "Linear",
                "Logarithmic",
            ],
            index=1,
        )
    )


    show_grid = (
        setting_columns[1]
        .checkbox(
            "Show grid",
            value=False,
        )
    )


    # Appearance settings

    setting_columns[2].markdown(
        "#### Curves"
    )


    viscosity_color = (
        setting_columns[2]
        .color_picker(
            "Viscosity color",
            "#0000FF",
        )
    )


    stress_color = (
        setting_columns[2]
        .color_picker(
            "Shear-stress color",
            "#FF0000",
        )
    )


    fit_color = (
        setting_columns[2]
        .color_picker(
            "Power-law fit color",
            "#000000",
        )
    )


    plateau_color = (
        setting_columns[2]
        .color_picker(
            "Constant-viscosity range color",
            "#90EE90",
        )
    )


    show_markers = (
        setting_columns[2]
        .checkbox(
            "Show data points",
            value=True,
        )
    )


    show_fit = (
        setting_columns[2]
        .checkbox(
            "Show power-law fit",
            value=True,
        )
    )


    show_plateau = (
        setting_columns[2]
        .checkbox(
            "Highlight constant-viscosity range",
            value=True,
        )
    )


    # ========================================================
    # STYLE SETTINGS
    # ========================================================

    st.subheader(
        "Style settings"
    )


    style_columns = st.columns(
        4
    )


    title_font_size = (
        style_columns[0]
        .slider(
            "Title font size",
            8,
            30,
            15,
        )
    )


    label_font_size = (
        style_columns[1]
        .slider(
            "Axis-label font size",
            8,
            24,
            15,
        )
    )


    tick_font_size = (
        style_columns[2]
        .slider(
            "Axis-number font size",
            6,
            20,
            15,
        )
    )


    legend_font_size = (
        style_columns[3]
        .slider(
            "Legend font size",
            6,
            20,
            15,
        )
    )


    appearance_columns = st.columns(
        2
    )


    line_width = (
        appearance_columns[0]
        .slider(
            "Line width",
            0.5,
            5.0,
            3.0,
            0.5,
        )
    )


    marker_size = (
        appearance_columns[1]
        .slider(
            "Marker size",
            2,
            12,
            7,
        )
    )


    # ========================================================
    # PLOT DATA
    # ========================================================

    shear_rate = dataframe[
        SHEAR_RATE_COL
    ].to_numpy(
        dtype=float
    )


    viscosity = dataframe[
        VISCOSITY_COL
    ].to_numpy(
        dtype=float
    )


    shear_stress = dataframe[
        SHEAR_STRESS_COL
    ].to_numpy(
        dtype=float
    )


    if show_markers:

        marker = "o"

    else:

        marker = None


    # ========================================================
    # CREATE FIGURE
    # ========================================================

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            14,
            5.5,
        ),
    )


    viscosity_axis = axes[0]
    stress_axis = axes[1]


    # ========================================================
    # VISCOSITY CURVE
    # ========================================================

    viscosity_axis.plot(
        shear_rate,
        viscosity,
        color=viscosity_color,
        marker=marker,
        markersize=marker_size,
        linewidth=line_width,
        label="Shear viscosity",
    )


    if (
        show_plateau
        and
        plateau is not None
    ):

        viscosity_axis.axvspan(
            plateau[
                "minimum_rate"
            ],
            plateau[
                "maximum_rate"
            ],
            color=plateau_color,
            alpha=0.25,
            label=(
                "Constant-viscosity range"
            ),
        )


        viscosity_axis.axhline(
            plateau[
                "mean_viscosity"
            ],
            color=viscosity_color,
            linestyle="--",
            linewidth=2,
            label=(
                f"Mean = "
                f"{plateau['mean_viscosity']:.5f} "
                f"Pa·s"
            ),
        )


    if (
        viscosity_x_scale
        == "Logarithmic"
    ):

        viscosity_axis.set_xscale(
            "log"
        )

    else:

        viscosity_axis.set_xscale(
            "linear"
        )


    if (
        viscosity_y_scale
        == "Logarithmic"
    ):

        viscosity_axis.set_yscale(
            "log"
        )

    else:

        viscosity_axis.set_yscale(
            "linear"
        )


    viscosity_axis.set_xlabel(
        "Shear rate (s⁻¹)",
        fontsize=label_font_size,
    )


    viscosity_axis.set_ylabel(
        "Shear viscosity (Pa·s)",
        fontsize=label_font_size,
    )


    if show_titles:

        viscosity_axis.set_title(
            viscosity_title,
            fontsize=title_font_size,
        )


    # ========================================================
    # SHEAR-STRESS CURVE
    # ========================================================

    stress_axis.plot(
        shear_rate,
        shear_stress,
        color=stress_color,
        marker=marker,
        markersize=marker_size,
        linewidth=line_width,
        label="Measured shear stress",
    )


    if show_fit:

        stress_axis.plot(
            shear_rate,
            model[
                "predicted"
            ],
            color=fit_color,
            linestyle="--",
            linewidth=2,
            label=(
                f"Power law: "
                f"n = {model['n']:.3f}, "
                f"R² = {model['r2']:.4f}"
            ),
        )


    if (
        stress_x_scale
        == "Logarithmic"
    ):

        stress_axis.set_xscale(
            "log"
        )

    else:

        stress_axis.set_xscale(
            "linear"
        )


    if (
        stress_y_scale
        == "Logarithmic"
    ):

        stress_axis.set_yscale(
            "log"
        )

    else:

        stress_axis.set_yscale(
            "linear"
        )


    stress_axis.set_xlabel(
        "Shear rate (s⁻¹)",
        fontsize=label_font_size,
    )


    stress_axis.set_ylabel(
        "Shear stress (Pa)",
        fontsize=label_font_size,
    )


    if show_titles:

        stress_axis.set_title(
            stress_title,
            fontsize=title_font_size,
        )


    # ========================================================
    # COMMON FIGURE STYLE
    # ========================================================

    for axis in axes:

        axis.tick_params(
            axis="both",
            labelsize=tick_font_size,
            direction="out",
        )


        axis.legend(
            frameon=False,
            fontsize=legend_font_size,
        )


        axis.spines[
            "top"
        ].set_visible(
            False
        )


        axis.spines[
            "right"
        ].set_visible(
            False
        )


        if show_grid:

            axis.grid(
                True,
                which="both",
                alpha=0.25,
            )


    if (
        show_titles
        and
        overall_title.strip()
    ):

        figure.suptitle(
            overall_title,
            fontsize=title_font_size,
            y=1.02,
        )


    figure.tight_layout()


    # ========================================================
    # DISPLAY FIGURE
    # ========================================================

    st.subheader(
        "Viscometry plots"
    )


    st.pyplot(
        figure,
        use_container_width=True,
    )


    # ========================================================
    # DOWNLOAD FIGURE
    # ========================================================

    png_data = create_png(
        figure
    )


    st.download_button(
        label=(
            "Download plot as PNG (300 dpi)"
        ),
        data=png_data,
        file_name=(
            "viscometry_analysis.png"
        ),
        mime="image/png",
    )


    # ========================================================
    # SUGGESTED REPORTING
    # ========================================================

    st.subheader(
        "Suggested reporting"
    )


    reporting_text = (
        f"Viscometry was performed over "
        f"{minimum_rate:g}–"
        f"{maximum_rate:g} s⁻¹. "
        f"The power-law model gave "
        f"K = {model['K']:.5f} Pa·sⁿ, "
        f"n = {model['n']:.4f}, and "
        f"R² = {model['r2']:.4f}. "
        f"Using a Newtonian tolerance of "
        f"±{newtonian_tolerance:.2f}, "
        f"the observed behavior was "
        f"classified as "
        f"{classification.lower()}."
    )


    if plateau is not None:

        reporting_text += (
            f" An approximately "
            f"constant-viscosity range was "
            f"identified from "
            f"{plateau['minimum_rate']:g} "
            f"to "
            f"{plateau['maximum_rate']:g} s⁻¹, "
            f"with a mean viscosity of "
            f"{plateau['mean_viscosity']:.5f} ± "
            f"{plateau['sd_viscosity']:.5f} Pa·s "
            f"(CV = "
            f"{plateau['cv_percent']:.2f}%)."
        )


    reporting_text += (
        f" Across the complete range, "
        f"viscosity changed from "
        f"{first_viscosity:.5f} Pa·s at "
        f"{minimum_rate:g} s⁻¹ "
        f"to "
        f"{last_viscosity:.5f} Pa·s at "
        f"{maximum_rate:g} s⁻¹."
    )


    st.info(
        reporting_text
    )


    # ========================================================
    # ANALYSIS CSV
    # ========================================================

    summary_rows = [
        [
            "Minimum shear rate",
            minimum_rate,
            "s-1",
        ],
        [
            "Maximum shear rate",
            maximum_rate,
            "s-1",
        ],
        [
            "Consistency index K",
            model["K"],
            "Pa s^n",
        ],
        [
            "Flow index n",
            model["n"],
            "-",
        ],
        [
            "Power-law R squared",
            model["r2"],
            "-",
        ],
        [
            "Classification",
            classification,
            "",
        ],
        [
            "Viscosity at minimum rate",
            first_viscosity,
            "Pa s",
        ],
        [
            "Viscosity at maximum rate",
            last_viscosity,
            "Pa s",
        ],
        [
            "Full-range viscosity change",
            viscosity_change,
            "%",
        ],
    ]


    if plateau is not None:

        summary_rows.extend(
            [
                [
                    "Constant-viscosity minimum rate",
                    plateau[
                        "minimum_rate"
                    ],
                    "s-1",
                ],
                [
                    "Constant-viscosity maximum rate",
                    plateau[
                        "maximum_rate"
                    ],
                    "s-1",
                ],
                [
                    "Constant-viscosity mean",
                    plateau[
                        "mean_viscosity"
                    ],
                    "Pa s",
                ],
                [
                    "Constant-viscosity SD",
                    plateau[
                        "sd_viscosity"
                    ],
                    "Pa s",
                ],
                [
                    "Constant-viscosity CV",
                    plateau[
                        "cv_percent"
                    ],
                    "%",
                ],
            ]
        )


    summary_dataframe = pd.DataFrame(
        summary_rows,
        columns=[
            "Parameter",
            "Value",
            "Unit",
        ],
    )


    summary_csv = (
        summary_dataframe
        .to_csv(
            index=False
        )
        .encode(
            "utf-8"
        )
    )


    st.download_button(
        label=(
            "Download analysis summary as CSV"
        ),
        data=summary_csv,
        file_name=(
            "viscometry_analysis_summary.csv"
        ),
        mime="text/csv",
    )


    # ========================================================
    # CLEANED DATA CSV
    # ========================================================

    export_dataframe = (
        dataframe.copy()
    )


    export_dataframe[
        "Power-law fitted shear stress(Pa)"
    ] = model[
        "predicted"
    ]


    export_dataframe[
        "Calculated viscosity from stress/rate(Pa s)"
    ] = (
        export_dataframe[
            SHEAR_STRESS_COL
        ]
        /
        export_dataframe[
            SHEAR_RATE_COL
        ]
    )


    export_dataframe[
        "Inside constant-viscosity range"
    ] = False


    if plateau is not None:

        plateau_mask = (
            export_dataframe[
                SHEAR_RATE_COL
            ].between(
                plateau[
                    "minimum_rate"
                ],
                plateau[
                    "maximum_rate"
                ],
            )
        )


        export_dataframe.loc[
            plateau_mask,
            "Inside constant-viscosity range",
        ] = True


    cleaned_csv = (
        export_dataframe
        .to_csv(
            index=False
        )
        .encode(
            "utf-8"
        )
    )


    st.download_button(
        label=(
            "Download cleaned data with fitted values"
        ),
        data=cleaned_csv,
        file_name=(
            "cleaned_viscometry_with_fit.csv"
        ),
        mime="text/csv",
    )


    plt.close(
        figure
    )
