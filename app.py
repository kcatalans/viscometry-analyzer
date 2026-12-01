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
    layout="wide"
)

st.title("Viscometry Analyzer")

st.write(
    "Upload a Kinexus/rSpace viscometry CSV to analyze viscosity, "
    "shear stress, flow behavior, and approximately "
    "constant-viscosity ranges."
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
        "·": " "
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return " ".join(
        text.split()
    ).strip()


# ============================================================
# STANDARDIZE RSPACE COLUMN NAMES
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
        "index"
    }:
        return POINT_COL

    if compact == "sampledescription":
        return SAMPLE_COL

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

    if compact.startswith(
        "shearstress"
    ):
        return SHEAR_STRESS_COL

    if compact.startswith(
        "shearrate"
    ):
        return SHEAR_RATE_COL

    if (
        compact.startswith("shearviscosity")
        or
        compact.startswith("viscosity")
    ):
        return VISCOSITY_COL

    if compact.startswith(
        "normalforce"
    ):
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
        "steady-state"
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

    raw = uploaded_file.getvalue()

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1"
    ]

    for encoding in encodings:

        try:
            return raw.decode(
                encoding
            )

        except UnicodeDecodeError:
            pass

    raise ValueError(
        "The CSV encoding could not be identified."
    )


# ============================================================
# FIND VISCOMETRY TABLE
# ============================================================

def find_viscometry_header(lines):

    for i, line in enumerate(lines):

        normalized = (
            normalize_text(line)
            .lower()
        )

        required_terms = [
            "point index",
            "shear rate",
            "shear stress",
            "shear viscosity"
        ]

        if all(
            term in normalized
            for term in required_terms
        ):
            return i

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

    df = pd.read_csv(
        StringIO(table_text),
        sep=";",
        dtype=str,
        engine="python"
    )

    df.columns = [
        canonicalize_column_name(column)
        for column in df.columns
    ]

    df = df.dropna(
        how="all"
    )

    # Remove repeated header rows
    if POINT_COL in df.columns:

        repeated_header = (
            df[POINT_COL]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("point index")
        )

        df = df.loc[
            ~repeated_header
        ].copy()

    return df


# ============================================================
# CONVERT NUMERIC DATA
# ============================================================

def convert_numeric(series):

    cleaned = (
        series
        .astype(str)
        .str.strip()
        .str.replace(
            "\u00a0",
            "",
            regex=False
        )
        .str.replace(
            ",",
            ".",
            regex=False
        )
        .replace(
            {
                "": np.nan,
                "nan": np.nan,
                "None": np.nan
            }
        )
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce"
    )


# ============================================================
# CLEAN DATA
# ============================================================

def clean_data(df):

    result = df.copy()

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
        POSITION_COL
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
            VISCOSITY_COL
        ]
    )

    result = result[
        (
            result[SHEAR_RATE_COL] > 0
        )
        &
        (
            result[SHEAR_STRESS_COL] > 0
        )
        &
        (
            result[VISCOSITY_COL] > 0
        )
    ]

    # Remove duplicate table if rSpace exported
    # the same measurement twice
    result = result.drop_duplicates(
        subset=[
            SHEAR_RATE_COL,
            SHEAR_STRESS_COL,
            VISCOSITY_COL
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

def linear_fit(x, y):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    slope, intercept = np.polyfit(
        x,
        y,
        1
    )

    predicted = (
        intercept
        + slope * x
    )

    ss_res = np.sum(
        (
            y
            - predicted
        ) ** 2
    )

    ss_tot = np.sum(
        (
            y
            - np.mean(y)
        ) ** 2
    )

    if ss_tot == 0:

        r_squared = 1.0

    else:

        r_squared = (
            1
            - ss_res / ss_tot
        )

    return (
        slope,
        intercept,
        predicted,
        r_squared
    )


# ============================================================
# POWER-LAW MODEL
# ============================================================

def power_law_fit(df):

    rate = df[
        SHEAR_RATE_COL
    ].to_numpy(
        dtype=float
    )

    stress = df[
        SHEAR_STRESS_COL
    ].to_numpy(
        dtype=float
    )

    log_rate = np.log10(
        rate
    )

    log_stress = np.log10(
        stress
    )

    (
        n,
        log_k,
        _,
        r_squared
    ) = linear_fit(
        log_rate,
        log_stress
    )

    K = 10 ** log_k

    predicted_stress = (
        K
        * rate ** n
    )

    return {

        "K": float(K),

        "n": float(n),

        "r2": float(
            r_squared
        ),

        "predicted": predicted_stress
    }


# ============================================================
# FLOW CLASSIFICATION
# ============================================================

def classify_flow(
    n,
    r_squared,
    tolerance,
    minimum_r_squared
):

    if (
        r_squared
        < minimum_r_squared
    ):

        return (
            "Inconclusive",
            "The power-law fit does not "
            "meet the selected minimum R²."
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
        <= n
        <= upper_limit
    ):

        return (
            "Approximately Newtonian",
            "The flow index is within "
            "the selected interval around n = 1."
        )

    elif n < lower_limit:

        return (
            "Shear-thinning",
            "The flow index is below the "
            "selected Newtonian interval."
        )

    else:

        return (
            "Shear-thickening",
            "The flow index is above the "
            "selected Newtonian interval."
        )


# ============================================================
# FIND CONSTANT-VISCOSITY RANGE
# ============================================================

def find_plateau(
    df,
    minimum_points,
    maximum_cv,
    maximum_absolute_slope
):

    rate = df[
        SHEAR_RATE_COL
    ].to_numpy(
        dtype=float
    )

    viscosity = df[
        VISCOSITY_COL
    ].to_numpy(
        dtype=float
    )

    best = None

    number_of_rows = len(
        df
    )

    for start in range(
        number_of_rows
    ):

        first_possible_end = (
            start
            + minimum_points
            - 1
        )

        for end in range(
            first_possible_end,
            number_of_rows
        ):

            segment_rate = rate[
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
                    ddof=1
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
                r_squared
            ) = linear_fit(

                np.log10(
                    segment_rate
                ),

                np.log10(
                    segment_viscosity
                )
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

                "start": start,

                "end": end,

                "min_rate": float(
                    segment_rate[0]
                ),

                "max_rate": float(
                    segment_rate[-1]
                ),

                "mean": mean_viscosity,

                "sd": sd_viscosity,

                "cv": float(
                    cv_percent
                ),

                "slope": float(
                    slope
                ),

                "r2": float(
                    r_squared
                ),

                "points": len(
                    segment_viscosity
                ),

                "span": log_span
            }

            if best is None:

                best = candidate

            elif (
                candidate["span"]
                > best["span"]
            ):

                best = candidate

            elif (
                np.isclose(
                    candidate["span"],
                    best["span"]
                )
                and
                candidate["points"]
                > best["points"]
            ):

                best = candidate

    return best


# ============================================================
# REFERENCE SHEAR RATE
# ============================================================

def nearest_value(
    df,
    target
):

    index = (
        df[SHEAR_RATE_COL]
        - target
    ).abs().idxmin()

    row = df.loc[
        index
    ]

    return {

        "target": target,

        "rate": float(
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
        )
    }


# ============================================================
# PNG EXPORT
# ============================================================

def create_png(
    figure
):

    buffer = BytesIO()

    figure.savefig(

        buffer,

        format="png",

        dpi=300,

        bbox_inches="tight"
    )

    buffer.seek(
        0
    )

    return buffer


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(

    "Upload Kinexus/rSpace viscometry CSV",

    type=[
        "csv"
    ]
)


if uploaded_file is not None:

    # ========================================================
    # IMPORT CSV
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


    # ========================================================
    # CHECK REQUIRED COLUMNS
    # ========================================================

    required_columns = [

        SHEAR_RATE_COL,

        SHEAR_STRESS_COL,

        VISCOSITY_COL
    ]

    missing_columns = [

        column

        for column
        in required_columns

        if column
        not in raw_df.columns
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
            raw_df.columns.tolist()
        )

        st.stop()


    # ========================================================
    # CLEAN DATA
    # ========================================================

    df = clean_data(
        raw_df
    )

    if len(df) < 3:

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

    if SAMPLE_COL in df.columns:

        sample_values = (

            df[SAMPLE_COL]

            .dropna()

            .astype(str)

            .str.strip()
        )

        sample_values = sample_values[
            sample_values != ""
        ].unique()

        if len(
            sample_values
        ) > 0:

            candidate = sample_values[
                0
            ]

            if (
                "enter sample description"
                not in candidate.lower()
            ):

                sample_name = candidate


    # ========================================================
    # MEASUREMENT RANGE
    # ========================================================

    rate_min = float(
        df[
            SHEAR_RATE_COL
        ].min()
    )

    rate_max = float(
        df[
            SHEAR_RATE_COL
        ].max()
    )


    info_col1, info_col2, info_col3 = st.columns(
        3
    )


    with info_col1:

        st.metric(
            "Sample",
            sample_name
        )


    with info_col2:

        st.metric(
            "Valid data points",
            len(df)
        )


    with info_col3:

        st.metric(
            "Shear-rate range",
            f"{rate_min:g}–{rate_max:g} s⁻¹"
        )


    # ========================================================
    # DATA TABLE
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

                STEADY_STATE_COL
            ]

            if column in df.columns
        ]

        preview = df[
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
                    "Torque (N·m)"
            }
        )


        st.dataframe(

            preview,

            use_container_width=True,

            hide_index=True
        )


    # ========================================================
    # ANALYSIS CRITERIA
    # ========================================================

    st.subheader(
        "Analysis criteria"
    )


    criteria1, criteria2, criteria3, criteria4 = st.columns(
        4
    )


    with criteria1:

        newtonian_tolerance = st.number_input(

            "Newtonian tolerance around n = 1",

            min_value=0.01,

            max_value=0.30,

            value=0.05,

            step=0.01,

            help=(
                "A value of 0.05 classifies "
                "n = 0.95–1.05 as approximately Newtonian."
            )
        )


    with criteria2:

        minimum_r_squared = st.number_input(

            "Minimum power-law R²",

            min_value=0.50,

            max_value=1.00,

            value=0.95,

            step=0.01
        )


    with criteria3:

        maximum_cv = st.number_input(

            "Maximum plateau CV (%)",

            min_value=0.5,

            max_value=25.0,

            value=5.0,

            step=0.5
        )


    with criteria4:

        maximum_slope = st.number_input(

            "Maximum absolute plateau slope",

            min_value=0.01,

            max_value=0.30,

            value=0.05,

            step=0.01,

            help=(
                "Absolute slope of log(viscosity) "
                "versus log(shear rate)."
            )
        )


    minimum_points = st.slider(

        "Minimum points in constant-viscosity range",

        min_value=3,

        max_value=min(
            15,
            len(df)
        ),

        value=min(
            5,
            len(df)
        )
    )


    # ========================================================
    # POWER-LAW ANALYSIS
    # ========================================================

    model = power_law_fit(
        df
    )


    (
        classification,
        explanation
    ) = classify_flow(

        model["n"],

        model["r2"],

        newtonian_tolerance,

        minimum_r_squared
    )


    # ========================================================
    # PLATEAU ANALYSIS
    # ========================================================

    plateau = find_plateau(

        df,

        minimum_points,

        maximum_cv,

        maximum_slope
    )


    # ========================================================
    # FLOW BEHAVIOR
    # ========================================================

    st.subheader(
        "Flow-behavior analysis"
    )


    result1, result2, result3, result4 = st.columns(
        4
    )


    with result1:

        st.metric(
            "Classification",
            classification
        )


    with result2:

        st.metric(
            "Flow index, n",
            f"{model['n']:.4f}"
        )


    with result3:

        st.metric(
            "Consistency index, K",
            f"{model['K']:.5f}"
        )

        st.caption(
            "Unit: Pa·sⁿ"
        )


    with result4:

        st.metric(
            "Power-law R²",
            f"{model['r2']:.4f}"
        )


    st.info(

        f"**Power-law fit:** "
        f"τ = {model['K']:.5f} × "
        f"γ̇^{model['n']:.4f}. "

        f"**Interpretation:** "
        f"{explanation}"
    )


    st.caption(

        f"Classification applies only to "
        f"{rate_min:g}–{rate_max:g} s⁻¹ "
        "and depends on the selected thresholds."
    )


    # ========================================================
    # PLATEAU RESULTS
    # ========================================================

    st.markdown(
        "#### Approximately constant-viscosity range"
    )


    if plateau is not None:

        plateau1, plateau2, plateau3, plateau4 = st.columns(
            4
        )


        with plateau1:

            st.metric(

                "Detected range",

                (
                    f"{plateau['min_rate']:g}–"
                    f"{plateau['max_rate']:g} s⁻¹"
                )
            )


        with plateau2:

            st.metric(

                "Plateau viscosity",

                (
                    f"{plateau['mean']:.5f} "
                    f"Pa·s"
                )
            )

            st.caption(

                f"{plateau['mean'] * 1000:.2f} "
                "mPa·s"
            )


        with plateau3:

            st.metric(

                "Plateau SD",

                (
                    f"{plateau['sd']:.5f} "
                    f"Pa·s"
                )
            )

            st.caption(

                f"CV = "
                f"{plateau['cv']:.2f}%"
            )


        with plateau4:

            st.metric(

                "Points in range",

                plateau["points"]
            )

            st.caption(

                f"Log-log slope = "
                f"{plateau['slope']:.4f}"
            )


        st.success(

            "Recommended constant-viscosity result: "

            f"**{plateau['mean']:.5f} ± "
            f"{plateau['sd']:.5f} Pa·s** "

            f"over **{plateau['min_rate']:g}–"
            f"{plateau['max_rate']:g} s⁻¹**."
        )


    else:

        st.warning(

            "No contiguous range met all selected "
            "plateau criteria. Report viscosity at "
            "defined shear rates."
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
        100.0
    ]


    reference_results = [

        nearest_value(
            df,
            target
        )

        for target
        in reference_targets
    ]


    reference_columns = st.columns(
        4
    )


    for column, result in zip(
        reference_columns,
        reference_results
    ):

        with column:

            st.metric(

                f"At {result['target']:g} s⁻¹",

                f"{result['viscosity']:.5f} Pa·s"
            )

            st.caption(

                f"{result['viscosity'] * 1000:.2f} "
                f"mPa·s"
            )

            st.caption(

                f"Measured at "
                f"{result['rate']:g} s⁻¹"
            )


    # ========================================================
    # FULL-RANGE CHANGE
    # ========================================================

    first_viscosity = float(

        df.iloc[
            0
        ][VISCOSITY_COL]
    )


    last_viscosity = float(

        df.iloc[
            -1
        ][VISCOSITY_COL]
    )


    percent_change = (

        (
            last_viscosity
            - first_viscosity
        )

        / first_viscosity

        * 100
    )


    full1, full2, full3 = st.columns(
        3
    )


    with full1:

        st.metric(

            "Viscosity at lowest rate",

            f"{first_viscosity:.5f} Pa·s"
        )


    with full2:

        st.metric(

            "Viscosity at highest rate",

            f"{last_viscosity:.5f} Pa·s"
        )


    with full3:

        st.metric(

            "Full-range change",

            f"{percent_change:.1f}%"
        )


    # ========================================================
    # MEASUREMENT CONDITIONS
    # ========================================================

    with st.expander(
        "Measurement conditions and data checks"
    ):

        auxiliary_columns = st.columns(
            4
        )

        temperature_mean = np.nan


        # ----------------------------------------------------
        # TEMPERATURE
        # ----------------------------------------------------

        if TEMPERATURE_COL in df.columns:

            temperature = df[
                TEMPERATURE_COL
            ].dropna()

            if not temperature.empty:

                temperature_mean = float(
                    temperature.mean()
                )

                temperature_sd = float(
                    temperature.std()
                )

                with auxiliary_columnsst.metric(

                        "Temperature",

                        f"{temperature_mean:.2f} °C"
                    )

                    st.caption(

                        f"SD = "
                        f"{temperature_sd:.3f} °C"
                    )


        # ----------------------------------------------------
        # GAP
        # ----------------------------------------------------

        if GAP_COL in df.columns:

            gap = df[
                GAP_COL
            ].dropna()

            if not gap.empty:

                with auxiliary_columnsst.metric(

                        "Exported mean gap",

                        f"{gap.mean():.4f} mm"
                    )


        # ----------------------------------------------------
        # TORQUE
        # ----------------------------------------------------

        if TORQUE_COL in df.columns:

            torque = df[
                TORQUE_COL
            ].dropna()

            if not torque.empty:

                with auxiliary_columnsst.metric(

                        "Torque range",

                        (
                            f"{torque.min():.2e}–"
                            f"{torque.max():.2e} N·m"
                        )
                    )


        # ----------------------------------------------------
        # STEADY STATE
        # ----------------------------------------------------

        if STEADY_STATE_COL in df.columns:

            steady = df[
                STEADY_STATE_COL
            ].dropna()

            if not steady.empty:

                with auxiliary_columnsst.metric(

                        "Mean steady-state value",

                        f"{steady.mean():.4f}"
                    )


        # ----------------------------------------------------
        # VERIFY VISCOSITY
        # ----------------------------------------------------

        calculated_viscosity = (

            df[
                SHEAR_STRESS_COL
            ]

            /

            df[
                SHEAR_RATE_COL
            ]
        )


        relative_difference = (

            (
                calculated_viscosity

                -

                df[
                    VISCOSITY_COL
                ]

            ).abs()

            /

            df[
                VISCOSITY_COL
            ]

            * 100
        )


        st.markdown(
            "##### Viscosity consistency check"
        )


        check1, check2 = st.columns(
            2
        )


        with check1:

            st.metric(

                "Median difference",

                (
                    f"{relative_difference.median():.4f}%"
                )
            )


        with check2:

            st.metric(

                "Maximum difference",

                (
                    f"{relative_difference.max():.4f}%"
                )
            )


        st.caption(

            "Viscosity is independently recalculated "
            "as shear stress divided by shear rate and "
            "compared with the rSpace viscosity column."
        )


    # ========================================================
    # PLOT SETTINGS
    # ========================================================

    st.subheader(
        "Plot settings"
    )


    settings1, settings2, settings3 = st.columns(
        3
    )


    with settings1:

        st.markdown(
            "#### Text"
        )


        overall_title = st.text_input(

            "Figure title",

            "Viscometry Analysis"
        )


        viscosity_title = st.text_input(

            "Viscosity-plot title",

            "Viscosity Flow Curve"
        )


        stress_title = st.text_input(

            "Stress-plot title",

            "Shear Stress Flow Curve"
        )


        show_titles = st.checkbox(

            "Show plot titles",

            value=True
        )


    # ========================================================
    # AXIS SETTINGS
    # ========================================================

    with settings2:

        st.markdown(
            "#### Axis scales"
        )


        viscosity_x_scale = st.selectbox(

            "Viscosity X scale",

            [
                "Linear",
                "Logarithmic"
            ],

            index=1
        )


        viscosity_y_scale = st.selectbox(

            "Viscosity Y scale",

            [
                "Linear",
                "Logarithmic"
            ],

            index=0
        )


        stress_x_scale = st.selectbox(

            "Stress X scale",

            [
                "Linear",
                "Logarithmic"
            ],

            index=1
        )


        stress_y_scale = st.selectbox(

            "Stress Y scale",

            [
                "Linear",
                "Logarithmic"
            ],

            index=1
        )


        show_grid = st.checkbox(

            "Show grid",

            value=False
        )


    # ========================================================
    # COLORS
    # ========================================================

    with settings3:

        st.markdown(
            "#### Curve appearance"
        )


        viscosity_color = st.color_picker(

            "Viscosity color",

            "#0000FF"
        )


        stress_color = st.color_picker(

            "Shear-stress color",

            "#FF0000"
        )


        fit_color = st.color_picker(

            "Power-law fit color",

            "#000000"
        )


        plateau_color = st.color_picker(

            "Plateau highlight color",

            "#90EE90"
        )


        show_markers = st.checkbox(

            "Show data points",

            value=True
        )


        show_fit = st.checkbox(

            "Show power-law fit",

            value=True
        )


        show_plateau = st.checkbox(

            "Highlight detected plateau",

            value=True
        )


    # ========================================================
    # STYLE SETTINGS
    # ========================================================

    st.subheader(
        "Style settings"
    )


    style1, style2, style3, style4 = st.columns(
        4
    )


    with style1:

        title_font_size = st.slider(

            "Title font size",

            min_value=8,

            max_value=30,

            value=15
        )


    with style2:

        label_font_size = st.slider(

            "Axis-label font size",

            min_value=8,

            max_value=24,

            value=15
        )


    with style3:

        tick_font_size = st.slider(

            "Axis-number font size",

            min_value=6,

            max_value=20,

            value=15
        )


    with style4:

        legend_font_size = st.slider(

            "Legend font size",

            min_value=6,

            max_value=20,

            value=15
        )


    appearance1, appearance2 = st.columns(
        2
    )


    with appearance1:

        line_width = st.slider(

            "Line width",

            min_value=0.5,

            max_value=5.0,

            value=3.0,

            step=0.5
        )


    with appearance2:

        marker_size = st.slider(

            "Marker size",

            min_value=2,

            max_value=12,

            value=7
        )


    # ========================================================
    # PREPARE PLOT VALUES
    # ========================================================

    shear_rate = df[
        SHEAR_RATE_COL
    ].to_numpy(
        dtype=float
    )


    viscosity = df[
        VISCOSITY_COL
    ].to_numpy(
        dtype=float
    )


    shear_stress = df[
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

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(
            14,
            5.5
        )
    )


    viscosity_ax = axes[
        0
    ]


    stress_ax = axes[
        1
    ]


    # ========================================================
    # VISCOSITY PLOT
    # ========================================================

    viscosity_ax.plot(

        shear_rate,

        viscosity,

        color=viscosity_color,

        marker=marker,

        markersize=marker_size,

        linewidth=line_width,

        label="Shear viscosity"
    )


    if (
        show_plateau
        and
        plateau is not None
    ):

        viscosity_ax.axvspan(

            plateau[
                "min_rate"
            ],

            plateau[
                "max_rate"
            ],

            color=plateau_color,

            alpha=0.25,

            label=(
                "Constant-viscosity range"
            )
        )


        viscosity_ax.axhline(

            plateau[
                "mean"
            ],

            color=viscosity_color,

            linestyle="--",

            linewidth=2,

            label=(

                f"Mean = "
                f"{plateau['mean']:.5f} Pa·s"
            )
        )


    if viscosity_x_scale == "Logarithmic":

        viscosity_ax.set_xscale(
            "log"
        )

    else:

        viscosity_ax.set_xscale(
            "linear"
        )


    if viscosity_y_scale == "Logarithmic":

        viscosity_ax.set_yscale(
            "log"
        )

    else:

        viscosity_ax.set_yscale(
            "linear"
        )


    viscosity_ax.set_xlabel(

        "Shear rate (s⁻¹)",

        fontsize=label_font_size
    )


    viscosity_ax.set_ylabel(

        "Shear viscosity (Pa·s)",

        fontsize=label_font_size
    )


    if show_titles:

        viscosity_ax.set_title(

            viscosity_title,

            fontsize=title_font_size
        )


    # ========================================================
    # SHEAR-STRESS PLOT
    # ========================================================

    stress_ax.plot(

        shear_rate,

        shear_stress,

        color=stress_color,

        marker=marker,

        markersize=marker_size,

        linewidth=line_width,

        label="Measured shear stress"
    )


    if show_fit:

        stress_ax.plot(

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
            )
        )


    if stress_x_scale == "Logarithmic":

        stress_ax.set_xscale(
            "log"
        )

    else:

        stress_ax.set_xscale(
            "linear"
        )


    if stress_y_scale == "Logarithmic":

        stress_ax.set_yscale(
            "log"
        )

    else:

        stress_ax.set_yscale(
            "linear"
        )


    stress_ax.set_xlabel(

        "Shear rate (s⁻¹)",

        fontsize=label_font_size
    )


    stress_ax.set_ylabel(

        "Shear stress (Pa)",

        fontsize=label_font_size
    )


    if show_titles:

        stress_ax.set_title(

            stress_title,

            fontsize=title_font_size
        )


    # ========================================================
    # SHARED FIGURE STYLE
    # ========================================================

    for axis in axes:

        axis.tick_params(

            axis="both",

            labelsize=tick_font_size,

            direction="out"
        )


        axis.legend(

            frameon=False,

            fontsize=legend_font_size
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

                alpha=0.25
            )


    if (
        show_titles
        and
        overall_title.strip()
    ):

        fig.suptitle(

            overall_title,

            fontsize=title_font_size,

            y=1.02
        )


    fig.tight_layout()


    # ========================================================
    # SHOW FIGURE
    # ========================================================

    st.subheader(
        "Viscometry plots"
    )


    st.pyplot(

        fig,

        use_container_width=True
    )


    # ========================================================
    # DOWNLOAD FIGURE
    # ========================================================

    png = create_png(
        fig
    )


    st.download_button(

        label=(
            "Download combined plot as PNG (300 dpi)"
        ),

        data=png,

        file_name=(
            "viscometry_analysis.png"
        ),

        mime="image/png"
    )


    # ========================================================
    # SUGGESTED REPORTING
    # ========================================================

    st.subheader(
        "Suggested reporting"
    )


    reporting_text = (

        f"Viscometry was performed over "
        f"{rate_min:g}–{rate_max:g} s⁻¹. "

        f"The power-law fit τ = Kγ̇ⁿ gave "
        f"K = {model['K']:.5f} Pa·sⁿ, "
        f"n = {model['n']:.4f}, and "
        f"R² = {model['r2']:.4f}. "

        f"Using a Newtonian tolerance of "
        f"±{newtonian_tolerance:.2f}, "
        f"the observed behavior was classified "
        f"as {classification.lower()}."
    )


    if plateau is not None:

        reporting_text += (

            f" An approximately constant-viscosity "
            f"range was identified from "
            f"{plateau['min_rate']:g} to "
            f"{plateau['max_rate']:g} s⁻¹, "

            f"with a mean viscosity of "
            f"{plateau['mean']:.5f} ± "
            f"{plateau['sd']:.5f} Pa·s "

            f"(CV = "
            f"{plateau['cv']:.2f}%)."
        )


    reporting_text += (

        f" Across the complete measured range, "
        f"viscosity changed from "
        f"{first_viscosity:.5f} Pa·s "
        f"at {rate_min:g} s⁻¹ "

        f"to "
        f"{last_viscosity:.5f} Pa·s "
        f"at {rate_max:g} s⁻¹."
    )


    st.info(
        reporting_text
    )


    # ========================================================
    # ANALYSIS SUMMARY EXPORT
    # ========================================================

    summary_rows = [

        [
            "Minimum shear rate",
            rate_min,
            "s-1"
        ],

        [
            "Maximum shear rate",
            rate_max,
            "s-1"
        ],

        [
            "Consistency index K",
            model["K"],
            "Pa s^n"
        ],

        [
            "Flow index n",
            model["n"],
            "-"
        ],

        [
            "Power-law R squared",
            model["r2"],
            "-"
        ],

        [
            "Classification",
            classification,
            ""
        ],

        [
            "Viscosity at minimum rate",
            first_viscosity,
            "Pa s"
        ],

        [
            "Viscosity at maximum rate",
            last_viscosity,
            "Pa s"
        ],

        [
            "Full-range viscosity change",
            percent_change,
            "%"
        ]
    ]


    if plateau is not None:

        summary_rows.extend(

            [

                [
                    "Plateau minimum rate",
                    plateau["min_rate"],
                    "s-1"
                ],

                [
                    "Plateau maximum rate",
                    plateau["max_rate"],
                    "s-1"
                ],

                [
                    "Plateau mean viscosity",
                    plateau["mean"],
                    "Pa s"
                ],

                [
                    "Plateau viscosity SD",
                    plateau["sd"],
                    "Pa s"
                ],

                [
                    "Plateau viscosity CV",
                    plateau["cv"],
                    "%"
                ]
            ]
        )


    summary_df = pd.DataFrame(

        summary_rows,

        columns=[
            "Parameter",
            "Value",
            "Unit"
        ]
    )


    summary_csv = (

        summary_df

        .to_csv(
            index=False
        )

        .encode(
            "utf-8"
        )
    )


    st.download_button(

        "Download analysis summary as CSV",

        data=summary_csv,

        file_name=(
            "viscometry_analysis_summary.csv"
        ),

        mime="text/csv"
    )


    # ========================================================
    # CLEANED DATA EXPORT
    # ========================================================

    export_df = df.copy()


    export_df[
        "Power-law fitted shear stress(Pa)"
    ] = model[
        "predicted"
    ]


    export_df[
        "Calculated viscosity from stress/rate(Pa s)"
    ] = (

        export_df[
            SHEAR_STRESS_COL
        ]

        /

        export_df[
            SHEAR_RATE_COL
        ]
    )


    export_df[
        "Inside detected plateau"
    ] = False


    if plateau is not None:

        plateau_mask = (

            export_df[
                SHEAR_RATE_COL
            ].between(

                plateau[
                    "min_rate"
                ],

                plateau[
                    "max_rate"
                ]
            )
        )


        export_df.loc[

            plateau_mask,

            "Inside detected plateau"

        ] = True


    cleaned_csv = (

        export_df

        .to_csv(
            index=False
        )

        .encode(
            "utf-8"
        )
    )


    st.download_button(

        "Download cleaned data with fitted values",

        data=cleaned_csv,

        file_name=(
            "cleaned_viscometry_with_fit.csv"
        ),

        mime="text/csv"
    )


    # Close figure
    plt.close(
        fig
    )
