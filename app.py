import io
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.optimize import curve_fit


# ============================================================
# Streamlit configuration
# ============================================================

st.set_page_config(
    page_title="Viscometry Analysis",
    page_icon="📈",
    layout="wide",
)


# ============================================================
# Streamlit display styling
# ============================================================

st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        line-height: 1.2;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.90rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# TEXT / COLUMN NORMALIZATION
# ============================================================

def normalize(text):

    return (
        str(text)
        .strip()
        .lower()
        .replace("\ufeff", "")
        .replace("−", "-")
        .replace("–", "-")
        .replace("⁻", "-")
        .replace("¹", "1")
        .replace("·", " ")
        .replace("\u00a0", " ")
    )


def compact(text):

    return re.sub(
        r"[^a-z0-9]+",
        "",
        normalize(text),
    )


# ============================================================
# FILE HANDLING
# ============================================================

def decode_upload(uploaded_file):

    raw = uploaded_file.getvalue()

    for encoding in (
        "utf-8-sig",
        "utf-16",
        "latin-1",
    ):

        try:
            return raw.decode(encoding)

        except UnicodeDecodeError:
            pass

    raise ValueError(
        "The file encoding could not be read."
    )


def identify_delimiter(line):

    candidates = {
        ";": line.count(";"),
        "\t": line.count("\t"),
        ",": line.count(","),
    }

    return max(
        candidates,
        key=candidates.get,
    )


# ============================================================
# KINEXUS TABLE DETECTION
# ============================================================

def is_rotational_header(line):

    value = compact(line)

    return (
        "shearrate" in value
        and "shearstress" in value
        and "shearviscosity" in value
        and "complexcomponent" not in value
        and "complexviscosity" not in value
    )


def looks_like_new_header(
    line,
    delimiter,
):

    if delimiter not in line:
        return False

    value = compact(line)

    known = (
        "pointindex",
        "shearrate",
        "shearstress",
        "shearviscosity",
        "frequency",
        "complexmodulus",
        "storage",
        "lossmodulus",
    )

    return (
        sum(
            term in value
            for term in known
        )
        >= 2
    )


# ============================================================
# NUMERIC CONVERSION
# ============================================================

def to_number(value):

    if pd.isna(value):
        return np.nan

    text = (
        str(value)
        .strip()
        .replace("\u00a0", "")
        .replace(" ", "")
    )

    if not text:
        return np.nan

    if "," in text and "." in text:

        if text.rfind(",") > text.rfind("."):

            text = (
                text
                .replace(".", "")
                .replace(",", ".")
            )

        else:

            text = text.replace(",", "")

    elif "," in text:

        text = text.replace(",", ".")

    text = re.sub(
        r"[^0-9eE+\-.]",
        "",
        text,
    )

    try:
        return float(text)

    except ValueError:
        return np.nan


# ============================================================
# COLUMN IDENTIFICATION
# ============================================================

def find_exact_column(
    columns,
    quantity,
):

    for column in columns:

        value = compact(column)

        if quantity == "rate":

            if "shearrate" in value:
                return column

        if quantity == "stress":

            if (
                "shearstress" in value
                and "complex" not in value
            ):
                return column

        if quantity == "viscosity":

            if (
                "shearviscosity" in value
                and "complex" not in value
            ):
                return column

    return None


# ============================================================
# MAIN KINEXUS PARSER
# ============================================================

def read_kinexus_viscometry(
    uploaded_file,
):

    text = decode_upload(
        uploaded_file
    )

    lines = text.splitlines()

    header_index = next(
        (
            i
            for i, line in enumerate(lines)
            if is_rotational_header(line)
        ),
        None,
    )

    if header_index is None:

        raise ValueError(
            "No rotational viscometry table was found. "
            "The file must contain Shear rate, "
            "Shear stress and Shear viscosity "
            "in the same header."
        )

    delimiter = identify_delimiter(
        lines[header_index]
    )

    table_lines = [
        lines[header_index]
    ]

    for line in lines[
        header_index + 1:
    ]:

        if not line.strip():

            if len(table_lines) > 1:
                break

            continue

        if looks_like_new_header(
            line,
            delimiter,
        ):
            break

        table_lines.append(line)

    table_text = "\n".join(
        table_lines
    )

    frame = pd.read_csv(
        io.StringIO(table_text),
        sep=delimiter,
        dtype=str,
        engine="python",
    )

    frame.columns = [
        str(column).strip()
        for column in frame.columns
    ]

    frame = frame.dropna(
        axis=1,
        how="all",
    )

    frame = frame.dropna(
        axis=0,
        how="all",
    )

    rate_col = find_exact_column(
        frame.columns,
        "rate",
    )

    stress_col = find_exact_column(
        frame.columns,
        "stress",
    )

    viscosity_col = find_exact_column(
        frame.columns,
        "viscosity",
    )

    if not all(
        (
            rate_col,
            stress_col,
            viscosity_col,
        )
    ):

        raise ValueError(
            "The rotational table was found, "
            "but the three required columns "
            "could not be identified."
        )

    result = pd.DataFrame(
        {
            "Shear rate (s^-1)":
                frame[rate_col].map(
                    to_number
                ),

            "Shear stress (Pa)":
                frame[stress_col].map(
                    to_number
                ),

            "Viscosity (Pa.s)":
                frame[viscosity_col].map(
                    to_number
                ),
        }
    )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    result = result.dropna()

    result = result[
        (result > 0).all(axis=1)
    ]

    result = (
        result
        .sort_values(
            "Shear rate (s^-1)"
        )
        .drop_duplicates(
            "Shear rate (s^-1)"
        )
        .reset_index(
            drop=True
        )
    )

    if len(result) < 3:

        raise ValueError(
            "Fewer than three valid "
            "rotational-viscometry rows "
            "were found."
        )

    # --------------------------------------------------------
    # Physical consistency check
    #
    # tau ≈ eta * shear rate
    # --------------------------------------------------------

    calculated_stress = (
        result["Shear rate (s^-1)"]
        * result["Viscosity (Pa.s)"]
    )

    relative_error = (
        np.abs(
            calculated_stress
            - result["Shear stress (Pa)"]
        )
        / result["Shear stress (Pa)"]
    )

    median_error = float(
        np.nanmedian(
            relative_error
        )
    )

    if median_error > 0.15:

        raise ValueError(
            "The selected Kinexus columns "
            "are inconsistent: shear stress "
            "is not close to shear rate × viscosity. "
            "Check the exported table and units."
        )

    return (
        result,
        {
            "header_line":
                header_index + 1,

            "delimiter":
                (
                    "tab"
                    if delimiter == "\t"
                    else delimiter
                ),

            "rate_column":
                rate_col,

            "stress_column":
                stress_col,

            "viscosity_column":
                viscosity_col,

            "median_consistency_error":
                median_error,
        },
    )


# ============================================================
# POWER-LAW MODEL
# ============================================================

def power_law(
    rate,
    k_value,
    n_value,
):

    return (
        k_value
        * np.power(
            rate,
            n_value,
        )
    )


# ============================================================
# R-SQUARED
# ============================================================

def r_squared(
    observed,
    predicted,
):

    observed = np.asarray(
        observed,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    ss_res = np.sum(
        (
            observed
            - predicted
        ) ** 2
    )

    ss_tot = np.sum(
        (
            observed
            - np.mean(observed)
        ) ** 2
    )

    if ss_tot == 0:
        return np.nan

    return (
        1
        - ss_res
        / ss_tot
    )


# ============================================================
# DIRECT NONLINEAR POWER-LAW FIT
# ============================================================

def fit_power_law(
    rate,
    stress,
):

    # Initial estimate from log-log regression
    log_n, log_k = np.polyfit(
        np.log(rate),
        np.log(stress),
        1,
    )

    initial = [
        float(
            np.exp(log_k)
        ),
        float(
            np.clip(
                log_n,
                0.05,
                3.0,
            )
        ),
    ]

    parameters, _ = curve_fit(
        power_law,
        rate,
        stress,
        p0=initial,
        bounds=(
            [
                0.0,
                0.01,
            ],
            [
                np.inf,
                3.0,
            ],
        ),
        maxfev=50000,
    )

    k_value = float(
        parameters[0]
    )

    n_value = float(
        parameters[1]
    )

    predicted = power_law(
        rate,
        k_value,
        n_value,
    )

    fit_r2 = r_squared(
        stress,
        predicted,
    )

    return (
        k_value,
        n_value,
        float(fit_r2),
        predicted,
    )


# ============================================================
# NEWTONIAN FIT
# ============================================================

def fit_newtonian(
    rate,
    stress,
):

    viscosity = float(
        np.sum(
            rate * stress
        )
        / np.sum(
            rate ** 2
        )
    )

    predicted = (
        viscosity
        * rate
    )

    fit_r2 = r_squared(
        stress,
        predicted,
    )

    return (
        viscosity,
        float(fit_r2),
        predicted,
    )


# ============================================================
# IMPROVED HIGH-SHEAR PLATEAU DETECTION
# ============================================================

def detect_high_shear_plateau(
    rate,
    viscosity,
    min_points=5,
    max_cv=3.0,
    max_slope=5.0,
    local_change_limit=2.0,
    max_total_change=5.0,
):

    order = np.argsort(
        rate
    )

    x = np.asarray(
        rate,
        dtype=float,
    )[order]

    y = np.asarray(
        viscosity,
        dtype=float,
    )[order]

    if len(x) < min_points:
        return None

    # --------------------------------------------------------
    # Search for the first point after which viscosity
    # becomes consistently stable.
    #
    # This prevents the steep low-shear region of a
    # Newtonian fluid from being included simply because
    # the later plateau contains many stable points.
    # --------------------------------------------------------

    for start in range(
        0,
        len(x) - min_points + 1,
    ):

        candidate_x = x[start:]
        candidate_y = y[start:]

        if len(candidate_y) < min_points:
            continue

        # ----------------------------------------------------
        # Local point-to-point viscosity changes
        # ----------------------------------------------------

        local_changes = (
            np.abs(
                np.diff(
                    candidate_y
                )
                / candidate_y[:-1]
            )
            * 100.0
        )

        if len(
            local_changes
        ) == 0:
            continue

        # ----------------------------------------------------
        # The beginning of the proposed plateau must already
        # be stable.
        #
        # Check the first four transitions where possible.
        # ----------------------------------------------------

        number_to_check = min(
            4,
            len(
                local_changes
            ),
        )

        first_changes = (
            local_changes[
                :number_to_check
            ]
        )

        if np.any(
            first_changes
            > local_change_limit
        ):
            continue

        # ----------------------------------------------------
        # Mean viscosity
        # ----------------------------------------------------

        mean = float(
            np.mean(
                candidate_y
            )
        )

        # ----------------------------------------------------
        # Standard deviation
        # ----------------------------------------------------

        if len(
            candidate_y
        ) > 1:

            sd = float(
                np.std(
                    candidate_y,
                    ddof=1,
                )
            )

        else:

            sd = 0.0

        # ----------------------------------------------------
        # Coefficient of variation
        # ----------------------------------------------------

        cv = (
            100.0
            * sd
            / mean
        )

        # ----------------------------------------------------
        # Overall slope against log10(shear rate)
        # ----------------------------------------------------

        slope = np.polyfit(
            np.log10(
                candidate_x
            ),
            candidate_y,
            1,
        )[0]

        slope_percent = (
            100.0
            * slope
            / mean
        )

        # ----------------------------------------------------
        # Total viscosity change over candidate plateau
        # ----------------------------------------------------

        total_change = (
            100.0
            * (
                candidate_y[-1]
                - candidate_y[0]
            )
            / candidate_y[0]
        )

        # ----------------------------------------------------
        # Accept candidate only when all stability criteria
        # are satisfied.
        # ----------------------------------------------------

        if (
            cv <= max_cv
            and abs(
                slope_percent
            ) <= max_slope
            and abs(
                total_change
            ) <= max_total_change
        ):

            return {
                "start":
                    float(
                        candidate_x[0]
                    ),

                "end":
                    float(
                        candidate_x[-1]
                    ),

                "mean":
                    mean,

                "sd":
                    sd,

                "cv":
                    float(
                        cv
                    ),

                "slope":
                    float(
                        slope_percent
                    ),

                "total_change":
                    float(
                        total_change
                    ),

                "points":
                    len(
                        candidate_x
                    ),
            }

    return None


# ============================================================
# INTERPOLATION
# ============================================================

def interpolate_value(
    rate,
    values,
    target,
):

    if (
        target < np.min(rate)
        or target > np.max(rate)
    ):

        return np.nan

    return float(
        np.interp(
            target,
            rate,
            values,
        )
    )


# ============================================================
# APP TITLE
# ============================================================

st.title(
    "Viscometry Analysis"
)

st.caption(
    "Kinexus rotational-viscometry parser "
    "and flow-curve analysis"
)


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded = st.file_uploader(
    "Upload the Kinexus CSV file",
    type=[
        "csv",
        "txt",
    ],
)

if uploaded is None:

    st.info(
        "Upload a Kinexus CSV file "
        "to begin."
    )

    st.stop()


# ============================================================
# PARSE FILE
# ============================================================

try:

    data, parser_info = (
        read_kinexus_viscometry(
            uploaded
        )
    )

except Exception as exc:

    st.error(
        "Could not parse the Kinexus "
        f"viscometry table: {exc}"
    )

    st.stop()


# ============================================================
# ANALYSIS ARRAYS
# ============================================================

rate = data[
    "Shear rate (s^-1)"
].to_numpy(
    dtype=float
)

stress = data[
    "Shear stress (Pa)"
].to_numpy(
    dtype=float
)

viscosity = data[
    "Viscosity (Pa.s)"
].to_numpy(
    dtype=float
)


# ============================================================
# PARSER INFORMATION
# ============================================================

st.sidebar.header(
    "Detected Kinexus table"
)

st.sidebar.success(
    f"{len(data)} rotational "
    "data points detected"
)

st.sidebar.write(
    "Header line: "
    f"{parser_info['header_line']}"
)

st.sidebar.write(
    "Shear rate: "
    f"{parser_info['rate_column']}"
)

st.sidebar.write(
    "Shear stress: "
    f"{parser_info['stress_column']}"
)

st.sidebar.write(
    "Viscosity: "
    f"{parser_info['viscosity_column']}"
)

st.sidebar.write(
    "Consistency error: "
    f"{100 * parser_info['median_consistency_error']:.3f}%"
)


# ============================================================
# ANALYSIS SETTINGS
# ============================================================

st.sidebar.header(
    "Analysis settings"
)

minimum_plateau_points = (
    st.sidebar.number_input(
        "Minimum plateau points",
        min_value=3,
        max_value=max(
            3,
            len(data),
        ),
        value=min(
            5,
            len(data),
        ),
        step=1,
    )
)

maximum_plateau_cv = (
    st.sidebar.number_input(
        "Maximum plateau CV (%)",
        min_value=0.5,
        max_value=20.0,
        value=3.0,
        step=0.5,
    )
)

maximum_plateau_slope = (
    st.sidebar.number_input(
        "Maximum plateau slope (% per decade)",
        min_value=0.05,
        max_value=30.0,
        value=0.1,
        step=0.05,
    )
)

newtonian_tolerance = (
    st.sidebar.number_input(
        "Newtonian n tolerance",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
    )
)


# ============================================================
# PLOT SETTINGS
# ============================================================

st.sidebar.header(
    "Plot settings"
)

plot_title = (
    st.sidebar.text_input(
        "Main title",
        value="Viscometry Analysis",
    )
)

x_scale = (
    st.sidebar.selectbox(
        "X-axis scale",
        [
            "linear",
            "log",
        ],
        index=0,
    )
)

viscosity_scale = (
    st.sidebar.selectbox(
        "Viscosity Y-axis scale",
        [
            "linear",
            "log",
        ],
        index=0,
    )
)

stress_scale = (
    st.sidebar.selectbox(
        "Stress Y-axis scale",
        [
            "linear",
            "log",
        ],
        index=0,
    )
)

viscosity_color = (
    st.sidebar.color_picker(
        "Viscosity color",
        value="#0000FF",
    )
)

stress_color = (
    st.sidebar.color_picker(
        "Stress color",
        value="#FF0000",
    )
)

fit_color = (
    st.sidebar.color_picker(
        "Power-law color",
        value="#000000",
    )
)

line_width = (
    st.sidebar.number_input(
        "Line width",
        min_value=0.5,
        max_value=10.0,
        value=3.0,
        step=0.5,
    )
)

marker_size = (
    st.sidebar.number_input(
        "Marker size",
        min_value=1.0,
        max_value=20.0,
        value=7.0,
        step=1.0,
    )
)

font_size = (
    st.sidebar.number_input(
        "Text size",
        min_value=8,
        max_value=30,
        value=15,
        step=1,
    )
)

show_newtonian = (
    st.sidebar.checkbox(
        "Show Newtonian fit",
        value=False,
    )
)

show_grid = (
    st.sidebar.checkbox(
        "Show grid",
        value=False,
    )
)


# ============================================================
# POWER-LAW FIT
# ============================================================

try:

    (
        k_value,
        n_value,
        power_r2,
        power_predicted,
    ) = fit_power_law(
        rate,
        stress,
    )

except Exception as exc:

    st.error(
        f"The power-law fit failed: {exc}"
    )

    st.stop()


# ============================================================
# NEWTONIAN FIT
# ============================================================

(
    newtonian_eta,
    newtonian_r2,
    newtonian_predicted,
) = fit_newtonian(
    rate,
    stress,
)


# ============================================================
# PLATEAU ANALYSIS
# ============================================================

plateau = (
    detect_high_shear_plateau(
        rate,
        viscosity,
        int(
            minimum_plateau_points
        ),
        float(
            maximum_plateau_cv
        ),
        float(
            maximum_plateau_slope
        ),
    )
)


# ============================================================
# VISCOSITY TREND
# ============================================================

main_start = max(
    1,
    int(
        np.floor(
            0.10
            * len(data)
        )
    ),
)

viscosity_change = (
    100.0
    * (
        viscosity[-1]
        - viscosity[main_start]
    )
    / viscosity[main_start]
)


# ============================================================
# FLOW CLASSIFICATION
# ============================================================

if (
    plateau is not None
    and abs(
        n_value - 1.0
    ) <= newtonian_tolerance
):

    classification = (
        "Approximately Newtonian"
    )

elif (
    n_value
    < 1.0
    - newtonian_tolerance
    or viscosity_change <= -10.0
):

    classification = (
        "Shear thinning"
    )

elif (
    n_value
    > 1.0
    + newtonian_tolerance
    or viscosity_change >= 10.0
):

    classification = (
        "Shear thickening"
    )

else:

    classification = (
        "Approximately Newtonian"
    )


# ============================================================
# ANALYSIS SUMMARY
# ============================================================

st.subheader(
    "Analysis summary"
)

summary_columns = (
    st.columns(5)
)

summary_columns[0].metric(
    "Flow behavior",
    classification,
)

summary_columns[1].metric(
    "Flow index, n",
    f"{n_value:.4f}",
)

summary_columns[2].metric(
    "Consistency index, K",
    f"{k_value:.5g} Pa·sⁿ",
)

summary_columns[3].metric(
    "Power-law R²",
    f"{power_r2:.5f}",
)

summary_columns[4].metric(
    "Viscosity change",
    f"{viscosity_change:.1f}%",
)


# ============================================================
# PLATEAU RESULT
# ============================================================

if plateau is not None:

    st.success(
        "High-shear plateau: "
        f"{plateau['start']:.3g}–"
        f"{plateau['end']:.3g} s⁻¹; "
        f"mean {plateau['mean']:.5f} Pa·s; "
        f"SD {plateau['sd']:.5f} Pa·s; "
        f"CV {plateau['cv']:.2f}%; "
        f"total change {plateau['total_change']:.2f}%."
    )

else:

    st.warning(
        "No stable high-shear viscosity plateau "
        "met the selected stability criteria. "
        "For a shear-thinning sample, report "
        "K, n and viscosity at defined shear rates."
    )


# ============================================================
# MATPLOTLIB SETTINGS
# ============================================================

plt.rcParams.update(
    {
        "font.size":
            font_size,
    }
)


# ============================================================
# CREATE FIGURE
# ============================================================

figure, (
    viscosity_axis,
    stress_axis,
) = plt.subplots(
    1,
    2,
    figsize=(
        16,
        6.5,
    ),
)

figure.suptitle(
    plot_title,
    fontsize=font_size + 5,
)


# ============================================================
# VISCOSITY FLOW CURVE
# ============================================================

viscosity_axis.plot(
    rate,
    viscosity,
    color=viscosity_color,
    marker="o",
    linewidth=line_width,
    markersize=marker_size,
    label=(
        "Measured shear viscosity"
    ),
)


# ============================================================
# SHOW DETECTED PLATEAU
# ============================================================

if plateau is not None:

    viscosity_axis.axvspan(
        plateau["start"],
        plateau["end"],
        color="#90EE90",
        alpha=0.25,
        label=(
            "Detected plateau"
        ),
    )

    viscosity_axis.axhline(
        plateau["mean"],
        color=viscosity_color,
        linestyle="--",
        linewidth=2,
        label=(
            "Plateau mean = "
            f"{plateau['mean']:.5f} Pa·s"
        ),
    )


viscosity_axis.set_title(
    "Viscosity Flow Curve"
)

viscosity_axis.set_xlabel(
    "Shear rate (s⁻¹)"
)

viscosity_axis.set_ylabel(
    "Shear viscosity (Pa·s)"
)

viscosity_axis.set_xscale(
    x_scale
)

viscosity_axis.set_yscale(
    viscosity_scale
)

viscosity_axis.grid(
    show_grid,
    alpha=0.3,
)

viscosity_axis.legend()


# ============================================================
# SMOOTH X VALUES FOR FIT
# ============================================================

if x_scale == "log":

    smooth_rate = (
        np.geomspace(
            np.min(rate),
            np.max(rate),
            500,
        )
    )

else:

    smooth_rate = (
        np.linspace(
            np.min(rate),
            np.max(rate),
            500,
        )
    )


# ============================================================
# SHEAR-STRESS FLOW CURVE
# ============================================================

stress_axis.plot(
    rate,
    stress,
    color=stress_color,
    marker="o",
    linewidth=line_width,
    markersize=marker_size,
    label=(
        "Measured shear stress"
    ),
)


# ============================================================
# POWER-LAW CURVE
# ============================================================

stress_axis.plot(
    smooth_rate,
    power_law(
        smooth_rate,
        k_value,
        n_value,
    ),
    color=fit_color,
    linestyle="--",
    linewidth=2,
    label=(
        "Power law: "
        f"K = {k_value:.4g}, "
        f"n = {n_value:.4f}, "
        f"R² = {power_r2:.4f}"
    ),
)


# ============================================================
# OPTIONAL NEWTONIAN FIT
# ============================================================

if show_newtonian:

    stress_axis.plot(
        smooth_rate,
        newtonian_eta
        * smooth_rate,
        color="#008000",
        linestyle=":",
        linewidth=2,
        label=(
            "Newtonian: "
            f"η = {newtonian_eta:.5f} Pa·s, "
            f"R² = {newtonian_r2:.4f}"
        ),
    )


stress_axis.set_title(
    "Shear Stress Flow Curve"
)

stress_axis.set_xlabel(
    "Shear rate (s⁻¹)"
)

stress_axis.set_ylabel(
    "Shear stress (Pa)"
)

stress_axis.set_xscale(
    x_scale
)

stress_axis.set_yscale(
    stress_scale
)

stress_axis.grid(
    show_grid,
    alpha=0.3,
)

stress_axis.legend()


# ============================================================
# DISPLAY PLOTS
# ============================================================

figure.tight_layout()

st.subheader(
    "Viscometry plots"
)

st.pyplot(
    figure,
    use_container_width=True,
)


# ============================================================
# DOWNLOAD PLOT
# ============================================================

image_buffer = (
    io.BytesIO()
)

figure.savefig(
    image_buffer,
    format="png",
    dpi=300,
    bbox_inches="tight",
)

image_buffer.seek(0)

st.download_button(
    label=(
        "Download plot as PNG (300 dpi)"
    ),
    data=image_buffer,
    file_name=(
        "viscometry_analysis.png"
    ),
    mime="image/png",
)


# ============================================================
# REPRESENTATIVE VISCOSITIES
# ============================================================

st.subheader(
    "Representative viscosities"
)

representative_rows = []

for target_rate in (
    1.0,
    10.0,
    50.0,
    100.0,
):

    value = interpolate_value(
        rate,
        viscosity,
        target_rate,
    )

    if np.isfinite(
        value
    ):

        representative_rows.append(
            {
                "Shear rate (s^-1)":
                    target_rate,

                "Viscosity (Pa.s)":
                    value,

                "Viscosity (mPa.s)":
                    value * 1000.0,
            }
        )


if representative_rows:

    representative_dataframe = (
        pd.DataFrame(
            representative_rows
        )
    )

    st.dataframe(
        representative_dataframe,
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# PROCESSED DATA AND PARSER CHECK
# ============================================================

with st.expander(
    "Processed data and parser check"
):

    parser_check = (
        data.copy()
    )

    parser_check[
        "Calculated stress (Pa)"
    ] = (
        parser_check[
            "Shear rate (s^-1)"
        ]
        * parser_check[
            "Viscosity (Pa.s)"
        ]
    )

    parser_check[
        "Stress difference (%)"
    ] = (
        100.0
        * (
            parser_check[
                "Calculated stress (Pa)"
            ]
            - parser_check[
                "Shear stress (Pa)"
            ]
        )
        / parser_check[
            "Shear stress (Pa)"
        ]
    )

    st.dataframe(
        parser_check,
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# POWER-LAW RESIDUALS
# ============================================================

with st.expander(
    "Power-law residuals"
):

    residual_data = (
        data.copy()
    )

    residual_data[
        "Fitted stress (Pa)"
    ] = (
        power_predicted
    )

    residual_data[
        "Residual (Pa)"
    ] = (
        stress
        - power_predicted
    )

    residual_data[
        "Relative residual (%)"
    ] = (
        100.0
        * (
            stress
            - power_predicted
        )
        / stress
    )

    st.dataframe(
        residual_data,
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# DOWNLOAD PROCESSED DATA
# ============================================================

csv_bytes = (
    data
    .to_csv(
        index=False
    )
    .encode(
        "utf-8"
    )
)

st.download_button(
    label=(
        "Download processed data as CSV"
    ),
    data=csv_bytes,
    file_name=(
        "viscometry_processed_data.csv"
    ),
    mime="text/csv",
)
