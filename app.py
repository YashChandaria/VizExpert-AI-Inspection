
import sys
import json
import subprocess
import pandas as pd
import streamlit as st

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="VizInspect | Assembly Inspection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

COLORS = {
    "PRESENT": "#16a34a",
    "ABSENT": "#dc2626",
    "UNCERTAIN": "#d97706",
    "NOT_VISIBLE": "#64748b"
}

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 32px;
}

.main-title {
    font-size: 38px;
    font-weight: 750;
    letter-spacing: -1px;
}

.subtitle {
    color: #84909f;
    font-size: 16px;
    margin-bottom: 24px;
}

</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_csv(path, modified_time):
    return pd.read_csv(path)


def read_csv(path):
    return load_csv(
        str(path),
        path.stat().st_mtime_ns
    )


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def display_image(path, caption=None):

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            width="stretch"
        )

    else:

        st.warning(
            f"Image unavailable: {path.name}"
        )


def style_status(value):

    color = COLORS.get(value)

    if color:

        return (
            f"color: {color}; "
            "font-weight: bold;"
        )

    return ""


def run_pipeline():

    modules = [
        (
            "Component feature matching",
            "src.feature_matching"
        ),
        (
            "Component classification",
            "src.part_detection"
        ),
        (
            "Inspection visualization",
            "src.visualization"
        )
    ]

    progress = st.progress(0)
    status = st.empty()

    for index, (name, module) in enumerate(modules):

        status.info(f"Running: {name}")

        result = subprocess.run(
            [sys.executable, "-m", module],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        with st.expander(
            f"{name} — execution logs"
        ):

            st.code(
                result.stdout or "No output"
            )

            if result.stderr:
                st.code(result.stderr)

        if result.returncode != 0:

            status.error(
                f"Pipeline failed at: {name}"
            )

            return False

        progress.progress(
            (index + 1) / len(modules)
        )

    st.cache_data.clear()

    status.success(
        "Inspection pipeline completed successfully."
    )

    return True


# ---------------------------------------
# SIDEBAR
# ---------------------------------------

with st.sidebar:

    st.title("🔍 VizInspect")

    st.caption(
        "CAD-to-Real Assembly Inspection"
    )

    st.divider()

    st.subheader("Inspection Configuration")

    summary_path = (
        OUTPUT_DIR
        / "overall_inspection_summary.csv"
    )

    if not summary_path.exists():

        st.error(
            "Inspection results not found."
        )

        st.code(
            "python -m src.part_detection"
        )

        st.stop()

    overall_summary = read_csv(summary_path)

    available_cases = sorted(
        overall_summary["test_case"]
        .unique()
        .tolist()
    )

    selected_case = st.selectbox(
        "Select test case",
        available_cases
    )

    available_images = (
        overall_summary[
            overall_summary["test_case"]
            == selected_case
        ]["image"]
        .tolist()
    )

    selected_image = st.selectbox(
        "Select real image",
        available_images
    )

    st.divider()

    st.subheader("Display Settings")

    show_scores = st.checkbox(
        "Show similarity scores",
        value=True
    )

    st.divider()

    st.subheader("Inspection Pipeline")

    rerun_pipeline = st.button(
        "Run Inspection Pipeline",
        type="primary",
        width="stretch"
    )

    st.caption(
        "Reprocesses all supplied test images "
        "using existing refined masks and registration."
    )

    st.divider()

    st.caption(
        "VizExpert AI Developer Intern Assignment"
    )

    st.caption(
        "Developed by Yash Chandaria"
    )


# ---------------------------------------
# MAIN HEADER
# ---------------------------------------

st.markdown(
    '<div class="main-title">VizInspect</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent CAD-to-Real Assembly Inspection System'
    '</div>',
    unsafe_allow_html=True
)

if rerun_pipeline:

    with st.expander(
        "Pipeline execution",
        expanded=True
    ):

        completed = run_pipeline()

    if not completed:
        st.stop()

    st.rerun()


# ---------------------------------------
# LOAD SELECTED INSPECTION
# ---------------------------------------

image_stem = Path(selected_image).stem

case_dir = DATA_DIR / selected_case

inspection_dir = (
    OUTPUT_DIR
    / selected_case
    / "inspection"
    / image_stem
)

visualization_dir = (
    OUTPUT_DIR
    / selected_case
    / "visualization"
    / image_stem
)

feature_dir = (
    OUTPUT_DIR
    / selected_case
    / "feature_matching"
    / image_stem
)

report_path = (
    inspection_dir
    / "inspection_report.csv"
)

summary_file = (
    inspection_dir
    / "inspection_summary.json"
)

if not report_path.exists() or not summary_file.exists():

    st.error(
        "Inspection report is missing."
    )

    st.stop()

report = read_csv(report_path)
summary = load_json(summary_file)

st.caption(
    f"Dataset: {selected_case} | "
    f"Image: {selected_image}"
)

inspection_mode = (
    "Reference-Based Inspection"
    if selected_case == "TestCase1"
    else "CAD-Based Inspection"
)

st.caption(
    f"Inspection Mode: {inspection_mode}"
)

if summary.get("is_self_comparison", False):

    st.info(
        "This image is the reference itself. "
        "Its results are not independent validation."
    )


# ---------------------------------------
# ASSEMBLY STATUS
# ---------------------------------------

assembly_status = summary["assembly_status"]

if assembly_status == "FAIL":

    st.error(
        f"ASSEMBLY FAIL — "
        f"{summary['absent']} component(s) "
        "classified as absent."
    )

elif assembly_status == "PASS":

    st.success(
        "ASSEMBLY PASS — "
        "All expected components classified as present."
    )

else:

    st.warning(
        "REVIEW REQUIRED — Some components "
        "cannot be verified reliably."
    )


# ---------------------------------------
# METRICS
# ---------------------------------------

cols = st.columns(5)

metrics = [
    ("Total Components", summary["total_components"]),
    ("Present", summary["present"]),
    ("Absent", summary["absent"]),
    ("Uncertain", summary["uncertain"]),
    ("Not Visible", summary["not_visible"])
]

for col, (label, value) in zip(cols, metrics):

    col.metric(label, value)

st.write("")

coverage = summary["classification_coverage"]

st.write(
    f"**Classification Coverage: {coverage:.2f}%**"
)

st.progress(
    min(1.0, max(0.0, coverage / 100))
)

st.caption(
    "Coverage measures the proportion of components "
    "receiving definite present/absent predictions. "
    "It is not model accuracy."
)


# ---------------------------------------
# APPLICATION TABS
# ---------------------------------------

(
    inspection_tab,
    components_tab,
    analysis_tab,
    reports_tab,
    about_tab
) = st.tabs([
    "Visual Inspection",
    "Component Analysis",
    "Statistics",
    "Download Reports",
    "About System"
])


# ---------------------------------------
# TAB 1: VISUAL INSPECTION
# ---------------------------------------

with inspection_tab:

    st.subheader("Assembly Comparison")

    display_mode = st.radio(
        "Visualization mode",
        [
            "Annotated Comparison",
            "Original Images",
            "Missing Components",
            "Present Components",
            "Complete Dashboard"
        ],
        horizontal=True
    )

    if display_mode == "Annotated Comparison":

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**CAD Reference**")

            display_image(
                visualization_dir
                / "cad_annotated.png"
            )

        with col2:

            st.markdown("**Real Inspection**")

            display_image(
                visualization_dir
                / "real_annotated.png"
            )

    elif display_mode == "Original Images":

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                case_dir / "FG_00.png",
                "Original CAD Model"
            )

        with col2:

            display_image(
                case_dir / selected_image,
                "Original Real Image"
            )

    elif display_mode == "Missing Components":

        if summary["absent"] == 0:

            st.info(
                "No components classified as absent. "
                "Uncertain components may still require review."
            )

        display_image(
            visualization_dir / "missing_parts.png",
            "Expected locations of absent components"
        )

    elif display_mode == "Present Components":

        display_image(
            visualization_dir / "present_parts.png",
            "Components classified as present"
        )

    else:

        display_image(
            visualization_dir
            / "inspection_dashboard.png"
        )

    st.caption(
        "🟢 Present | 🔴 Absent | "
        "🟠 Uncertain | ⚪ Not visible"
    )

    st.caption(
        "Highlights represent projected CAD regions. "
        "Unreliable mask regions are omitted."
    )

    st.divider()

    st.subheader("Detected Missing Components")

    absent_parts = report[
        report["status"] == "ABSENT"
    ]

    if absent_parts.empty:

        st.info(
            "No missing components detected."
        )

    else:

        for _, row in absent_parts.iterrows():

            with st.container(border=True):

                st.error(
                    f"ID {int(row['part_id'])} — "
                    f"{row['part_name']}"
                )

                if pd.notna(row["inspection_score"]):

                    st.write(
                        "Similarity:",
                        f"{row['inspection_score']:.4f}"
                    )

                st.caption(row["reason"])

                comparison_path = (
                    feature_dir
                    / "comparisons"
                    / f"part_{int(row['part_id']):02d}.png"
                )

                display_image(comparison_path)


# ---------------------------------------
# TAB 2: COMPONENT ANALYSIS
# ---------------------------------------

with components_tab:

    st.subheader("Component Inspection Report")

    filter_col, search_col = st.columns(2)

    with filter_col:

        selected_statuses = st.multiselect(
            "Filter by status",
            [
                "PRESENT",
                "ABSENT",
                "UNCERTAIN",
                "NOT_VISIBLE"
            ],
            default=[
                "PRESENT",
                "ABSENT",
                "UNCERTAIN",
                "NOT_VISIBLE"
            ]
        )

    with search_col:

        search_query = st.text_input(
            "Search component name or ID"
        )

    filtered_report = report[
        report["status"].isin(
            selected_statuses
        )
    ].copy()

    if search_query:

        filtered_report = filtered_report[
            filtered_report["part_name"]
            .str.contains(
                search_query,
                case=False,
                regex=False,
                na=False
            )
            |
            filtered_report["part_id"]
            .astype(str)
            .str.contains(
                search_query,
                regex=False
            )
        ]

    columns = [
        "part_id",
        "part_name",
        "status",
        "quality",
        "reason"
    ]

    if show_scores:

        columns.insert(
            3,
            "inspection_score"
        )

    display_report = filtered_report[
        columns
    ].copy()

    if "inspection_score" in display_report:

        display_report[
            "inspection_score"
        ] = display_report[
            "inspection_score"
        ].round(4)

    styled_report = display_report.style.map(
        style_status,
        subset=["status"]
    )

    st.dataframe(
        styled_report,
        width="stretch",
        hide_index=True
    )

    st.caption(
        f"Showing {len(filtered_report)} "
        f"of {len(report)} components"
    )

    st.divider()

    st.subheader("Individual Component Inspector")

    part_options = {
        int(row["part_id"]): (
            f"ID {int(row['part_id'])} — "
            f"{row['part_name']}"
        )
        for _, row in report.iterrows()
    }

    selected_part = st.selectbox(
        "Select component",
        list(part_options.keys()),
        format_func=lambda x: part_options[x]
    )

    part = report[
        report["part_id"] == selected_part
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Component Status",
        part["status"]
    )

    score = part["inspection_score"]

    col2.metric(
        "Similarity Score",
        f"{score:.4f}"
        if pd.notna(score)
        else "N/A"
    )

    col3.metric(
        "Mask Quality",
        part["quality"]
    )

    st.info(part["reason"])

    comparison_path = (
        feature_dir
        / "comparisons"
        / f"part_{selected_part:02d}.png"
    )

    if comparison_path.exists():

        display_image(
            comparison_path,
            "Component-level visual comparison"
        )

    else:

        st.warning(
            "No reliable component crop is available."
        )

    feature_columns = [
        "cad_boundary",
        "cad_hog",
        "cad_gradient",
        "cad_score",
        "reference_ssim",
        "reference_hog",
        "reference_gradient",
        "reference_score",
        "edge_strength_ratio"
    ]

    feature_data = []

    for column in feature_columns:

        if column in part.index:

            value = part[column]

            if pd.notna(value):

                feature_data.append({
                    "Feature": column,
                    "Value": round(float(value), 4)
                })

    if feature_data:

        st.markdown("**Extracted Features**")

        st.dataframe(
            pd.DataFrame(feature_data),
            hide_index=True,
            width="stretch"
        )


# ---------------------------------------
# TAB 3: STATISTICS
# ---------------------------------------

with analysis_tab:

    st.subheader("Inspection Statistics")

    status_counts = pd.DataFrame({
        "Status": [
            "Present",
            "Absent",
            "Uncertain",
            "Not Visible"
        ],
        "Components": [
            summary["present"],
            summary["absent"],
            summary["uncertain"],
            summary["not_visible"]
        ]
    })

    st.bar_chart(
        status_counts,
        x="Status",
        y="Components"
    )

    st.subheader(
        "Component Similarity Distribution"
    )

    scored_parts = report[
        report["inspection_score"].notna()
    ].copy()

    if not scored_parts.empty:

        scored_parts["Component"] = (
            "ID "
            + scored_parts["part_id"].astype(str)
        )

        st.bar_chart(
            scored_parts,
            x="Component",
            y="inspection_score",
            color="status"
        )

    else:

        st.info(
            "No component similarity scores available."
        )

    st.subheader("All Image Inspection Results")

    st.dataframe(
        overall_summary,
        width="stretch",
        hide_index=True
    )

    comparison_data = overall_summary.copy()

    comparison_data["Inspection"] = (
        comparison_data["test_case"]
        + " / "
        + comparison_data["image"]
    )

    st.bar_chart(
        comparison_data,
        x="Inspection",
        y=[
            "present",
            "absent",
            "uncertain",
            "not_visible"
        ],
        stack=True
    )


# ---------------------------------------
# TAB 4: DOWNLOAD REPORTS
# ---------------------------------------

with reports_tab:

    st.subheader("Export Inspection Results")

    st.write(
        "Download the selected inspection results "
        "for documentation or further analysis."
    )

    downloadable_files = [
        (
            "Complete Inspection Report (CSV)",
            inspection_dir / "inspection_report.csv",
            "text/csv"
        ),
        (
            "Complete Inspection Report (JSON)",
            inspection_dir / "inspection_report.json",
            "application/json"
        ),
        (
            "Absent Components (CSV)",
            inspection_dir / "absent_parts.csv",
            "text/csv"
        ),
        (
            "Inspection Summary (JSON)",
            inspection_dir / "inspection_summary.json",
            "application/json"
        ),
        (
            "Annotated CAD Image",
            visualization_dir / "cad_annotated.png",
            "image/png"
        ),
        (
            "Annotated Real Image",
            visualization_dir / "real_annotated.png",
            "image/png"
        ),
        (
            "Missing Components Image",
            visualization_dir / "missing_parts.png",
            "image/png"
        ),
        (
            "Complete Inspection Dashboard",
            visualization_dir / "inspection_dashboard.png",
            "image/png"
        ),
        (
            "Overall Inspection Report",
            OUTPUT_DIR / "overall_inspection_report.csv",
            "text/csv"
        )
    ]

    for label, path, mime in downloadable_files:

        if path.exists():

            st.download_button(
                label=label,
                data=path.read_bytes(),
                file_name=(
                    f"{selected_case}_"
                    f"{image_stem}_"
                    f"{path.name}"
                ),
                mime=mime,
                key=str(path),
                width="stretch"
            )


# ---------------------------------------
# TAB 5: ABOUT SYSTEM
# ---------------------------------------

with about_tab:

    st.subheader("About VizInspect")

    st.markdown("""
    VizInspect is a computer vision-based assembly
    inspection system developed for the VizExpert
    AI Developer Intern assignment.

    ### Objective

    Identify whether expected CAD components
    are present or absent in physical assembly images.

    ### Methodology

    1. CAD mask decoding using stencil values.
    2. Component extraction and mask refinement.
    3. Image registration and alignment analysis.
    4. Component-level feature extraction.
    5. Reference-based or CAD-based classification.
    6. Visual highlighting and inspection reporting.

    ### Technologies

    - Python
    - OpenCV
    - NumPy
    - Pandas
    - Scikit-image
    - Streamlit

    ### Inspection Features

    - Structural Similarity Index (SSIM)
    - Histogram of Oriented Gradients (HOG)
    - Gradient similarity
    - Boundary similarity
    - Edge strength ratio

    ### Current Limitations

    - Occluded components cannot be verified
      from a single viewpoint.
    - Sparse masks may produce unreliable regions.
    - CAD and real image appearance may differ.
    - Similarity scores are not calibrated probabilities.
    - Classification thresholds require further validation.
    - The current application supports the supplied dataset
      and its preprocessed inspection files.
    """)

st.divider()

st.caption(
    "VizInspect | VizExpert AI Developer Intern Assignment "
    "| Computer Vision-Based Assembly Inspection"
)
