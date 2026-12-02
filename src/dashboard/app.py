
# ============================================================
# PRJ_698
# Integrated Smart City Infrastructure Monitoring
# and Urban Analytics Platform
#
# Streamlit Dashboard
# ============================================================

from pathlib import Path
import math
import os

import streamlit as st
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(
    os.getenv(
        "PRJ_698_DATA",
        str(PROJECT_ROOT.parent / "PRJ_698_DATA")
    )
)

TRAFFIC_FEATURES_FILE = (
    DATA_ROOT / "traffic" / "processed" / "traffic_features.csv"
)

TRAFFIC_PREDICTIONS_FILE = (
    DATA_ROOT / "traffic" / "predictions" / "traffic_predictions.csv"
)

ROAD_DAMAGE_RESULTS_FILE = (
    DATA_ROOT / "rdd_small" / "analysis" / "road_damage_results.csv"
)

ROAD_DAMAGE_SUMMARY_FILE = (
    DATA_ROOT / "integration" / "road_damage_summary.csv"
)

ANNOTATED_IMAGES_DIR = (
    DATA_ROOT / "rdd_small" / "predictions" / "annotated"
)

TRAFFIC_SUMMARY_FILE = (
    DATA_ROOT / "integration" / "traffic_summary.csv"
)

PROJECT_SUMMARY_FILE = (
    DATA_ROOT / "integration" / "project_summary.csv"
)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart City Analytics | PRJ_698",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.05rem;
        color: #777777;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.5rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 0.8rem;
    }

    .info-box {
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #dddddd;
        margin-bottom: 1rem;
    }

    .footer {
        text-align: center;
        color: #777777;
        font-size: 0.85rem;
        padding-top: 2rem;
        padding-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def load_csv(file_path):
    """Load a CSV safely, returning an empty DataFrame on failure."""

    if not file_path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(file_path)

    except Exception as error:
        st.error(f"Could not read file: {file_path}")
        st.error(str(error))
        return pd.DataFrame()


def calculate_prediction_error(data):
    """Calculate absolute prediction error when possible."""

    data = data.copy()

    if (
        "PredictionError" not in data.columns
        and "Vehicles" in data.columns
        and "PredictedVehicles" in data.columns
    ):
        actual = pd.to_numeric(
            data["Vehicles"], errors="coerce"
        )

        predicted = pd.to_numeric(
            data["PredictedVehicles"], errors="coerce"
        )

        data["PredictionError"] = (
            actual - predicted
        ).abs()

    return data


def calculate_prediction_metrics(data):
    """Calculate MAE, RMSE and R² from actual and predicted values."""

    required_columns = {
        "Vehicles",
        "PredictedVehicles",
    }

    if not required_columns.issubset(data.columns):
        return None, None, None

    actual = pd.to_numeric(
        data["Vehicles"], errors="coerce"
    )

    predicted = pd.to_numeric(
        data["PredictedVehicles"], errors="coerce"
    )

    valid = pd.DataFrame({
        "actual": actual,
        "predicted": predicted,
    }).dropna()

    if valid.empty:
        return None, None, None

    errors = valid["actual"] - valid["predicted"]

    mae = errors.abs().mean()

    rmse = math.sqrt(
        (errors ** 2).mean()
    )

    denominator = (
        (valid["actual"] - valid["actual"].mean()) ** 2
    ).sum()

    if denominator == 0:
        r2 = None
    else:
        r2 = 1 - (
            (errors ** 2).sum() / denominator
        )

    return mae, rmse, r2


def prepare_traffic_data(data):
    """Convert traffic columns to usable numeric types."""

    data = data.copy()

    for column in [
        "Vehicles",
        "Junction",
        "Hour",
        "IsWeekend",
        "IsPeakHour",
    ]:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column], errors="coerce"
            )

    return data


def prepare_road_data(data):
    """Clean road-damage categories and confidence values."""

    data = data.copy()

    if "Confidence" in data.columns:
        data["Confidence"] = pd.to_numeric(
            data["Confidence"], errors="coerce"
        )

    if "DamageType" in data.columns:
        data["DamageType"] = (
            data["DamageType"].astype("string").str.strip()
        )

    return data


def get_confirmed_damage_candidates(data):
    """
    Return records labelled as suspected damage.

    These are model detections, not confirmed physical defects.
    """

    if "DamageType" not in data.columns:
        return data.iloc[0:0].copy()

    categories = data["DamageType"].astype("string").str.lower()

    return data[
        data["DamageType"].notna()
        & (categories != "no damage")
        & (categories != "")
    ].copy()


def display_page_title(title, subtitle):
    """Display a consistent page title and subtitle."""

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 5. LOAD DATA
# ============================================================

traffic_data = prepare_traffic_data(
    load_csv(TRAFFIC_FEATURES_FILE)
)

prediction_data = load_csv(
    TRAFFIC_PREDICTIONS_FILE
)

prediction_data = calculate_prediction_error(
    prediction_data
)

prediction_data = prepare_traffic_data(
    prediction_data
)

road_data = prepare_road_data(
    load_csv(ROAD_DAMAGE_RESULTS_FILE)
)

road_summary = load_csv(
    ROAD_DAMAGE_SUMMARY_FILE
)

traffic_summary = load_csv(
    TRAFFIC_SUMMARY_FILE
)

project_summary = load_csv(
    PROJECT_SUMMARY_FILE
)


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🏙️ PRJ_698")

st.sidebar.markdown("### Smart City Monitoring")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Traffic Analytics",
        "Traffic Prediction",
        "Road Damage Detection",
        "Integrated Insights",
    ],
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Integrated Smart City Infrastructure "
    "Monitoring and Urban Analytics Platform"
)

st.sidebar.caption(
    "SDG 11 — Sustainable Cities and Communities"
)


# ============================================================
# 7. OVERVIEW
# ============================================================

if page == "Overview":

    display_page_title(
        "🏙️ Integrated Smart City Infrastructure Monitoring",
        "Traffic Analytics • Traffic Prediction • Road Damage Detection",
    )

    st.write(
        """
        This project combines traffic analytics, machine-learning-based
        traffic prediction, and AI-based road-damage detection into a
        unified smart-city monitoring platform.
        """
    )

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True,
    )

    traffic_records = len(traffic_data)
    road_records = len(road_data)

    junction_count = (
        traffic_data["Junction"].nunique()
        if "Junction" in traffic_data.columns
        else 0
    )

    average_error = None

    if "PredictionError" in prediction_data.columns:
        average_error = pd.to_numeric(
            prediction_data["PredictionError"],
            errors="coerce",
        ).mean()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("🚗 Traffic Records", f"{traffic_records:,}")

    with col2:
        st.metric("🛣️ Road Analysis Records", f"{road_records:,}")

    with col3:
        st.metric("📍 Junctions", f"{junction_count:,}")

    with col4:
        st.metric(
            "🎯 Avg Prediction Error",
            f"{average_error:.2f}"
            if pd.notna(average_error)
            else "N/A",
        )

    st.markdown("---")

    st.subheader("Project Summary")

    if not project_summary.empty:
        st.dataframe(
            project_summary,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Project summary file was not found.")

    st.markdown("---")

    st.subheader("System Capabilities")

    st.markdown(
        """
        **1. Traffic Analytics**

        Analyzes vehicle counts and traffic patterns by junction,
        hour, day type, and traffic level.

        **2. Traffic Prediction**

        Evaluates Random Forest traffic predictions against observed
        vehicle counts using MAE, RMSE, and R².

        **3. Road Damage Detection**

        Uses YOLO-based computer vision to generate preliminary
        road-damage detections from road images.

        **4. Integrated Insights**

        Presents traffic hotspots, prediction performance, damage
        detection summaries, and recommended investigation priorities.
        """
    )

    st.info(
        "Road-damage detections are preliminary model outputs and "
        "require image review before being treated as confirmed defects."
    )


# ============================================================
# 8. TRAFFIC ANALYTICS
# ============================================================

elif page == "Traffic Analytics":

    display_page_title(
        "🚗 Traffic Analytics",
        "Explore traffic patterns across the monitored junctions.",
    )

    if traffic_data.empty:

        st.error("Traffic data could not be loaded.")

    elif not {"Vehicles", "Junction"}.issubset(
        traffic_data.columns
    ):

        st.error(
            "Traffic data must contain Junction and Vehicles columns."
        )

    else:

        junctions = sorted(
            traffic_data["Junction"].dropna().unique().tolist()
        )

        selected_junction = st.selectbox(
            "Select Junction",
            ["All Junctions"] + junctions,
            key="traffic_junction_selector",
        )

        if selected_junction == "All Junctions":
            selected_data = traffic_data.copy()
        else:
            selected_data = traffic_data[
                traffic_data["Junction"] == selected_junction
            ].copy()

        vehicle_values = pd.to_numeric(
            selected_data["Vehicles"],
            errors="coerce",
        ).dropna()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Average Vehicles",
                f"{vehicle_values.mean():.2f}"
                if not vehicle_values.empty
                else "N/A",
            )

        with col2:
            st.metric(
                "Maximum Vehicles",
                f"{vehicle_values.max():.0f}"
                if not vehicle_values.empty
                else "N/A",
            )

        with col3:
            st.metric(
                "Minimum Vehicles",
                f"{vehicle_values.min():.0f}"
                if not vehicle_values.empty
                else "N/A",
            )

        st.markdown("---")

        # Hourly traffic pattern
        st.subheader("⏰ Hourly Traffic Pattern")

        if "Hour" in selected_data.columns:

            hourly = (
                selected_data.dropna(subset=["Hour", "Vehicles"])
                .groupby("Hour")["Vehicles"]
                .mean()
                .sort_index()
            )

            if not hourly.empty:
                st.line_chart(hourly)
            else:
                st.info("No valid hourly traffic values are available.")

        # Average traffic by junction
        st.subheader("📍 Average Traffic by Junction")

        junction_average = (
            traffic_data.dropna(subset=["Junction", "Vehicles"])
            .groupby("Junction")["Vehicles"]
            .mean()
            .sort_index()
        )

        if not junction_average.empty:
            st.bar_chart(junction_average)

        # Weekday versus weekend
        st.subheader("📅 Weekday vs Weekend")

        if "IsWeekend" in selected_data.columns:

            weekend_data = selected_data.copy()

            weekend_data["DayType"] = weekend_data[
                "IsWeekend"
            ].map({
                0: "Weekday",
                1: "Weekend",
            })

            day_type_average = (
                weekend_data.dropna(subset=["DayType", "Vehicles"])
                .groupby("DayType")["Vehicles"]
                .mean()
            )

            if not day_type_average.empty:
                st.bar_chart(day_type_average)
            else:
                st.info("No weekday/weekend data is available.")

        # Traffic levels
        st.subheader("🚦 Traffic Level Distribution")

        if "TrafficLevel" in selected_data.columns:

            level_counts = (
                selected_data["TrafficLevel"]
                .value_counts()
            )

            if not level_counts.empty:
                st.bar_chart(level_counts)

        # Data preview
        with st.expander("View Traffic Data"):

            st.dataframe(
                selected_data.head(500),
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# 9. TRAFFIC PREDICTION
# ============================================================

elif page == "Traffic Prediction":

    display_page_title(
        "🤖 Traffic Prediction",
        "Compare observed traffic with Random Forest predictions.",
    )

    if prediction_data.empty:

        st.error("Traffic prediction data could not be loaded.")

    elif not {
        "Vehicles",
        "PredictedVehicles",
    }.issubset(prediction_data.columns):

        st.error(
            "The prediction file must contain Vehicles and "
            "PredictedVehicles columns."
        )

    else:

        mae, rmse, r2 = calculate_prediction_metrics(
            prediction_data
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "MAE",
                f"{mae:.2f}" if mae is not None else "N/A",
            )

        with col2:
            st.metric(
                "RMSE",
                f"{rmse:.2f}" if rmse is not None else "N/A",
            )

        with col3:
            st.metric(
                "R²",
                f"{r2:.3f}" if r2 is not None else "N/A",
            )

        st.markdown("---")

        if "Junction" in prediction_data.columns:

            prediction_junctions = sorted(
                prediction_data["Junction"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_junction = st.selectbox(
                "Select Junction",
                ["All Junctions"] + prediction_junctions,
                key="prediction_junction_selector",
            )

            if selected_junction == "All Junctions":
                prediction_view = prediction_data.copy()
            else:
                prediction_view = prediction_data[
                    prediction_data["Junction"] == selected_junction
                ].copy()

        else:
            prediction_view = prediction_data.copy()

        st.subheader("📈 Actual vs Predicted Traffic")

        chart_data = prediction_view[
            ["Vehicles", "PredictedVehicles"]
        ].copy()

        chart_data["Vehicles"] = pd.to_numeric(
            chart_data["Vehicles"], errors="coerce"
        )

        chart_data["PredictedVehicles"] = pd.to_numeric(
            chart_data["PredictedVehicles"], errors="coerce"
        )

        chart_data = chart_data.dropna().head(1000)

        chart_data.columns = ["Actual", "Predicted"]

        if not chart_data.empty:
            st.line_chart(chart_data)
        else:
            st.info("No valid actual/predicted values are available.")

        st.subheader("🎯 Prediction Error")

        if "PredictionError" in prediction_view.columns:

            error_data = pd.to_numeric(
                prediction_view["PredictionError"],
                errors="coerce",
            )

            average_error = error_data.mean()

            st.metric(
                "Average Absolute Error",
                f"{average_error:.2f} vehicles"
                if pd.notna(average_error)
                else "N/A",
            )

            if error_data.notna().any():
                st.line_chart(
                    error_data.dropna().head(1000).reset_index(drop=True)
                )

        else:
            st.info("Prediction error could not be calculated.")

        with st.expander("View Prediction Results"):

            st.dataframe(
                prediction_view.head(500),
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# 10. ROAD DAMAGE DETECTION
# ============================================================

elif page == "Road Damage Detection":

    display_page_title(
        "🛣️ Road Damage Detection",
        "Review YOLO-based road infrastructure detection results.",
    )

    if road_data.empty:

        st.error("Road damage results could not be loaded.")

    elif "DamageType" not in road_data.columns:

        st.error("The road results file does not contain DamageType.")

    else:

        damage_candidates = get_confirmed_damage_candidates(
            road_data
        )

        total_records = len(road_data)
        detected_records = len(damage_candidates)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Road Analysis Records", f"{total_records:,}")

        with col2:
            st.metric(
                "Suspected Damage Records",
                f"{detected_records:,}",
            )

        with col3:

            unique_images = (
                damage_candidates["Image"].nunique()
                if "Image" in damage_candidates.columns
                else 0
            )

            st.metric(
                "Images with Suspected Damage",
                f"{unique_images:,}",
            )

        st.caption(
            "Detection records can include multiple predictions for one "
            "image. These counts do not represent confirmed damaged roads."
        )

        st.markdown("---")

        # Damage distribution
        st.subheader("🔎 Damage Type Distribution")

        if not damage_candidates.empty:

            damage_counts = (
                damage_candidates["DamageType"]
                .value_counts()
            )

            st.bar_chart(damage_counts)

        else:
            st.info("No suspected damage records were found.")

        # Confidence analysis
        if (
            "Confidence" in damage_candidates.columns
            and not damage_candidates.empty
        ):

            st.subheader("🎯 Detection Confidence by Category")

            confidence_data = damage_candidates.copy()

            confidence_chart = (
                confidence_data.dropna(subset=["Confidence"])
                .groupby("DamageType")["Confidence"]
                .mean()
                .sort_values(ascending=False)
            )

            if not confidence_chart.empty:
                st.bar_chart(confidence_chart)

        # Detection results
        st.subheader("📋 Detection Results")

        st.dataframe(
            road_data,
            use_container_width=True,
            hide_index=True,
        )

        # Annotated image viewer
        st.subheader("🖼️ Annotated Road Images")

        if ANNOTATED_IMAGES_DIR.exists():

            image_files = sorted([
                file
                for file in ANNOTATED_IMAGES_DIR.iterdir()
                if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ])

            if image_files:

                selected_image_name = st.selectbox(
                    "Select an annotated image",
                    [file.name for file in image_files],
                    key="annotated_image_selector",
                )

                selected_image = (
                    ANNOTATED_IMAGES_DIR / selected_image_name
                )

                st.image(
                    str(selected_image),
                    caption=selected_image_name,
                    use_container_width=True,
                )

            else:
                st.info("No annotated images were found.")

        else:
            st.info("The annotated image folder was not found.")

        st.warning(
            "Model outputs are preliminary. Review the source image and "
            "validate detections before drawing conclusions about actual "
            "road conditions."
        )


# ============================================================
# 11. INTEGRATED INSIGHTS
# ============================================================

elif page == "Integrated Insights":

    display_page_title(
        "🔗 Integrated Smart City Insights",
        "Turn traffic patterns and road-image detections into "
        "evidence-based investigation priorities.",
    )

    # --------------------------------------------------------
    # A. Traffic hotspot analysis
    # --------------------------------------------------------

    st.subheader("🚗 Traffic Hotspot Analysis")

    junction_stats = pd.DataFrame()
    hourly_stats = pd.DataFrame()

    if (
        not traffic_data.empty
        and {"Junction", "Vehicles"}.issubset(traffic_data.columns)
    ):

        valid_traffic = traffic_data.dropna(
            subset=["Junction", "Vehicles"]
        ).copy()

        if not valid_traffic.empty:

            junction_stats = (
                valid_traffic.groupby("Junction")["Vehicles"]
                .agg(
                    AverageVehicles="mean",
                    MaximumVehicles="max",
                    Records="count",
                )
                .reset_index()
                .sort_values(
                    "AverageVehicles",
                    ascending=False,
                )
            )

            highest_junction = junction_stats.iloc[0]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Highest Average Traffic",
                    f"Junction {highest_junction['Junction']}",
                )

            with col2:
                st.metric(
                    "Average Vehicles",
                    f"{highest_junction['AverageVehicles']:.2f}",
                )

            with col3:
                st.metric(
                    "Maximum Vehicles",
                    f"{highest_junction['MaximumVehicles']:.0f}",
                )

            st.markdown("**Junction ranking**")

            st.dataframe(
                junction_stats.round(2),
                use_container_width=True,
                hide_index=True,
            )

            st.bar_chart(
                junction_stats.set_index("Junction")[
                    "AverageVehicles"
                ]
            )

            if "Hour" in valid_traffic.columns:

                hourly_stats = (
                    valid_traffic.dropna(subset=["Hour"])
                    .groupby("Hour")["Vehicles"]
                    .mean()
                    .reset_index(name="AverageVehicles")
                    .sort_values("AverageVehicles", ascending=False)
                )

                if not hourly_stats.empty:

                    busiest_hour = hourly_stats.iloc[0]

                    st.markdown("**Busiest hour of day**")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Hour",
                            f"{int(busiest_hour['Hour']):02d}:00",
                        )

                    with col2:
                        st.metric(
                            "Average Vehicles",
                            f"{busiest_hour['AverageVehicles']:.2f}",
                        )

                    st.line_chart(
                        hourly_stats.sort_values("Hour").set_index("Hour")[
                            "AverageVehicles"
                        ]
                    )

        else:
            st.info("No valid traffic records are available.")

    else:
        st.info(
            "Traffic hotspot analysis requires Junction and Vehicles columns."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # B. Road infrastructure analysis
    # --------------------------------------------------------

    st.subheader("🛣️ Road Infrastructure Analysis")

    damage_candidates = get_confirmed_damage_candidates(
        road_data
    )

    damage_stats = pd.DataFrame()

    if not damage_candidates.empty:

        damage_stats = (
            damage_candidates.groupby("DamageType")
            .agg(
                DetectionRecords=("DamageType", "size"),
                AverageConfidence=("Confidence", "mean"),
                MaximumConfidence=("Confidence", "max"),
            )
            .reset_index()
            .sort_values(
                "DetectionRecords",
                ascending=False,
            )
        )

        most_common = damage_stats.iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Most Common Category",
                str(most_common["DamageType"])
                .replace("_", " ")
                .title(),
            )

        with col2:
            st.metric(
                "Detection Records",
                f"{int(most_common['DetectionRecords']):,}",
            )

        with col3:

            average_confidence = most_common["AverageConfidence"]

            st.metric(
                "Average Confidence",
                f"{average_confidence:.3f}"
                if pd.notna(average_confidence)
                else "N/A",
            )

        st.markdown("**Detection summary by category**")

        st.dataframe(
            damage_stats.round(3),
            use_container_width=True,
            hide_index=True,
        )

        st.bar_chart(
            damage_stats.set_index("DamageType")["DetectionRecords"]
        )

        st.caption(
            "Category counts are model detection records, not a count of "
            "unique damaged roads. Confidence is not proof of correctness."
        )

    else:
        st.info(
            "No suspected road-damage records are available for analysis."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # --------------------------------------------------------
    # COMBINED SYSTEM FINDINGS
    # --------------------------------------------------------

    st.subheader("Combined System Findings & Action Priorities")

    total_detections = (
        int(damage_stats["DetectionRecords"].sum())
        if not damage_stats.empty
        else 0
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric("Traffic Junctions Analysed", len(junction_stats))

    with metric2:
        st.metric("Road-Damage Detections", f"{total_detections:,}")

    with metric3:
        st.metric(
            "Damage Categories Detected",
            damage_stats["DamageType"].nunique()
            if not damage_stats.empty else 0,
        )

    st.markdown("#### Evidence-based investigation priorities")

    if not junction_stats.empty:
        top_junctions = junction_stats.head(3)

        st.markdown(
            "**1. Traffic management:** Review the three highest-ranked "
            "junctions by average vehicle count."
        )

        for _, junction in top_junctions.iterrows():
            st.write(
                f"- Junction {junction['Junction']}: average "
                f"{junction['AverageVehicles']:.2f} vehicles per record; "
                f"maximum {junction['MaximumVehicles']:.0f}."
            )
    else:
        st.write(
            "- Traffic: obtain valid junction-level vehicle records "
            "before ranking traffic priorities."
        )

    if not damage_stats.empty:
        top_damage = damage_stats.iloc[0]
        category = str(top_damage["DamageType"]).replace("_", " ").title()

        st.markdown(
            f"**2. Road inspection:** Prioritize field verification of "
            f"{category}, the most frequently detected damage category "
            f"({int(top_damage['DetectionRecords'])} detection records)."
        )

        st.markdown(
            "**3. Model verification:** Review annotated images before "
            "confirming damage; automated detections may include errors."
        )
    else:
        st.write(
            "- Road infrastructure: review available images and generate "
            "valid detections before prioritizing inspections."
        )

    st.info(
        "Integration limitation: traffic records and road-damage images "
        "are not geographically linked. These findings combine evidence "
        "at the system level; they do not establish road damage at any "
        "specific traffic junction."
    )

    st.markdown("---")

    # C. Traffic prediction performance
    # --------------------------------------------------------

    st.subheader("🤖 Traffic Prediction Performance")

    mae, rmse, r2 = calculate_prediction_metrics(
        prediction_data
    )

    if mae is not None:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")

        with col2:
            st.metric("Root Mean Squared Error (RMSE)", f"{rmse:.2f}")

        with col3:
            st.metric(
                "R² Score",
                f"{r2:.3f}" if r2 is not None else "N/A",
            )

        st.caption(
            "MAE and RMSE are expressed in vehicle-count units. "
            "R² describes the fit on the available prediction records; "
            "it does not independently establish future performance."
        )

    else:

        st.info(
            "Prediction metrics are unavailable because valid actual "
            "and predicted vehicle values could not be calculated."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # D. Smart-city decision priorities
    # --------------------------------------------------------

    st.subheader("🧭 Smart City Decision Priorities")

    priority_rows = []

    # Traffic priority
    if not junction_stats.empty:

        top_junction = junction_stats.iloc[0]

        priority_rows.append({
            "Priority Area": (
                f"Junction {top_junction['Junction']}"
            ),
            "Evidence": (
                f"Highest average traffic: "
                f"{top_junction['AverageVehicles']:.2f} vehicles"
            ),
            "Recommended Action": (
                "Review traffic patterns and evaluate signal timing, "
                "congestion management, or additional monitoring."
            ),
            "Validation Needed": (
                "Compare with recent traffic observations and "
                "on-site conditions."
            ),
        })

    # Road-damage review priority
    if not damage_stats.empty:

        top_damage = damage_stats.iloc[0]

        priority_rows.append({
            "Priority Area": (
                str(top_damage["DamageType"])
                .replace("_", " ")
                .title()
            ),
            "Evidence": (
                f"{int(top_damage['DetectionRecords'])} detection records"
            ),
            "Recommended Action": (
                "Review the associated images and verify suspected "
                "damage before planning maintenance."
            ),
            "Validation Needed": (
                "Manual image inspection and, where appropriate, "
                "physical road inspection."
            ),
        })

    # Prediction-model priority
    if mae is not None:

        priority_rows.append({
            "Priority Area": "Traffic prediction model",
            "Evidence": f"MAE = {mae:.2f} vehicles",
            "Recommended Action": (
                "Compare predictions with a held-out test set and "
                "investigate large prediction errors."
            ),
            "Validation Needed": (
                "Confirm evaluation methodology and test-set separation."
            ),
        })

    if priority_rows:

        priority_table = pd.DataFrame(priority_rows)

        st.dataframe(
            priority_table,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Priority recommendations will appear when valid traffic, "
            "road-detection, or prediction results are available."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # E. Data integration status
    # --------------------------------------------------------

    st.subheader("🔗 Data Integration Status")

    integration_status = pd.DataFrame([
        {
            "Component": "Traffic analytics",
            "Available": not traffic_data.empty,
            "Data Source": str(TRAFFIC_FEATURES_FILE),
        },
        {
            "Component": "Traffic predictions",
            "Available": not prediction_data.empty,
            "Data Source": str(TRAFFIC_PREDICTIONS_FILE),
        },
        {
            "Component": "Road-damage detections",
            "Available": not road_data.empty,
            "Data Source": str(ROAD_DAMAGE_RESULTS_FILE),
        },
        {
            "Component": "Road-damage summary",
            "Available": not road_summary.empty,
            "Data Source": str(ROAD_DAMAGE_SUMMARY_FILE),
        },
    ])

    st.dataframe(
        integration_status,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "Important limitation: the available traffic data uses junction "
        "identifiers, while the road-damage results identify images. "
        "Because a verified shared geographic identifier is not available "
        "in these files, this dashboard does not claim that a particular "
        "traffic hotspot contains a detected road defect. Road-damage "
        "outputs are preliminary and must be verified."
    )

    # --------------------------------------------------------
    # F. Overall project summary
    # --------------------------------------------------------

    st.subheader("📊 Overall Project Summary")

    if not project_summary.empty:

        st.dataframe(
            project_summary,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info("Project summary file was not found.")

    # --------------------------------------------------------
    # G. Project workflow
    # --------------------------------------------------------

    st.subheader("🔄 Project Workflow")

    st.markdown(
        """
        **Traffic pipeline**

        Traffic Data → Data Processing → Feature Engineering
        → Traffic Analytics → Random Forest Prediction

        **Road-monitoring pipeline**

        Road Images → YOLO Inference → Damage Categories
        → Confidence Analysis → Image Verification

        **Analytics layer**

        Traffic Findings + Road Detection Findings
        → Evidence-Based Priority Assessment
        → Streamlit Dashboard
        """
    )


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="footer">'
    'PRJ_698 — Integrated Smart City Infrastructure Monitoring '
    'and Urban Analytics Platform<br>'
    'SDG 11 — Sustainable Cities and Communities'
    '</div>',
    unsafe_allow_html=True,
)
