
import json
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

REFERENCE_PRESENT_THRESHOLD = 0.85
REFERENCE_ABSENT_THRESHOLD = 0.50
REFERENCE_EDGE_THRESHOLD = 0.15

CAD_PRESENT_THRESHOLD = 0.60
CAD_ABSENT_THRESHOLD = 0.48

CAD_PRESENT_BOUNDARY = 0.65
CAD_ABSENT_BOUNDARY = 0.45


def classify_component(row):

    quality = row["quality"]
    score = row["inspection_score"]

    if quality == "NOT_VISIBLE":

        return (
            "NOT_VISIBLE",
            "Component is not visible in the CAD mask"
        )

    if quality != "RELIABLE_CANDIDATE":

        return (
            "UNCERTAIN",
            f"Insufficient mask evidence: {quality}"
        )

    if pd.isna(score):

        return (
            "UNCERTAIN",
            "Similarity score unavailable"
        )

    if row["test_case"] == "TestCase1":

        edge_ratio = row["edge_strength_ratio"]

        if score >= REFERENCE_PRESENT_THRESHOLD:

            return (
                "PRESENT",
                "High similarity to reference image"
            )

        if (
            score <= REFERENCE_ABSENT_THRESHOLD
            and pd.notna(edge_ratio)
            and edge_ratio <= REFERENCE_EDGE_THRESHOLD
        ):

            return (
                "ABSENT",
                "Low similarity and loss of edge structure"
            )

        return (
            "UNCERTAIN",
            "Component appearance changed; "
            "absence not confirmed"
        )

    elif row["test_case"] == "TestCase2":

        boundary = row["cad_boundary"]

        if pd.isna(boundary):

            return (
                "UNCERTAIN",
                "Boundary similarity unavailable"
            )

        if (
            score >= CAD_PRESENT_THRESHOLD
            and boundary >= CAD_PRESENT_BOUNDARY
        ):

            return (
                "PRESENT",
                "Strong CAD shape and boundary agreement"
            )

        if (
            score <= CAD_ABSENT_THRESHOLD
            and boundary <= CAD_ABSENT_BOUNDARY
        ):

            return (
                "ABSENT",
                "Weak CAD shape and boundary agreement"
            )

        return (
            "UNCERTAIN",
            "Insufficient CAD matching evidence"
        )

    return (
        "UNCERTAIN",
        "Unsupported inspection mode"
    )


def generate_summary(report):

    total = len(report)

    present = int(
        (report["status"] == "PRESENT").sum()
    )

    absent = int(
        (report["status"] == "ABSENT").sum()
    )

    uncertain = int(
        (report["status"] == "UNCERTAIN").sum()
    )

    not_visible = int(
        (report["status"] == "NOT_VISIBLE").sum()
    )

    inspected = present + absent

    coverage = (
        inspected / total * 100
        if total else 0
    )

    visible = total - not_visible

    visible_coverage = (
        inspected / visible * 100
        if visible else 0
    )

    if absent > 0:

        assembly_status = "FAIL"

    elif uncertain > 0 or not_visible > 0:

        assembly_status = "REVIEW_REQUIRED"

    else:

        assembly_status = "PASS"

    return {
        "total_components": total,
        "present": present,
        "absent": absent,
        "uncertain": uncertain,
        "not_visible": not_visible,
        "classified_components": inspected,
        "classification_coverage": round(coverage, 2),
        "visible_classification_coverage": round(
            visible_coverage, 2
        ),
        "assembly_status": assembly_status
    }


def print_report(report, summary):

    print("\nCOMPONENT CLASSIFICATION")
    print("-" * 100)

    for _, row in report.iterrows():

        score = row["inspection_score"]

        score_text = (
            f"{score:.4f}"
            if pd.notna(score)
            else "N/A"
        )

        print(
            f"ID {int(row['part_id']):02d} | "
            f"Score: {score_text:>6} | "
            f"{row['status']:12s} | "
            f"{row['part_name']}"
        )

    print("\nINSPECTION SUMMARY")
    print("-" * 100)

    for key, value in summary.items():

        print(
            f"{key.replace('_', ' ').title()}: "
            f"{value}"
        )

    absent_parts = report[
        report["status"] == "ABSENT"
    ]

    print("\nDETECTED ABSENT COMPONENTS")
    print("-" * 100)

    if absent_parts.empty:

        print("No components classified as absent.")

    else:

        for _, row in absent_parts.iterrows():

            print(
                f"ID {int(row['part_id']):02d}: "
                f"{row['part_name']}"
            )

    uncertain_parts = report[
        (report["status"] == "UNCERTAIN")
        & report["inspection_score"].notna()
    ]

    print("\nSCORED COMPONENTS REQUIRING REVIEW")
    print("-" * 100)

    if uncertain_parts.empty:

        print("None")

    else:

        for _, row in uncertain_parts.iterrows():

            print(
                f"ID {int(row['part_id']):02d} | "
                f"Score: "
                f"{row['inspection_score']:.4f} | "
                f"{row['part_name']}"
            )


def save_reports(report, summary, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        output_dir / "inspection_report.csv",
        index=False
    )

    for status, filename in [
        ("PRESENT", "present_parts.csv"),
        ("ABSENT", "absent_parts.csv"),
        ("UNCERTAIN", "uncertain_parts.csv"),
        ("NOT_VISIBLE", "not_visible_parts.csv")
    ]:

        report[
            report["status"] == status
        ].to_csv(
            output_dir / filename,
            index=False
        )

    with open(
        output_dir / "inspection_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    components = json.loads(
        report.to_json(orient="records")
    )

    inspection_data = {
        "summary": summary,
        "components": components
    }

    with open(
        output_dir / "inspection_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            inspection_data,
            file,
            indent=4
        )


def process_image(case_name, image_name, report):

    print("\n" + "=" * 100)
    print("INSPECTION:", case_name, "|", image_name)
    print("=" * 100)

    report = report.copy()

    classifications = report.apply(
        classify_component,
        axis=1,
        result_type="expand"
    )

    classifications.columns = [
        "status",
        "reason"
    ]

    report["status"] = classifications["status"]
    report["reason"] = classifications["reason"]

    report["inspection_mode"] = (
        "REFERENCE_BASED"
        if case_name == "TestCase1"
        else "CAD_BASED"
    )

    report["is_self_comparison"] = (
        case_name == "TestCase1"
        and image_name == "BG_00.png"
    )

    report["prediction_validated"] = False

    report = report.sort_values("part_id")

    summary = generate_summary(report)

    summary["test_case"] = case_name
    summary["image"] = image_name

    summary["is_self_comparison"] = bool(
        report["is_self_comparison"].iloc[0]
    )

    output_dir = (
        OUTPUT_DIR
        / case_name
        / "inspection"
        / Path(image_name).stem
    )

    save_reports(
        report,
        summary,
        output_dir
    )

    print_report(report, summary)

    print("\nReports saved to:", output_dir)

    return report, summary


def main():

    input_path = (
        OUTPUT_DIR / "overall_feature_report.csv"
    )

    if not input_path.exists():

        raise FileNotFoundError(
            "Run src.feature_matching first."
        )

    features = pd.read_csv(input_path)

    required_columns = {
        "test_case",
        "image",
        "part_id",
        "part_name",
        "quality",
        "inspection_score",
        "edge_strength_ratio",
        "cad_boundary"
    }

    missing = required_columns - set(features.columns)

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if features.empty:

        raise ValueError("Feature report is empty.")

    if features.duplicated(
        ["test_case", "image", "part_id"]
    ).any():

        raise ValueError("Duplicate component records.")

    all_reports = []
    all_summaries = []

    for (case_name, image_name), group in (
        features.groupby(["test_case", "image"])
    ):

        report, summary = process_image(
            case_name,
            image_name,
            group
        )

        all_reports.append(report)
        all_summaries.append(summary)

    overall_report = pd.concat(
        all_reports,
        ignore_index=True
    )

    overall_report.to_csv(
        OUTPUT_DIR / "overall_inspection_report.csv",
        index=False
    )

    summary_report = pd.DataFrame(all_summaries)

    summary_report.to_csv(
        OUTPUT_DIR / "overall_inspection_summary.csv",
        index=False
    )

    print("\n" + "=" * 100)
    print("OVERALL INSPECTION SUMMARY")
    print("=" * 100)

    columns = [
        "test_case",
        "image",
        "present",
        "absent",
        "uncertain",
        "not_visible",
        "assembly_status"
    ]

    print(
        summary_report[columns].to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("COMPONENT DETECTION COMPLETED SUCCESSFULLY")
    print("=" * 100)


if __name__ == "__main__":

    main()
