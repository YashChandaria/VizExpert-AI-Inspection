
import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

COLORS = {
    "PRESENT": (0, 200, 0),
    "ABSENT": (0, 0, 255),
    "UNCERTAIN": (0, 165, 255),
    "NOT_VISIBLE": (128, 128, 128)
}

OVERLAY_ALPHA = 0.25
MIN_DRAW_AREA = 100


def load_image(path, flags=cv2.IMREAD_COLOR):

    image = cv2.imread(str(path), flags)

    if image is None:
        raise FileNotFoundError(path)

    return image


def save_image(path, image):

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Unable to save {path}")


def draw_component(
    image,
    mask,
    part_id,
    status,
    show_label=True
):

    color = COLORS[status]

    valid = mask > 0

    if not np.any(valid):
        return image

    image[valid] = (
        (1 - OVERLAY_ALPHA)
        * image[valid].astype(np.float32)
        + OVERLAY_ALPHA
        * np.array(color, dtype=np.float32)
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    thickness = max(
        2,
        int(image.shape[1] / 1000)
    )

    cv2.drawContours(
        image,
        contours,
        -1,
        color,
        thickness
    )

    if not show_label:
        return image

    x, y, w, h = cv2.boundingRect(mask)

    label = f"ID {part_id}: {status}"

    font = cv2.FONT_HERSHEY_SIMPLEX

    scale = max(
        0.6,
        image.shape[1] / 3200
    )

    text_thickness = max(
        1,
        int(scale * 2)
    )

    (tw, th), baseline = cv2.getTextSize(
        label,
        font,
        scale,
        text_thickness
    )

    tx = max(
        0,
        min(x, image.shape[1] - tw - 16)
    )

    ty = max(th + 16, y - 10)

    cv2.rectangle(
        image,
        (tx, ty - th - 10),
        (tx + tw + 12, ty + baseline + 5),
        color,
        -1
    )

    cv2.putText(
        image,
        label,
        (tx + 6, ty),
        font,
        scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA
    )

    return image


def annotate_image(
    image,
    labels,
    report,
    allowed_statuses=None
):

    annotated = image.copy()

    # Draw absent components last so that
    # missing-part highlights remain visible.

    priority = {
        "NOT_VISIBLE": 0,
        "PRESENT": 1,
        "UNCERTAIN": 2,
        "ABSENT": 3
    }

    report = report.copy()

    report["draw_priority"] = (
        report["status"].map(priority)
    )

    report = report.sort_values(
        "draw_priority"
    )

    skipped = []

    for _, row in report.iterrows():

        part_id = int(row["part_id"])
        status = row["status"]

        if allowed_statuses is not None:

            if status not in allowed_statuses:
                continue

        if status == "NOT_VISIBLE":
            skipped.append(part_id)
            continue

        mask = (
            labels == part_id
        ).astype(np.uint8) * 255

        area = cv2.countNonZero(mask)

        if area < MIN_DRAW_AREA:

            skipped.append(part_id)
            continue

        # Avoid misleading highlights for
        # unreliable or scattered masks.

        if row["quality"] != "RELIABLE_CANDIDATE":

            skipped.append(part_id)
            continue

        annotated = draw_component(
            annotated,
            mask,
            part_id,
            status
        )

    return annotated, skipped


def resize_image(image, target_width=1400):

    height, width = image.shape[:2]

    ratio = target_width / width

    return cv2.resize(
        image,
        (
            target_width,
            int(height * ratio)
        ),
        interpolation=cv2.INTER_AREA
    )


def add_header(image, title):

    image = cv2.copyMakeBorder(
        image,
        65, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    cv2.putText(
        image,
        title,
        (20, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return image


def create_comparison(
    cad_annotated,
    real_annotated
):

    cad_panel = add_header(
        resize_image(cad_annotated),
        "CAD Reference - Inspection Status"
    )

    real_panel = add_header(
        resize_image(real_annotated),
        "Aligned Real Image - Inspection Status"
    )

    return np.hstack(
        [cad_panel, real_panel]
    )


def create_dashboard(
    comparison,
    summary,
    report
):

    width = comparison.shape[1]

    missing = report[
        report["status"] == "ABSENT"
    ]

    panel_height = (
        360 + max(1, len(missing)) * 45
    )

    panel = np.full(
        (panel_height, width, 3),
        (30, 30, 30),
        dtype=np.uint8
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        panel,
        "VIZEXPERT - AUTOMATED COMPONENT INSPECTION",
        (30, 50),
        font,
        1.3,
        (255, 255, 255),
        3,
        cv2.LINE_AA
    )

    metrics = [
        (
            "TOTAL",
            summary["total_components"],
            (255, 255, 255)
        ),
        (
            "PRESENT",
            summary["present"],
            COLORS["PRESENT"]
        ),
        (
            "ABSENT",
            summary["absent"],
            COLORS["ABSENT"]
        ),
        (
            "UNCERTAIN",
            summary["uncertain"],
            COLORS["UNCERTAIN"]
        ),
        (
            "NOT VISIBLE",
            summary["not_visible"],
            COLORS["NOT_VISIBLE"]
        )
    ]

    card_width = width // len(metrics)

    for index, (name, value, color) in enumerate(
        metrics
    ):

        x = index * card_width + 15

        cv2.rectangle(
            panel,
            (x, 80),
            (x + card_width - 30, 205),
            (48, 48, 48),
            -1
        )

        cv2.putText(
            panel,
            name,
            (x + 20, 115),
            font,
            0.9,
            color,
            2
        )

        cv2.putText(
            panel,
            str(value),
            (x + 20, 180),
            font,
            1.7,
            color,
            3
        )

    assembly_status = summary[
        "assembly_status"
    ]

    status_color = {
        "PASS": COLORS["PRESENT"],
        "FAIL": COLORS["ABSENT"],
        "REVIEW_REQUIRED": COLORS["UNCERTAIN"]
    }.get(
        assembly_status,
        (255, 255, 255)
    )

    cv2.putText(
        panel,
        f"Assembly Status: {assembly_status}",
        (30, 255),
        font,
        1.1,
        status_color,
        2
    )

    cv2.putText(
        panel,
        "Detected Absent Components:",
        (30, 315),
        font,
        1.0,
        (255, 255, 255),
        2
    )

    y = 360

    if missing.empty:

        cv2.putText(
            panel,
            "No components classified as absent.",
            (40, y),
            font,
            0.85,
            (200, 200, 200),
            2
        )

    else:

        for _, row in missing.iterrows():

            text = (
                f"ID {int(row['part_id'])}: "
                f"{row['part_name']}"
            )

            cv2.putText(
                panel,
                text,
                (40, y),
                font,
                0.85,
                COLORS["ABSENT"],
                2
            )

            y += 45

    return np.vstack(
        [comparison, panel]
    )


def process_image(case_name, image_name):

    case_dir = DATA_DIR / case_name
    case_output = OUTPUT_DIR / case_name

    image_stem = Path(image_name).stem

    inspection_dir = (
        case_output
        / "inspection"
        / image_stem
    )

    output_dir = (
        case_output
        / "visualization"
        / image_stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 85)
    print("VISUALIZATION:", case_name, image_name)
    print("=" * 85)

    report = pd.read_csv(
        inspection_dir
        / "inspection_report.csv"
    )

    with open(
        inspection_dir
        / "inspection_summary.json",
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    cad = load_image(
        case_dir / "FG_00.png"
    )

    real = load_image(
        case_output
        / "registration"
        / image_stem
        / "aligned_real.png"
    )

    labels = load_image(
        case_output
        / "mask_refinement"
        / "refined_label_mask.png",
        cv2.IMREAD_UNCHANGED
    )

    if labels.ndim != 2:

        raise ValueError(
            "Expected a single-channel label mask."
        )

    if (
        cad.shape[:2] != labels.shape
        or real.shape[:2] != labels.shape
    ):

        raise ValueError(
            "Image and mask dimensions do not match."
        )

    cad_annotated, skipped = annotate_image(
        cad,
        labels,
        report
    )

    real_annotated, _ = annotate_image(
        real,
        labels,
        report
    )

    missing_parts, _ = annotate_image(
        real,
        labels,
        report,
        allowed_statuses={"ABSENT"}
    )

    present_parts, _ = annotate_image(
        real,
        labels,
        report,
        allowed_statuses={"PRESENT"}
    )

    comparison = create_comparison(
        cad_annotated,
        real_annotated
    )

    dashboard = create_dashboard(
        comparison,
        summary,
        report
    )

    outputs = {
        "cad_annotated.png": cad_annotated,
        "real_annotated.png": real_annotated,
        "missing_parts.png": missing_parts,
        "present_parts.png": present_parts,
        "inspection_comparison.png": comparison,
        "inspection_dashboard.png": dashboard
    }

    for filename, image in outputs.items():

        save_image(
            output_dir / filename,
            image
        )

        print("Saved:", filename)

    report[
        report["part_id"].isin(skipped)
    ].to_csv(
        output_dir / "unhighlighted_parts.csv",
        index=False
    )

    print(
        "\nPresent:",
        summary["present"]
    )

    print(
        "Absent:",
        summary["absent"]
    )

    print(
        "Uncertain:",
        summary["uncertain"]
    )

    print(
        "Not visible:",
        summary["not_visible"]
    )

    print(
        "Unhighlighted components:",
        len(skipped)
    )

    print(
        "Assembly status:",
        summary["assembly_status"]
    )

    print("\nOutputs saved to:", output_dir)


def main():

    summary_path = (
        OUTPUT_DIR
        / "overall_inspection_summary.csv"
    )

    if not summary_path.exists():

        raise FileNotFoundError(
            "Run src.part_detection first."
        )

    summary = pd.read_csv(summary_path)

    for _, row in summary.iterrows():

        process_image(
            row["test_case"],
            row["image"]
        )

    print("\n" + "=" * 85)
    print("VISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 85)


if __name__ == "__main__":

    main()
