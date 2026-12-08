
import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

# Preliminary parameters for candidate mask refinement
MIN_REGION_AREA = 5
RELATIVE_AREA_THRESHOLD = 0.01


def load_mapping(case_dir):

    with open(
        case_dir / "0000.json",
        "r",
        encoding="utf-8-sig"
    ) as file:
        mapping = json.load(file)

    candidates = [
        value
        for value in mapping.values()
        if isinstance(value, list)
        and value
        and all(
            isinstance(part, dict)
            and "Name" in part
            and "StencilValue" in part
            for part in value
        )
    ]

    if len(candidates) != 1:
        raise ValueError("Invalid JSON mapping.")

    return candidates[0]


def get_bbox(mask):

    if cv2.countNonZero(mask) == 0:
        return 0, 0, 0, 0

    return cv2.boundingRect(mask)


def refine_component(binary_mask):

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8
        )
    )

    # Label 0 represents the background
    if num_labels <= 1:
        return binary_mask.copy(), [], 0

    areas = stats[1:, cv2.CC_STAT_AREA]

    largest_area = int(areas.max())

    area_threshold = max(
        MIN_REGION_AREA,
        int(np.ceil(
            largest_area * RELATIVE_AREA_THRESHOLD
        ))
    )

    keep = np.zeros(num_labels, dtype=np.uint8)

    region_records = []

    for label in range(1, num_labels):

        area = int(
            stats[label, cv2.CC_STAT_AREA]
        )

        # Always preserve the largest region
        retained = (
            area >= area_threshold
            or area == largest_area
        )

        if retained:
            keep[label] = 255

        region_records.append({
            "region_id": label,
            "area": area,
            "x": int(stats[label, cv2.CC_STAT_LEFT]),
            "y": int(stats[label, cv2.CC_STAT_TOP]),
            "width": int(stats[label, cv2.CC_STAT_WIDTH]),
            "height": int(stats[label, cv2.CC_STAT_HEIGHT]),
            "centroid_x": float(centroids[label, 0]),
            "centroid_y": float(centroids[label, 1]),
            "retained": retained
        })

    refined_mask = keep[labels]

    return (
        refined_mask,
        region_records,
        largest_area
    )


def refine_dataset(case_name):

    case_dir = DATA_DIR / case_name
    case_output = OUTPUT_DIR / case_name

    refinement_dir = case_output / "mask_refinement"
    refinement_dir.mkdir(parents=True, exist_ok=True)

    masks_dir = refinement_dir / "component_masks"
    masks_dir.mkdir(exist_ok=True)

    print("\n" + "=" * 90)
    print(f"MASK REFINEMENT: {case_name}")
    print("=" * 90)

    parts = load_mapping(case_dir)

    label_mask = cv2.imread(
        str(case_output / "decoded_mask.png"),
        cv2.IMREAD_UNCHANGED
    )

    if label_mask is None:
        raise FileNotFoundError("decoded_mask.png")

    if label_mask.ndim != 2:
        raise ValueError("Expected single-channel mask.")

    refined_label_mask = np.zeros_like(label_mask)

    records = []
    all_regions = []

    for part in parts:

        part_id = int(part["StencilValue"])
        part_name = part["Name"]

        binary_mask = (
            label_mask == part_id
        ).astype(np.uint8) * 255

        original_area = cv2.countNonZero(binary_mask)

        if original_area == 0:

            records.append({
                "part_id": part_id,
                "part_name": part_name,
                "original_area": 0,
                "refined_area": 0,
                "regions": 0,
                "retained_regions": 0,
                "status": "NOT_VISIBLE"
            })

            print(
                f"ID {part_id:02d} | NOT_VISIBLE"
            )

            continue

        ox, oy, ow, oh = get_bbox(binary_mask)

        refined_mask, regions, largest_area = (
            refine_component(binary_mask)
        )

        refined_area = cv2.countNonZero(
            refined_mask
        )

        rx, ry, rw, rh = get_bbox(refined_mask)

        original_density = (
            original_area / (ow * oh)
            if ow * oh > 0 else 0
        )

        refined_density = (
            refined_area / (rw * rh)
            if rw * rh > 0 else 0
        )

        retained_regions = sum(
            region["retained"]
            for region in regions
        )

        removed_pixels = original_area - refined_area

        retained_percentage = (
            refined_area / original_area * 100
        )

        largest_region_ratio = (
            largest_area / original_area
        )

        refined_label_mask[
            refined_mask > 0
        ] = part_id

        for region in regions:

            all_regions.append({
                "part_id": part_id,
                "part_name": part_name,
                **region
            })

        if original_area < 100:
            status = "LOW_VISIBILITY"

        elif original_density < 0.01:
            status = "SPARSE_MASK"

        else:
            status = "NORMAL"

        records.append({
            "part_id": part_id,
            "part_name": part_name,
            "original_area": original_area,
            "refined_area": refined_area,
            "removed_pixels": removed_pixels,
            "retained_percentage": round(
                retained_percentage, 2
            ),
            "regions": len(regions),
            "retained_regions": retained_regions,
            "largest_region_area": largest_area,
            "largest_region_ratio": round(
                largest_region_ratio, 4
            ),
            "original_x": ox,
            "original_y": oy,
            "original_width": ow,
            "original_height": oh,
            "refined_x": rx,
            "refined_y": ry,
            "refined_width": rw,
            "refined_height": rh,
            "original_density": round(
                original_density, 6
            ),
            "refined_density": round(
                refined_density, 6
            ),
            "status": status
        })

        if refined_area > 0:

            cropped_mask = refined_mask[
                ry:ry+rh, rx:rx+rw
            ]

            cv2.imwrite(
                str(masks_dir / f"part_{part_id:02d}.png"),
                cropped_mask
            )

        print(
            f"ID {part_id:02d} | "
            f"Regions: {len(regions):5d} | "
            f"Kept: {retained_regions:4d} | "
            f"Area: {original_area:8d} -> "
            f"{refined_area:8d} | "
            f"Density: {original_density * 100:.3f}% "
            f"-> {refined_density * 100:.3f}% | "
            f"{status}"
        )

    report = pd.DataFrame(records)

    report.to_csv(
        refinement_dir / "refinement_report.csv",
        index=False
    )

    pd.DataFrame(all_regions).to_csv(
        refinement_dir / "connected_regions.csv",
        index=False
    )

    cv2.imwrite(
        str(refinement_dir / "refined_label_mask.png"),
        refined_label_mask
    )

    # Compare original and refined masks visually
    rng = np.random.default_rng(42)

    original_color = np.zeros(
        (*label_mask.shape, 3),
        dtype=np.uint8
    )

    refined_color = np.zeros_like(original_color)

    for part in parts:

        part_id = int(part["StencilValue"])

        color = rng.integers(
            60, 256, size=3
        ).astype(np.uint8)

        original_color[label_mask == part_id] = color

        refined_color[
            refined_label_mask == part_id
        ] = color

    cv2.imwrite(
        str(refinement_dir / "original_colored_mask.png"),
        original_color
    )

    cv2.imwrite(
        str(refinement_dir / "refined_colored_mask.png"),
        refined_color
    )

    # Downsize visualization only
    preview_width = 1400

    scale = preview_width / label_mask.shape[1]

    preview_height = int(
        label_mask.shape[0] * scale
    )

    original_preview = cv2.resize(
        original_color,
        (preview_width, preview_height),
        interpolation=cv2.INTER_NEAREST
    )

    refined_preview = cv2.resize(
        refined_color,
        (preview_width, preview_height),
        interpolation=cv2.INTER_NEAREST
    )

    comparison = np.hstack([
        original_preview,
        refined_preview
    ])

    cv2.imwrite(
        str(refinement_dir / "mask_comparison.png"),
        comparison
    )

    print("\nREFINEMENT SUMMARY")
    print("-" * 90)

    print("Total components:", len(parts))

    print(
        "Sparse masks:",
        int((report["status"] == "SPARSE_MASK").sum())
    )

    print(
        "Low visibility:",
        int((report["status"] == "LOW_VISIBILITY").sum())
    )

    print(
        "Not visible:",
        int((report["status"] == "NOT_VISIBLE").sum())
    )

    print(
        "Original foreground pixels:",
        np.count_nonzero(label_mask)
    )

    print(
        "Refined foreground pixels:",
        np.count_nonzero(refined_label_mask)
    )

    print("\nOutputs saved to:", refinement_dir)


if __name__ == "__main__":

    refine_dataset("TestCase1")
    refine_dataset("TestCase2")

    print("\n" + "=" * 90)
    print("MASK REFINEMENT COMPLETED SUCCESSFULLY")
    print("=" * 90)
