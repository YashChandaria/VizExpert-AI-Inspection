
import cv2
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

CAD_FILENAME = "FG_00.png"

# Preliminary threshold for identifying tiny components.
# This is not a missing-part detection threshold.
MIN_RELIABLE_PIXELS = 100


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
        and len(value) > 0
        and all(
            isinstance(part, dict)
            and "Name" in part
            and "StencilValue" in part
            for part in value
        )
    ]

    if len(candidates) != 1:
        raise ValueError("Invalid or ambiguous JSON mapping.")

    return candidates[0]


def safe_filename(name):

    name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)

    return name[:100]


def load_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise FileNotFoundError(path)

    return image


def save_image(path, image):

    success = cv2.imwrite(str(path), image)

    if not success:
        raise IOError(f"Failed to save {path}")


def extract_parts(case_name):

    case_dir = DATA_DIR / case_name
    case_output = OUTPUT_DIR / case_name

    parts_output = case_output / "extracted_parts"

    folders = {
        "masks": parts_output / "masks",
        "crops": parts_output / "cad_crops",
        "transparent": parts_output / "transparent_parts",
        "context": parts_output / "context_crops"
    }

    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"EXTRACTING COMPONENTS: {case_name}")
    print("=" * 80)

    parts = load_mapping(case_dir)

    cad_image = load_image(
        case_dir / CAD_FILENAME
    )

    label_mask = load_image(
        case_output / "decoded_mask.png"
    )

    if label_mask.ndim != 2:
        raise ValueError("Decoded mask must be single-channel.")

    if cad_image.shape[:2] != label_mask.shape:
        raise ValueError(
            "CAD image and mask dimensions do not match."
        )

    expected_ids = {
        int(part["StencilValue"])
        for part in parts
    }

    actual_ids = set(np.unique(label_mask).tolist())

    if actual_ids - expected_ids - {0}:
        raise ValueError("Unexpected stencil IDs in mask.")

    if cad_image.ndim == 3 and cad_image.shape[2] == 4:

        cad_bgr = cv2.cvtColor(
            cad_image,
            cv2.COLOR_BGRA2BGR
        )

        cad_alpha = cad_image[:, :, 3]

    elif cad_image.ndim == 2:

        cad_bgr = cv2.cvtColor(
            cad_image,
            cv2.COLOR_GRAY2BGR
        )

        cad_alpha = np.full(
            label_mask.shape, 255, dtype=np.uint8
        )

    else:

        cad_bgr = cad_image.copy()

        cad_alpha = np.full(
            label_mask.shape, 255, dtype=np.uint8
        )

    height, width = label_mask.shape

    annotated = cad_bgr.copy()

    records = []

    for part in parts:

        part_id = int(part["StencilValue"])
        part_name = part["Name"]

        binary_mask = (
            label_mask == part_id
        ).astype(np.uint8) * 255

        pixel_count = cv2.countNonZero(binary_mask)

        record = {
            "part_id": part_id,
            "part_name": part_name,
            "pixel_count": pixel_count,
            "status": "NOT_VISIBLE",
            "x": None,
            "y": None,
            "width": None,
            "height": None,
            "centroid_x": None,
            "centroid_y": None,
            "context_x": None,
            "context_y": None,
            "context_width": None,
            "context_height": None,
            "mask_path": None,
            "crop_path": None,
            "transparent_path": None,
            "context_path": None
        }

        if pixel_count == 0:

            records.append(record)

            print(
                f"ID {part_id:02d} | "
                f"NOT_VISIBLE | {part_name}"
            )

            continue

        x, y, w, h = cv2.boundingRect(binary_mask)

        moments = cv2.moments(
            binary_mask,
            binaryImage=True
        )

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        # Crop the exact component bounding box
        cropped_cad = cad_bgr[
            y:y+h, x:x+w
        ].copy()

        cropped_mask = binary_mask[
            y:y+h, x:x+w
        ].copy()

        cropped_alpha = cad_alpha[
            y:y+h, x:x+w
        ]

        # Remove pixels outside the component
        isolated_part = cv2.bitwise_and(
            cropped_cad,
            cropped_cad,
            mask=cropped_mask
        )

        # Create a transparent PNG
        transparent_part = cv2.cvtColor(
            isolated_part,
            cv2.COLOR_BGR2BGRA
        )

        transparent_part[:, :, 3] = np.minimum(
            cropped_mask,
            cropped_alpha
        )

        # Preserve surrounding visual context
        padding = max(
            20,
            int(0.25 * max(w, h))
        )

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)

        x2 = min(width, x + w + padding)
        y2 = min(height, y + h + padding)

        context_crop = cad_bgr[
            y1:y2, x1:x2
        ].copy()

        filename = (
            f"{part_id:02d}_"
            f"{safe_filename(part_name)}.png"
        )

        mask_path = folders["masks"] / filename
        crop_path = folders["crops"] / filename
        transparent_path = (
            folders["transparent"] / filename
        )
        context_path = folders["context"] / filename

        save_image(mask_path, cropped_mask)
        save_image(crop_path, cropped_cad)
        save_image(
            transparent_path,
            transparent_part
        )
        save_image(context_path, context_crop)

        if pixel_count < MIN_RELIABLE_PIXELS:

            status = "LOW_VISIBILITY"
            color = (0, 165, 255)

        else:

            status = "VISIBLE"
            color = (0, 255, 0)

        record.update({
            "status": status,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "centroid_x": round(cx, 2),
            "centroid_y": round(cy, 2),
            "context_x": x1,
            "context_y": y1,
            "context_width": x2 - x1,
            "context_height": y2 - y1,
            "mask_path": str(
                mask_path.relative_to(case_output)
            ),
            "crop_path": str(
                crop_path.relative_to(case_output)
            ),
            "transparent_path": str(
                transparent_path.relative_to(case_output)
            ),
            "context_path": str(
                context_path.relative_to(case_output)
            )
        })

        records.append(record)

        # Draw component contours
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            annotated,
            contours,
            -1,
            color,
            3
        )

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w - 1, y + h - 1),
            color,
            2
        )

        label_position = (
            x,
            max(30, y - 8)
        )

        cv2.putText(
            annotated,
            str(part_id),
            label_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            5
        )

        cv2.putText(
            annotated,
            str(part_id),
            label_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        print(
            f"ID {part_id:02d} | "
            f"Area: {pixel_count:8d} | "
            f"Size: {w}x{h} | "
            f"{status:15s} | "
            f"{part_name}"
        )

    report = pd.DataFrame(records)

    report.to_csv(
        case_output / "part_extraction_report.csv",
        index=False
    )

    report.to_json(
        case_output / "part_metadata.json",
        orient="records",
        indent=4
    )

    save_image(
        case_output / "cad_parts_annotated.png",
        annotated
    )

    visible = int(
        (report["status"] == "VISIBLE").sum()
    )

    low_visibility = int(
        (report["status"] == "LOW_VISIBILITY").sum()
    )

    not_visible = int(
        (report["status"] == "NOT_VISIBLE").sum()
    )

    print("\nEXTRACTION SUMMARY")
    print("-" * 80)

    print("Total components:", len(parts))
    print("Visible components:", visible)
    print("Low visibility components:", low_visibility)
    print("Not visible components:", not_visible)
    print("Extracted components:", visible + low_visibility)

    print("\nOutput directory:")
    print(parts_output)

    print(f"\n{case_name} extraction completed.")


if __name__ == "__main__":

    extract_parts("TestCase1")
    extract_parts("TestCase2")

    print("\n" + "=" * 80)
    print("ALL COMPONENTS EXTRACTED SUCCESSFULLY")
    print("=" * 80)
