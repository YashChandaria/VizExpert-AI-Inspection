
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

CAD_FILENAME = "FG_00.png"
PREVIEW_WIDTH = 1200


def load_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise FileNotFoundError(path)

    return image


def convert_to_bgr(image):

    if image.ndim == 2:

        return cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

    if image.shape[2] == 4:

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2BGR
        )

    return image.copy()


def resize_preview(image):

    height, width = image.shape[:2]

    scale = PREVIEW_WIDTH / width

    return cv2.resize(
        image,
        (
            PREVIEW_WIDTH,
            int(height * scale)
        ),
        interpolation=cv2.INTER_AREA
    )


def add_title(image, title):

    canvas = cv2.copyMakeBorder(
        image,
        50, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    cv2.putText(
        canvas,
        title,
        (20, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    return canvas


def save_image(path, image):

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Failed to save {path}")


def create_cad_overlay(real, cad, foreground):

    overlay = real.copy()

    blended = cv2.addWeighted(
        real,
        0.5,
        cad,
        0.5,
        0
    )

    overlay[foreground] = blended[foreground]

    return overlay


def create_edge_overlay(real, cad, foreground):

    real_gray = cv2.cvtColor(
        real,
        cv2.COLOR_BGR2GRAY
    )

    cad_gray = cv2.cvtColor(
        cad,
        cv2.COLOR_BGR2GRAY
    )

    real_edges = cv2.Canny(
        real_gray, 50, 150
    )

    cad_edges = cv2.Canny(
        cad_gray, 50, 150
    )

    # Include a small neighborhood around
    # the CAD foreground boundary.
    kernel = np.ones((7, 7), np.uint8)

    valid_region = cv2.dilate(
        foreground.astype(np.uint8),
        kernel
    ) > 0

    real_edges[~valid_region] = 0
    cad_edges[~valid_region] = 0

    edge_overlay = np.zeros_like(real)

    # Real edges = Green
    edge_overlay[:, :, 1] = real_edges

    # CAD edges = Red
    edge_overlay[:, :, 2] = cad_edges

    # Overlapping edges appear yellow

    return edge_overlay


def create_mask_overlay(real, label_mask):

    colored_mask = np.zeros_like(real)

    rng = np.random.default_rng(42)

    part_ids = np.unique(label_mask)

    for part_id in part_ids:

        if part_id == 0:
            continue

        color = rng.integers(
            60, 256, size=3
        ).astype(np.uint8)

        colored_mask[
            label_mask == part_id
        ] = color

    blended = cv2.addWeighted(
        real,
        0.65,
        colored_mask,
        0.35,
        0
    )

    result = real.copy()

    foreground = label_mask > 0

    result[foreground] = blended[foreground]

    return result


def calculate_edge_agreement(
    real, cad, foreground
):

    real_gray = cv2.cvtColor(
        real, cv2.COLOR_BGR2GRAY
    )

    cad_gray = cv2.cvtColor(
        cad, cv2.COLOR_BGR2GRAY
    )

    real_edges = cv2.Canny(
        real_gray, 50, 150
    )

    cad_edges = cv2.Canny(
        cad_gray, 50, 150
    )

    valid_region = cv2.dilate(
        foreground.astype(np.uint8),
        np.ones((7, 7), np.uint8)
    ) > 0

    real_edges[~valid_region] = 0
    cad_edges[~valid_region] = 0

    cad_edge_count = np.count_nonzero(
        cad_edges
    )

    if cad_edge_count == 0:
        return None

    # Allow a small positional tolerance
    dilated_real_edges = cv2.dilate(
        real_edges,
        np.ones((7, 7), np.uint8)
    )

    matched_edges = np.count_nonzero(
        (cad_edges > 0)
        & (dilated_real_edges > 0)
    )

    return matched_edges / cad_edge_count


def analyze_alignment(case_name):

    case_dir = DATA_DIR / case_name

    case_output = OUTPUT_DIR / case_name

    alignment_dir = (
        case_output / "alignment_analysis"
    )

    alignment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 80)
    print(f"ALIGNMENT ANALYSIS: {case_name}")
    print("=" * 80)

    cad_raw = load_image(
        case_dir / CAD_FILENAME
    )

    cad = convert_to_bgr(cad_raw)

    label_mask = load_image(
        case_output / "mask_refinement"
        / "refined_label_mask.png"
    )

    if label_mask.ndim != 2:

        raise ValueError(
            "Expected single-channel label mask."
        )

    if cad.shape[:2] != label_mask.shape:

        raise ValueError(
            "CAD and mask dimensions differ."
        )

    foreground = label_mask > 0

    if cad_raw.ndim == 3 and cad_raw.shape[2] == 4:

        alpha = cad_raw[:, :, 3]

        print("\nCAD alpha channel analysis:")

        print(
            "Transparent pixels:",
            np.count_nonzero(alpha == 0)
        )

        print(
            "Opaque pixels:",
            np.count_nonzero(alpha == 255)
        )

        print(
            "Mask pixels with zero CAD alpha:",
            np.count_nonzero(
                foreground & (alpha == 0)
            )
        )

    real_paths = sorted(
        case_dir.glob("BG_00*.png")
    )

    if not real_paths:

        raise FileNotFoundError(
            "No real image candidates found."
        )

    for real_path in real_paths:

        print("\n" + "-" * 80)
        print("Real image:", real_path.name)

        real = convert_to_bgr(
            load_image(real_path)
        )

        print("CAD shape:", cad.shape)
        print("Real shape:", real.shape)

        if real.shape[:2] != cad.shape[:2]:

            print(
                "Dimensions differ. "
                "Registration required."
            )

            continue

        overlay = create_cad_overlay(
            real, cad, foreground
        )

        edge_overlay = create_edge_overlay(
            real, cad, foreground
        )

        mask_overlay = create_mask_overlay(
            real, label_mask
        )

        score = calculate_edge_agreement(
            real, cad, foreground
        )

        if score is not None:

            print(
                f"CAD edge agreement: "
                f"{score:.4f}"
            )

            print(
                f"Matched CAD edges: "
                f"{score * 100:.2f}%"
            )

        else:

            print("No CAD edges available.")

        image_output = (
            alignment_dir / real_path.stem
        )

        image_output.mkdir(exist_ok=True)

        save_image(
            image_output / "cad_real_overlay.png",
            overlay
        )

        save_image(
            image_output / "edge_overlay.png",
            edge_overlay
        )

        save_image(
            image_output / "mask_on_real.png",
            mask_overlay
        )

        panels = [
            add_title(
                resize_preview(cad),
                "CAD Reference"
            ),
            add_title(
                resize_preview(real),
                "Real Image"
            ),
            add_title(
                resize_preview(overlay),
                "CAD + Real Overlay"
            ),
            add_title(
                resize_preview(mask_overlay),
                "Segmentation Mask on Real"
            ),
            add_title(
                resize_preview(edge_overlay),
                "Edges: CAD Red / Real Green"
            ),
            add_title(
                resize_preview(
                    convert_to_bgr(
                        foreground.astype(np.uint8)
                        * 255
                    )
                ),
                "CAD Foreground Mask"
            )
        ]

        comparison = np.vstack([
            np.hstack(panels[0:2]),
            np.hstack(panels[2:4]),
            np.hstack(panels[4:6])
        ])

        save_image(
            image_output
            / "alignment_comparison.png",
            comparison
        )

        print("Outputs saved:", image_output)

    print(f"\n{case_name} analysis completed.")


if __name__ == "__main__":

    analyze_alignment("TestCase1")
    analyze_alignment("TestCase2")

    print("\n" + "=" * 80)
    print("ALIGNMENT ANALYSIS COMPLETED")
    print("=" * 80)
