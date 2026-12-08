
import cv2
import json
import numpy as np
import pandas as pd

from pathlib import Path
from skimage.metrics import structural_similarity
from skimage.feature import hog

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

MIN_COMPONENT_AREA = 100
MIN_MASK_DENSITY = 0.05
MIN_RETAINED_RATIO = 0.50

FEATURE_SIZE = 128


def load_image(path, flags=cv2.IMREAD_COLOR):

    image = cv2.imread(str(path), flags)

    if image is None:
        raise FileNotFoundError(path)

    return image


def load_mapping(case_dir):

    with open(
        case_dir / "0000.json",
        "r",
        encoding="utf-8-sig"
    ) as file:

        mapping = json.load(file)

    candidates = [
        value for value in mapping.values()
        if isinstance(value, list)
        and value
        and all(
            "Name" in part
            and "StencilValue" in part
            for part in value
        )
    ]

    if len(candidates) != 1:
        raise ValueError("Invalid component mapping.")

    return candidates[0]


def grayscale(image):

    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


def normalize_image(image):

    gray = grayscale(image)

    gray = cv2.resize(
        gray,
        (FEATURE_SIZE, FEATURE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(gray)


def cosine_similarity(a, b):

    a = np.asarray(a).ravel().astype(np.float64)
    b = np.asarray(b).ravel().astype(np.float64)

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator < 1e-10:
        return 0.0

    score = np.dot(a, b) / denominator

    return float(np.clip(score, 0, 1))


def calculate_ssim(image1, image2, mask):

    gray1 = grayscale(image1)
    gray2 = grayscale(image2)

    if min(gray1.shape) < 7:
        return None

    _, similarity_map = structural_similarity(
        gray1,
        gray2,
        data_range=255,
        full=True
    )

    valid = mask > 0

    if not np.any(valid):
        return None

    return float(
        np.clip(
            similarity_map[valid].mean(),
            0, 1
        )
    )


def calculate_hog_similarity(
    image1, image2, mask
):

    gray1 = normalize_image(image1)
    gray2 = normalize_image(image2)

    resized_mask = cv2.resize(
        mask,
        (FEATURE_SIZE, FEATURE_SIZE),
        interpolation=cv2.INTER_NEAREST
    ) > 0

    # Calculate gradients on the complete crop.
    # Select HOG cells near the component.

    features1 = hog(
        gray1,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=False
    )

    features2 = hog(
        gray2,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=False
    )

    selected1 = []
    selected2 = []

    rows, cols = features1.shape[:2]

    for y in range(rows):
        for x in range(cols):

            region = resized_mask[
                y * 8:y * 8 + 16,
                x * 8:x * 8 + 16
            ]

            if region.mean() >= 0.15:

                selected1.append(features1[y, x])
                selected2.append(features2[y, x])

    if not selected1:
        return None

    return cosine_similarity(
        selected1,
        selected2
    )


def gradient_magnitude(image):

    gray = grayscale(image).astype(np.float32)

    gx = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    return cv2.magnitude(gx, gy)


def calculate_gradient_similarity(
    image1, image2, mask
):

    grad1 = gradient_magnitude(image1)
    grad2 = gradient_magnitude(image2)

    grad1 = cv2.GaussianBlur(
        grad1, (5, 5), 0
    )

    grad2 = cv2.GaussianBlur(
        grad2, (5, 5), 0
    )

    valid = mask > 0

    return cosine_similarity(
        grad1[valid],
        grad2[valid]
    )


def calculate_boundary_similarity(
    real_crop, mask
):

    gray = grayscale(real_crop)

    gray = cv2.GaussianBlur(
        gray, (3, 3), 0
    )

    edges = cv2.Canny(
        gray, 30, 90
    )

    boundary = cv2.morphologyEx(
        mask,
        cv2.MORPH_GRADIENT,
        np.ones((3, 3), np.uint8)
    ) > 0

    if not np.any(boundary):
        return None

    if not np.any(edges):
        return 0.0

    distance_map = cv2.distanceTransform(
        (edges == 0).astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    _, _, w, h = cv2.boundingRect(mask)

    tolerance = max(
        3.0,
        min(15.0, 0.06 * min(w, h))
    )

    distances = distance_map[boundary]

    similarity = np.exp(
        -0.5 * (distances / tolerance) ** 2
    )

    return float(similarity.mean())


def calculate_edge_strength(image, mask):

    gradient = gradient_magnitude(image)

    valid = mask > 0

    if not np.any(valid):
        return 0.0

    return float(gradient[valid].mean())


def extract_roi(mask, padding_ratio=0.20):

    x, y, w, h = cv2.boundingRect(mask)

    padding = max(
        12,
        min(100, int(max(w, h) * padding_ratio))
    )

    height, width = mask.shape

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)

    return x1, y1, x2, y2


def weighted_score(features, weights):

    available = [
        (features[key], weight)
        for key, weight in weights.items()
        if features.get(key) is not None
    ]

    if not available:
        return None

    total_weight = sum(
        weight for _, weight in available
    )

    return float(
        sum(
            value * weight
            for value, weight in available
        ) / total_weight
    )


def evaluate_mask(original_mask, refined_mask):

    original_area = cv2.countNonZero(
        original_mask
    )

    refined_area = cv2.countNonZero(
        refined_mask
    )

    if original_area == 0:

        return {
            "quality": "NOT_VISIBLE",
            "original_area": 0,
            "refined_area": 0,
            "density": 0.0,
            "retained_ratio": 0.0
        }

    _, _, w, h = cv2.boundingRect(
        refined_mask
    )

    density = (
        refined_area / (w * h)
        if w * h else 0
    )

    retained_ratio = (
        refined_area / original_area
    )

    if refined_area < MIN_COMPONENT_AREA:

        quality = "LOW_VISIBILITY"

    elif density < MIN_MASK_DENSITY:

        quality = "SPARSE_MASK"

    elif retained_ratio < MIN_RETAINED_RATIO:

        quality = "UNRELIABLE_REFINEMENT"

    else:

        quality = "RELIABLE_CANDIDATE"

    return {
        "quality": quality,
        "original_area": original_area,
        "refined_area": refined_area,
        "density": density,
        "retained_ratio": retained_ratio
    }


def add_title(image, title):

    image = cv2.resize(
        image,
        (300, 300),
        interpolation=cv2.INTER_LINEAR
    )

    image = cv2.copyMakeBorder(
        image,
        35, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    cv2.putText(
        image,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    return image


def save_comparison(
    path, cad, real, mask, reference=None
):

    real_overlay = real.copy()

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        real_overlay,
        contours,
        -1,
        (0, 255, 255),
        2
    )

    panels = [
        add_title(cad, "CAD Component"),
        add_title(real, "Real Component"),
        add_title(real_overlay, "Expected Boundary")
    ]

    if reference is not None:

        panels.insert(
            1,
            add_title(reference, "Reference Real")
        )

    comparison = np.hstack(panels)

    if not cv2.imwrite(str(path), comparison):
        raise IOError(f"Unable to save {path}")


def process_image(
    case_name,
    real_path,
    cad,
    original_labels,
    refined_labels,
    parts,
    reference=None
):

    case_output = OUTPUT_DIR / case_name

    output_dir = (
        case_output
        / "feature_matching"
        / real_path.stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    comparisons_dir = output_dir / "comparisons"
    comparisons_dir.mkdir(exist_ok=True)

    aligned_path = (
        case_output
        / "registration"
        / real_path.stem
        / "aligned_real.png"
    )

    real = load_image(aligned_path)

    valid_pixels = load_image(
        aligned_path.parent / "valid_pixels.png",
        cv2.IMREAD_GRAYSCALE
    )

    if real.shape[:2] != original_labels.shape:
        raise ValueError("Image and mask size mismatch.")

    records = []

    print("\n" + "=" * 90)
    print(case_name, "|", real_path.name)
    print("=" * 90)

    for part in parts:

        part_id = int(part["StencilValue"])
        part_name = part["Name"]

        original_mask = (
            original_labels == part_id
        ).astype(np.uint8) * 255

        refined_mask = (
            refined_labels == part_id
        ).astype(np.uint8) * 255

        quality = evaluate_mask(
            original_mask,
            refined_mask
        )

        record = {
            "test_case": case_name,
            "image": real_path.name,
            "part_id": part_id,
            "part_name": part_name,
            **quality,
            "cad_boundary": None,
            "cad_hog": None,
            "cad_gradient": None,
            "cad_score": None,
            "reference_ssim": None,
            "reference_hog": None,
            "reference_gradient": None,
            "reference_score": None,
            "edge_strength_ratio": None,
            "inspection_score": None
        }

        if quality["quality"] != "RELIABLE_CANDIDATE":

            records.append(record)

            print(
                f"ID {part_id:02d} | "
                f"{quality['quality']} | "
                f"{part_name}"
            )

            continue

        coverage = np.mean(
            valid_pixels[refined_mask > 0] > 0
        )

        if coverage < 0.98:

            record["quality"] = "INVALID_REGION"
            records.append(record)
            continue

        x1, y1, x2, y2 = extract_roi(
            refined_mask
        )

        cad_crop = cad[y1:y2, x1:x2]
        real_crop = real[y1:y2, x1:x2]

        mask_crop = refined_mask[
            y1:y2, x1:x2
        ]

        # CAD-to-real features

        cad_features = {
            "boundary": calculate_boundary_similarity(
                real_crop,
                mask_crop
            ),

            "hog": calculate_hog_similarity(
                cad_crop,
                real_crop,
                mask_crop
            ),

            "gradient": calculate_gradient_similarity(
                cad_crop,
                real_crop,
                mask_crop
            )
        }

        cad_score = weighted_score(
            cad_features,
            {
                "boundary": 0.50,
                "hog": 0.30,
                "gradient": 0.20
            }
        )

        record.update({
            "cad_boundary": cad_features["boundary"],
            "cad_hog": cad_features["hog"],
            "cad_gradient": cad_features["gradient"],
            "cad_score": cad_score,
            "inspection_score": cad_score,
            "x": x1,
            "y": y1,
            "width": x2 - x1,
            "height": y2 - y1
        })

        reference_crop = None

        # Real-to-real features for TestCase1

        if reference is not None:

            reference_crop = reference[
                y1:y2, x1:x2
            ]

            reference_features = {
                "ssim": calculate_ssim(
                    reference_crop,
                    real_crop,
                    mask_crop
                ),

                "hog": calculate_hog_similarity(
                    reference_crop,
                    real_crop,
                    mask_crop
                ),

                "gradient": calculate_gradient_similarity(
                    reference_crop,
                    real_crop,
                    mask_crop
                )
            }

            reference_score = weighted_score(
                reference_features,
                {
                    "ssim": 0.45,
                    "hog": 0.30,
                    "gradient": 0.25
                }
            )

            reference_strength = calculate_edge_strength(
                reference_crop,
                mask_crop
            )

            real_strength = calculate_edge_strength(
                real_crop,
                mask_crop
            )

            edge_ratio = (
                real_strength / reference_strength
                if reference_strength > 1e-6
                else None
            )

            record.update({
                "reference_ssim": reference_features["ssim"],
                "reference_hog": reference_features["hog"],
                "reference_gradient": reference_features["gradient"],
                "reference_score": reference_score,
                "edge_strength_ratio": edge_ratio,
                "inspection_score": reference_score
            })

        records.append(record)

        save_comparison(
            comparisons_dir / f"part_{part_id:02d}.png",
            cad_crop,
            real_crop,
            mask_crop,
            reference_crop
        )

        score = record["inspection_score"]

        score_text = (
            f"{score:.4f}"
            if score is not None
            else "N/A"
        )

        print(
            f"ID {part_id:02d} | "
            f"Score: {score_text} | "
            f"{part_name}"
        )

    report = pd.DataFrame(records)

    report.to_csv(
        output_dir / "feature_report.csv",
        index=False
    )

    print("\nFEATURE MATCHING SUMMARY")

    print("Total components:", len(report))

    print(
        "Scored components:",
        report["inspection_score"].notna().sum()
    )

    print(
        "Unscored components:",
        report["inspection_score"].isna().sum()
    )

    print("Output:", output_dir)

    return report


def process_case(case_name):

    case_dir = DATA_DIR / case_name
    case_output = OUTPUT_DIR / case_name

    parts = load_mapping(case_dir)

    cad = load_image(
        case_dir / "FG_00.png"
    )

    original_labels = load_image(
        case_output / "decoded_mask.png",
        cv2.IMREAD_UNCHANGED
    )

    refined_labels = load_image(
        case_output
        / "mask_refinement"
        / "refined_label_mask.png",
        cv2.IMREAD_UNCHANGED
    )

    reference = None

    if case_name == "TestCase1":

        reference = load_image(
            case_output
            / "registration"
            / "BG_00"
            / "aligned_real.png"
        )

    reports = []

    for real_path in sorted(
        case_dir.glob("BG_00*.png")
    ):

        report = process_image(
            case_name,
            real_path,
            cad,
            original_labels,
            refined_labels,
            parts,
            reference
        )

        reports.append(report)

    combined = pd.concat(
        reports,
        ignore_index=True
    )

    combined.to_csv(
        case_output
        / "feature_matching"
        / "combined_feature_report.csv",
        index=False
    )

    return combined


if __name__ == "__main__":

    report1 = process_case("TestCase1")
    report2 = process_case("TestCase2")

    overall = pd.concat(
        [report1, report2],
        ignore_index=True
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_feature_report.csv",
        index=False
    )

    print("\n" + "=" * 90)
    print("FEATURE MATCHING COMPLETED")
    print("=" * 90)
