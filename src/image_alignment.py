
import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

CAD_FILENAME = "FG_00.png"

MAX_FEATURE_SIZE = 1600
SIFT_FEATURES = 6000
LOWE_RATIO = 0.75

MIN_MATCHES = 12
MIN_INLIER_RATIO = 0.30
MIN_SCORE_IMPROVEMENT = 0.02

cv2.setRNGSeed(42)


def load_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise FileNotFoundError(path)

    return image


def save_image(path, image):

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Failed to save {path}")


def preprocess(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(gray)


def resize_for_features(image):

    height, width = image.shape[:2]

    scale = min(
        1.0,
        MAX_FEATURE_SIZE / max(height, width)
    )

    resized = cv2.resize(
        image,
        (
            round(width * scale),
            round(height * scale)
        ),
        interpolation=cv2.INTER_AREA
    )

    scale_matrix = np.diag([
        resized.shape[1] / width,
        resized.shape[0] / height,
        1.0
    ])

    return resized, scale_matrix


def calculate_edges(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return cv2.Canny(gray, 50, 150)


def edge_agreement(
    cad_edges,
    real_edges,
    foreground,
    valid_pixels=None
):

    region = cv2.dilate(
        foreground.astype(np.uint8),
        np.ones((7, 7), np.uint8)
    ) > 0

    if valid_pixels is not None:
        region &= valid_pixels

    cad_valid = (cad_edges > 0) & region

    real_valid = (
        (real_edges > 0) & region
    ).astype(np.uint8)

    total = np.count_nonzero(cad_valid)

    if total == 0:
        return 0.0

    dilated = cv2.dilate(
        real_valid,
        np.ones((7, 7), np.uint8)
    )

    matched = np.count_nonzero(
        cad_valid & (dilated > 0)
    )

    return float(matched / total)


def extract_matches(cad, real, foreground):

    cad_small, cad_scale = (
        resize_for_features(cad)
    )

    real_small, real_scale = (
        resize_for_features(real)
    )

    cad_gray = preprocess(cad_small)
    real_gray = preprocess(real_small)

    cad_mask = cv2.resize(
        foreground.astype(np.uint8) * 255,
        (
            cad_small.shape[1],
            cad_small.shape[0]
        ),
        interpolation=cv2.INTER_NEAREST
    )

    cad_mask = cv2.dilate(
        cad_mask,
        np.ones((15, 15), np.uint8)
    )

    sift = cv2.SIFT_create(
        nfeatures=SIFT_FEATURES
    )

    kp_cad, des_cad = sift.detectAndCompute(
        cad_gray,
        cad_mask
    )

    kp_real, des_real = sift.detectAndCompute(
        real_gray,
        None
    )

    print("CAD keypoints:", len(kp_cad))
    print("Real keypoints:", len(kp_real))

    good_matches = []

    if (
        des_cad is not None
        and des_real is not None
        and len(des_real) >= 2
    ):

        matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=5),
            dict(checks=50)
        )

        matches = matcher.knnMatch(
            des_cad,
            des_real,
            k=2
        )

        for pair in matches:

            if len(pair) != 2:
                continue

            m, n = pair

            if m.distance < LOWE_RATIO * n.distance:
                good_matches.append(m)

    # Prevent multiple CAD features from
    # matching the same real feature.
    unique = {}

    for match in sorted(
        good_matches,
        key=lambda m: m.distance
    ):

        if match.trainIdx not in unique:
            unique[match.trainIdx] = match

    good_matches = list(unique.values())

    print("Good feature matches:", len(good_matches))

    cad_points = np.float32([
        kp_cad[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 2)

    real_points = np.float32([
        kp_real[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 2)

    return {
        "cad_small": cad_small,
        "real_small": real_small,
        "cad_scale": cad_scale,
        "real_scale": real_scale,
        "kp_cad": kp_cad,
        "kp_real": kp_real,
        "matches": good_matches,
        "cad_points": cad_points,
        "real_points": real_points
    }


def validate_transform(matrix, width, height):

    if matrix is None:
        return False

    if not np.all(np.isfinite(matrix)):
        return False

    if abs(matrix[2, 2]) < 1e-10:
        return False

    matrix = matrix / matrix[2, 2]

    if abs(np.linalg.det(matrix)) < 1e-10:
        return False

    corners = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ]).reshape(-1, 1, 2)

    homogeneous = np.column_stack([
        corners.reshape(-1, 2),
        np.ones(4)
    ])

    denominators = homogeneous @ matrix[2]

    if np.any(np.abs(denominators) < 1e-6):
        return False

    if not (
        np.all(denominators > 0)
        or np.all(denominators < 0)
    ):
        return False

    projected = cv2.perspectiveTransform(
        corners,
        matrix
    )

    if not np.all(np.isfinite(projected)):
        return False

    if not cv2.isContourConvex(projected):
        return False

    area = cv2.contourArea(projected)

    original_area = (width - 1) * (height - 1)

    ratio = area / original_area

    if not 0.5 <= ratio <= 2.0:
        return False

    # Reject extreme displacements.
    displacement = np.linalg.norm(
        projected.reshape(-1, 2)
        - corners.reshape(-1, 2),
        axis=1
    )

    diagonal = np.hypot(width, height)

    if displacement.max() > 0.30 * diagonal:
        return False

    # Reject reflected transformations.
    signed_area = cv2.contourArea(
        projected,
        oriented=True
    )

    if signed_area <= 0:
        return False

    return True


def estimate_transformations(features):

    candidates = []

    cad_points = features["cad_points"]
    real_points = features["real_points"]

    if len(cad_points) < MIN_MATCHES:
        return candidates

    # Real -> CAD coordinate transformation
    affine, affine_inliers = (
        cv2.estimateAffinePartial2D(
            real_points,
            cad_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=5000,
            confidence=0.99
        )
    )

    if affine is not None:

        affine = np.vstack([
            affine,
            [0, 0, 1]
        ])

        candidates.append((
            "AFFINE",
            affine,
            affine_inliers
        ))

    homography, homography_inliers = (
        cv2.findHomography(
            real_points,
            cad_points,
            cv2.RANSAC,
            3.0,
            maxIters=5000,
            confidence=0.99
        )
    )

    if homography is not None:

        candidates.append((
            "HOMOGRAPHY",
            homography,
            homography_inliers
        ))

    return candidates


def evaluate_candidate(
    name,
    matrix,
    inliers,
    real,
    cad_edges,
    foreground,
    baseline_score
):

    height, width = foreground.shape

    if not validate_transform(
        matrix, width, height
    ):

        print(name, "rejected: invalid geometry")
        return None

    if inliers is None:

        inlier_count = 0
        inlier_ratio = 0.0

    else:

        inlier_count = int(
            np.count_nonzero(inliers)
        )

        inlier_ratio = float(
            inlier_count / len(inliers)
        )

        if (
            inlier_count < MIN_MATCHES
            or inlier_ratio < MIN_INLIER_RATIO
        ):

            print(
                name,
                "rejected: insufficient inliers"
            )

            return None

    aligned = cv2.warpPerspective(
        real,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR
    )

    valid = cv2.warpPerspective(
        np.ones(
            real.shape[:2],
            dtype=np.uint8
        ),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST
    ) > 0

    coverage = float(
        np.count_nonzero(valid & foreground)
        / max(np.count_nonzero(foreground), 1)
    )

    if coverage < 0.98:

        print(
            name,
            "rejected: insufficient coverage"
        )

        return None

    score = edge_agreement(
        cad_edges,
        calculate_edges(aligned),
        foreground
    )

    improvement = score - baseline_score

    print(
        f"{name} | "
        f"Inliers: {inlier_count} | "
        f"Ratio: {inlier_ratio:.3f} | "
        f"Coverage: {coverage:.3f} | "
        f"Edge score: {score:.4f}"
    )

    return {
        "method": name,
        "matrix": matrix,
        "aligned": aligned,
        "valid": valid,
        "score": score,
        "improvement": improvement,
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "coverage": coverage,
        "inliers": inliers
    }


def create_overlay(cad, real, foreground):

    result = real.copy()

    blended = cv2.addWeighted(
        cad, 0.5,
        real, 0.5,
        0
    )

    result[foreground] = blended[foreground]

    return result


def create_edge_overlay(cad, real, foreground):

    result = np.zeros_like(cad)

    region = cv2.dilate(
        foreground.astype(np.uint8),
        np.ones((7, 7), np.uint8)
    ) > 0

    cad_edges = calculate_edges(cad)
    real_edges = calculate_edges(real)

    cad_edges[~region] = 0
    real_edges[~region] = 0

    result[:, :, 2] = cad_edges
    result[:, :, 1] = real_edges

    return result


def preview(image, title):

    height, width = image.shape[:2]

    target_width = 1000

    resized = cv2.resize(
        image,
        (
            target_width,
            round(height * target_width / width)
        ),
        interpolation=cv2.INTER_AREA
    )

    resized = cv2.copyMakeBorder(
        resized,
        45, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    cv2.putText(
        resized,
        title,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    return resized


def register_image(
    cad,
    real,
    foreground,
    output_dir
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if cad.shape != real.shape:
        raise ValueError(
            "Expected equal input dimensions."
        )

    cad_edges = calculate_edges(cad)

    baseline_score = edge_agreement(
        cad_edges,
        calculate_edges(real),
        foreground
    )

    print(
        f"Baseline edge score: "
        f"{baseline_score:.4f}"
    )

    features = extract_matches(
        cad,
        real,
        foreground
    )

    best = {
        "method": "IDENTITY",
        "matrix": np.eye(3),
        "aligned": real,
        "valid": np.ones(
            foreground.shape,
            dtype=bool
        ),
        "score": baseline_score,
        "improvement": 0.0,
        "inlier_count": 0,
        "inlier_ratio": 0.0,
        "coverage": 1.0,
        "inliers": None
    }

    candidates = estimate_transformations(
        features
    )

    candidate_scores = {
        "IDENTITY": baseline_score
    }

    for name, matrix, inliers in candidates:

        # Convert preview coordinates to
        # original full-resolution coordinates.
        full_matrix = (
            np.linalg.inv(
                features["cad_scale"]
            )
            @ matrix
            @ features["real_scale"]
        )

        candidate = evaluate_candidate(
            name,
            full_matrix,
            inliers,
            real,
            cad_edges,
            foreground,
            baseline_score
        )

        if candidate is None:
            continue

        candidate_scores[name] = candidate["score"]

        if (
            candidate["score"]
            >= baseline_score + MIN_SCORE_IMPROVEMENT
            and candidate["score"] > best["score"]
        ):

            best = candidate

    aligned = best["aligned"]

    print("\nSELECTED METHOD:", best["method"])

    print(
        f"Before: {baseline_score * 100:.2f}%"
    )

    print(
        f"After: {best['score'] * 100:.2f}%"
    )

    print(
        f"Improvement: "
        f"{best['improvement'] * 100:.2f} "
        "percentage points"
    )

    save_image(
        output_dir / "aligned_real.png",
        aligned
    )

    save_image(
        output_dir / "valid_pixels.png",
        best["valid"].astype(np.uint8) * 255
    )

    save_image(
        output_dir / "overlay_before.png",
        create_overlay(
            cad, real, foreground
        )
    )

    save_image(
        output_dir / "overlay_after.png",
        create_overlay(
            cad, aligned, foreground
        )
    )

    edges_before = create_edge_overlay(
        cad, real, foreground
    )

    edges_after = create_edge_overlay(
        cad, aligned, foreground
    )

    save_image(
        output_dir / "edges_before.png",
        edges_before
    )

    save_image(
        output_dir / "edges_after.png",
        edges_after
    )

    matches = features["matches"]

    match_mask = None

    if best["inliers"] is not None:

        match_mask = (
            best["inliers"]
            .ravel()
            .astype(int)
            .tolist()
        )

    if matches:

        match_image = cv2.drawMatches(
            features["cad_small"],
            features["kp_cad"],
            features["real_small"],
            features["kp_real"],
            matches[:100],
            None,
            matchesMask=(
                match_mask[:100]
                if match_mask is not None
                else None
            ),
            flags=(
                cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )
        )

        save_image(
            output_dir / "feature_matches.png",
            match_image
        )

    comparison = np.vstack([

        np.hstack([
            preview(cad, "CAD Reference"),
            preview(real, "Original Real Image")
        ]),

        np.hstack([
            preview(
                create_overlay(
                    cad, real, foreground
                ),
                "Overlay Before Registration"
            ),
            preview(
                create_overlay(
                    cad, aligned, foreground
                ),
                "Overlay After Registration"
            )
        ]),

        np.hstack([
            preview(
                edges_before,
                f"Before: {baseline_score:.4f}"
            ),
            preview(
                edges_after,
                f"After: {best['score']:.4f}"
            )
        ])
    ])

    save_image(
        output_dir / "registration_comparison.png",
        comparison
    )

    metadata = {
        "method": best["method"],
        "matrix_real_to_cad": (
            best["matrix"].tolist()
        ),
        "baseline_score": baseline_score,
        "final_score": best["score"],
        "improvement": best["improvement"],
        "good_matches": len(matches),
        "inlier_count": best["inlier_count"],
        "inlier_ratio": best["inlier_ratio"],
        "coverage": best["coverage"],
        "candidate_scores": candidate_scores,
        "registration_verified": False
    }

    with open(
        output_dir / "registration_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    return metadata


def process_case(case_name):

    case_dir = DATA_DIR / case_name

    case_output = OUTPUT_DIR / case_name

    registration_dir = (
        case_output / "registration"
    )

    registration_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 80)
    print("IMAGE REGISTRATION:", case_name)
    print("=" * 80)

    cad = load_image(
        case_dir / CAD_FILENAME
    )

    mask = cv2.imread(
        str(
            case_output / "mask_refinement"
            / "refined_label_mask.png"
        ),
        cv2.IMREAD_UNCHANGED
    )

    if mask is None:
        raise FileNotFoundError(
            "refined_label_mask.png"
        )

    if mask.ndim != 2:
        raise ValueError(
            "Expected single-channel mask."
        )

    if cad.shape[:2] != mask.shape:
        raise ValueError(
            "CAD and mask dimensions differ."
        )

    foreground = mask > 0

    records = []

    real_paths = sorted(
        case_dir.glob("BG_00*.png")
    )

    for real_path in real_paths:

        print("\n" + "-" * 80)
        print("Processing:", real_path.name)
        print("-" * 80)

        real = load_image(real_path)

        metadata = register_image(
            cad,
            real,
            foreground,
            registration_dir / real_path.stem
        )

        records.append({
            "test_case": case_name,
            "image": real_path.name,
            "method": metadata["method"],
            "baseline_score": (
                metadata["baseline_score"]
            ),
            "final_score": metadata["final_score"],
            "improvement": metadata["improvement"],
            "good_matches": metadata["good_matches"],
            "inlier_count": metadata["inlier_count"],
            "inlier_ratio": metadata["inlier_ratio"],
            "coverage": metadata["coverage"]
        })

    report = pd.DataFrame(records)

    report.to_csv(
        registration_dir
        / "registration_report.csv",
        index=False
    )

    print("\nREGISTRATION SUMMARY")
    print(report.to_string(index=False))

    return records


if __name__ == "__main__":

    all_records = []

    all_records.extend(
        process_case("TestCase1")
    )

    all_records.extend(
        process_case("TestCase2")
    )

    pd.DataFrame(all_records).to_csv(
        OUTPUT_DIR
        / "overall_registration_report.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("IMAGE REGISTRATION COMPLETED")
    print("=" * 80)
