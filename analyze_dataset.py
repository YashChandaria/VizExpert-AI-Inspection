
import cv2
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def load_mapping(case_dir):

    json_path = case_dir / "0000.json"

    with open(json_path, "r", encoding="utf-8-sig") as file:
        mapping = json.load(file)

    print("\nAvailable JSON keys:", list(mapping.keys()))

    # Find the component mapping dynamically
    candidates = []

    for key, value in mapping.items():

        if (
            isinstance(value, list)
            and len(value) > 0
            and all(
                isinstance(part, dict)
                and "Name" in part
                and "StencilValue" in part
                for part in value
            )
        ):
            candidates.append((key, value))

    if len(candidates) == 1:
        key, parts = candidates[0]
        print("Selected JSON key:", key)
        return parts

    raise ValueError(
        f"Expected one component mapping, "
        f"found {len(candidates)}."
    )


def decode_mask(mask, parts):

    expected_ids = {
        int(part["StencilValue"])
        for part in parts
    }

    valid_values = expected_ids | {0}

    if mask.ndim == 2:

        channels = [("Grayscale", mask)]

    else:

        channel_names = ["Blue", "Green", "Red", "Alpha"]

        channels = [
            (channel_names[i], mask[:, :, i])
            for i in range(mask.shape[2])
        ]

    candidates = []

    for name, channel in channels:

        unique_values = set(
            np.unique(channel).tolist()
        )

        matched_ids = unique_values & expected_ids

        unexpected = unique_values - valid_values

        print(f"\nChannel: {name}")
        print("Unique values:", sorted(unique_values)[:100])
        print("Matching component IDs:", len(matched_ids))

        if matched_ids and not unexpected:

            candidates.append(
                (len(matched_ids), name, channel)
            )

    if not candidates:

        raise ValueError(
            "Unable to identify valid mask encoding."
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    _, selected_name, label_mask = candidates[0]

    # Reject ambiguous channels with different layouts
    for count, name, channel in candidates[1:]:

        if (
            count == candidates[0][0]
            and not np.array_equal(channel, label_mask)
        ):
            raise ValueError(
                f"Ambiguous mask channels: "
                f"{selected_name} and {name}"
            )

    print("\nSelected mask channel:", selected_name)

    return label_mask


def create_colored_mask(label_mask, parts):

    height, width = label_mask.shape

    colored_mask = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    rng = np.random.default_rng(42)

    for part in parts:

        part_id = int(part["StencilValue"])

        color = rng.integers(
            60, 256, size=3
        ).astype(np.uint8)

        colored_mask[label_mask == part_id] = color

    return colored_mask


def analyze_components(label_mask, parts):

    records = []

    print("\nCOMPONENT INFORMATION")
    print("-" * 85)

    for part in parts:

        part_id = int(part["StencilValue"])
        part_name = part["Name"]

        part_mask = (
            label_mask == part_id
        ).astype(np.uint8)

        pixel_count = cv2.countNonZero(part_mask)

        record = {
            "part_id": part_id,
            "part_name": part_name,
            "pixel_count": pixel_count,
            "mask_status": "NOT_VISIBLE",
            "x": None,
            "y": None,
            "width": None,
            "height": None,
            "centroid_x": None,
            "centroid_y": None
        }

        if pixel_count > 0:

            x, y, w, h = cv2.boundingRect(part_mask)

            moments = cv2.moments(
                part_mask,
                binaryImage=True
            )

            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]

            record.update({
                "mask_status": "VISIBLE",
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "centroid_x": round(cx, 2),
                "centroid_y": round(cy, 2)
            })

        records.append(record)

        print(
            f"ID: {part_id:2d} | "
            f"Pixels: {pixel_count:8d} | "
            f"{record['mask_status']:12s} | "
            f"{part_name}"
        )

    return pd.DataFrame(records)


def annotate_mask(colored_mask, report):

    annotated = colored_mask.copy()

    for _, row in report.iterrows():

        if row["mask_status"] != "VISIBLE":
            continue

        x = int(row["x"])
        y = int(row["y"])
        w = int(row["width"])
        h = int(row["height"])

        cx = int(row["centroid_x"])
        cy = int(row["centroid_y"])

        part_id = int(row["part_id"])

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w - 1, y + h - 1),
            (255, 255, 255),
            3
        )

        cv2.circle(
            annotated,
            (cx, cy),
            6,
            (255, 255, 255),
            -1
        )

        cv2.putText(
            annotated,
            str(part_id),
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            6
        )

        cv2.putText(
            annotated,
            str(part_id),
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2
        )

    return annotated


def analyze_dataset(case_name):

    case_dir = DATA_DIR / case_name
    case_output = OUTPUT_DIR / case_name

    case_output.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 85)
    print(f"ANALYZING {case_name}")
    print("=" * 85)

    parts = load_mapping(case_dir)

    print("\nTotal listed components:", len(parts))

    images = {}

    image_paths = sorted(
        path for path in case_dir.iterdir()
        if path.suffix.lower() in
        [".png", ".jpg", ".jpeg", ".bmp"]
    )

    print("\nIMAGE INFORMATION")
    print("-" * 85)

    for path in image_paths:

        image = cv2.imread(
            str(path),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            print("Unable to load:", path.name)
            continue

        images[path.name] = image

        print(f"\nFilename: {path.name}")
        print(f"Shape: {image.shape}")
        print(f"Data type: {image.dtype}")
        print(f"Minimum value: {image.min()}")
        print(f"Maximum value: {image.max()}")

    mask_name = "Mask_00_00.bmp"

    if mask_name not in images:
        raise FileNotFoundError(mask_name)

    mask = images[mask_name]

    print("\nMASK INFORMATION")
    print("-" * 85)

    label_mask = decode_mask(mask, parts)

    print(
        "\nDecoded mask values:",
        np.unique(label_mask)
    )

    report = analyze_components(
        label_mask,
        parts
    )

    visible_count = int(
        (report["mask_status"] == "VISIBLE").sum()
    )

    not_visible_count = int(
        (report["mask_status"] == "NOT_VISIBLE").sum()
    )

    print("\nCOMPONENT SUMMARY")
    print("-" * 85)

    print("Total components:", len(parts))
    print("Visible components:", visible_count)
    print("Not visible components:", not_visible_count)

    print("\nComponents not visible in mask:")

    missing_visibility = report[
        report["mask_status"] == "NOT_VISIBLE"
    ]

    for _, row in missing_visibility.iterrows():

        print(
            f"ID {row['part_id']}: "
            f"{row['part_name']}"
        )

    # Save component information
    report.to_csv(
        case_output / "component_analysis.csv",
        index=False
    )

    # Save decoded mask
    cv2.imwrite(
        str(case_output / "decoded_mask.png"),
        label_mask
    )

    # Create colored segmentation mask
    colored_mask = create_colored_mask(
        label_mask,
        parts
    )

    cv2.imwrite(
        str(case_output / "colored_mask.png"),
        colored_mask
    )

    # Annotate component IDs
    annotated = annotate_mask(
        colored_mask,
        report
    )

    cv2.imwrite(
        str(case_output / "annotated_mask.png"),
        annotated
    )

    # Generate dataset overview
    columns = 2
    rows = (len(images) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 6 * rows),
        squeeze=False
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, (name, image) in zip(
        axes.flat,
        images.items()
    ):

        if name == mask_name:

            ax.imshow(
                cv2.cvtColor(
                    colored_mask,
                    cv2.COLOR_BGR2RGB
                )
            )

        elif image.ndim == 2:

            ax.imshow(image, cmap="gray")

        elif image.shape[2] == 4:

            ax.imshow(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2RGBA
                )
            )

        else:

            ax.imshow(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )
            )

        ax.set_title(name)
        ax.axis("off")

    plt.suptitle(
        f"VizExpert Dataset - {case_name}",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        case_output / "dataset_overview.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nOutput files saved in:")
    print(case_output)

    print(f"\n{case_name} analysis completed.")


if __name__ == "__main__":

    analyze_dataset("TestCase1")
    analyze_dataset("TestCase2")

    print("\n" + "=" * 85)
    print("DATASET ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 85)
