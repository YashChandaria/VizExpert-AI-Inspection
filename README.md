# AI-Based Industrial Assembly Inspection System

### VizExpert – AI Developer Intern Assignment

**Developed by:** Yash Chandaria  
**Problem Statement:** Problem 1 – Component Presence and Absence Detection

---

## 1. Project Overview

The AI-Based Industrial Assembly Inspection System is a computer vision solution designed to automatically inspect physical mechanical assemblies by comparing them with their corresponding CAD models.

The system uses CAD images, physical assembly images, segmentation masks, and JSON-based component mappings to identify individual mechanical components and determine their presence or absence.

The project also provides an interactive Streamlit dashboard for visual inspection, component-level analysis, missing component identification, and downloadable inspection reports.

---

## 2. Problem Statement

Industrial assembly inspection is often performed manually, making the process time-consuming and susceptible to human error.

The objective of this project is to develop an automated inspection system that:

- Identifies components listed in the provided JSON file.
- Extracts individual component regions using CAD segmentation masks.
- Compares CAD components with physical assembly images.
- Detects present and potentially missing components.
- Highlights present components in both CAD and physical images.
- Highlights expected locations of absent components in physical images.
- Generates detailed component-level inspection reports.
- Reports uncertain or non-visible components without making unsupported predictions.

This implementation focuses on Problem Statement 1 of the VizExpert AI Developer Intern Assignment.

---

## 3. Key Features

- Automated dataset analysis
- JSON-based component identification
- CAD segmentation mask decoding
- Individual component extraction
- Connected component-based mask refinement
- Image registration and alignment analysis
- Reference-based component matching
- CAD-to-real component matching
- Structural Similarity Index (SSIM)
- Histogram of Oriented Gradients (HOG)
- Gradient and boundary similarity analysis
- Component presence and absence classification
- Missing component visualization
- Interactive Streamlit dashboard
- Component-level search and filtering
- CSV and JSON inspection reports
- Support for multiple test cases
- Uncertainty-aware inspection decisions

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and computer vision |
| NumPy | Numerical and pixel-level operations |
| Pandas | Component analysis and report generation |
| Scikit-image | SSIM and HOG feature extraction |
| Matplotlib | Data visualization |
| Pillow | Image handling |
| Streamlit | Interactive inspection dashboard |
| JSON | Component metadata and stencil mapping |
| Git and GitHub | Version control and source code management |

The system uses classical computer vision and feature-based inspection techniques without requiring custom deep learning model training.

---

## 5. System Architecture

```mermaid
flowchart TD
    A[Input Dataset] --> B[Dataset Analysis]
    B --> C[JSON Mapping and Mask Decoding]
    C --> D[Component Extraction]
    D --> E[Mask Refinement]
    E --> F[Image Registration]
    F --> G[Feature Extraction]

    G --> H[Reference-Based Matching]
    G --> I[CAD-to-Real Matching]

    H --> J[Component Classification]
    I --> J

    J --> K[Present]
    J --> L[Absent]
    J --> M[Uncertain]
    J --> N[Not Visible]

    K --> O[Visualization Engine]
    L --> O
    M --> O
    N --> O

    O --> P[Streamlit Dashboard]
    O --> Q[CSV and JSON Reports]
    O --> R[Annotated Inspection Images]
```

---

## 6. Dataset Description

The provided dataset consists of two test cases containing CAD models, physical assembly images, segmentation masks, and JSON component mappings.

### TestCase1

Contains a mechanical box assembly with multiple fasteners, washers, nuts, and structural components.

Files:

- `FG_00.png` – CAD model image
- `BG_00.png` – Physical reference assembly image
- `BG_00_TestImage.png` – Modified assembly image
- `BG_00_TestImage2.png` – Modified assembly image
- `BG_00_TestImage3.png` – Modified assembly image
- `Mask_00_00.bmp` – CAD segmentation mask
- `0000.json` – Component metadata and stencil values

### TestCase2

Contains a mechanical assembly with a rectangular side cover and multiple bolts.

Files:

- `FG_00.png` – CAD model image
- `BG_00.png` – Physical assembly image
- `Mask_00_00.bmp` – CAD segmentation mask
- `0000.json` – Component metadata and stencil values

### Dataset Summary

| Parameter | Value |
|---|---:|
| Total test cases | 2 |
| CAD model images | 2 |
| Physical inspection images | 5 |
| Components listed per test case | 32 |
| Total component inspection records | 160 |

The 160 inspection records include repeated inspections of the same components across different physical images.

---

## 7. Project Structure

```text
VizExpert-AI-Inspection/
│
├── data/
│   ├── TestCase1/
│   │   ├── FG_00.png
│   │   ├── BG_00.png
│   │   ├── BG_00_TestImage.png
│   │   ├── BG_00_TestImage2.png
│   │   ├── BG_00_TestImage3.png
│   │   ├── Mask_00_00.bmp
│   │   └── 0000.json
│   │
│   └── TestCase2/
│       ├── FG_00.png
│       ├── BG_00.png
│       ├── Mask_00_00.bmp
│       └── 0000.json
│
├── src/
│   ├── part_extraction.py
│   ├── mask_refinement.py
│   ├── alignment_analysis.py
│   ├── image_alignment.py
│   ├── feature_matching.py
│   ├── part_detection.py
│   └── visualization.py
│
├── outputs/
│   ├── TestCase1/
│   ├── TestCase2/
│   ├── overall_feature_report.csv
│   └── overall_inspection_report.csv
│
├── analyze_dataset.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The dataset and generated outputs may be distributed separately through Google Drive.

---

## 8. Methodology

### 8.1 Dataset Analysis

The dataset analysis module examines:

- Image dimensions
- Image channels
- Segmentation mask values
- JSON component mappings
- Component pixel areas
- Component visibility

The module generates component analysis reports and annotated segmentation masks.

### 8.2 Segmentation Mask Decoding

Each mechanical component is associated with a unique stencil value defined in the JSON metadata.

The segmentation mask is decoded using the channel containing the stencil labels.

For each component, a binary mask is generated by selecting pixels corresponding to its stencil value.

This establishes the relationship between:

- Component ID
- Component name
- Expected component location
- Visible component region

### 8.3 Component Extraction

Individual component regions are extracted from the CAD model using their corresponding binary masks.

Bounding boxes and component regions of interest (ROIs) are generated for subsequent feature extraction and comparison.

### 8.4 Mask Refinement

Some segmentation masks contain fragmented regions, scattered pixels, or extremely small visible areas.

Connected component analysis is used to refine these masks and reduce unreliable regions.

The refinement process considers:

- Original component area
- Refined component area
- Mask density
- Retained pixel ratio
- Component visibility

Components with insufficient visual information are marked as uncertain instead of being incorrectly classified as absent.

### 8.5 Image Registration

The image registration module attempts to establish spatial correspondence between the CAD model and physical assembly image.

The implemented approach includes:

- Grayscale conversion
- Contrast enhancement using CLAHE
- SIFT feature extraction
- FLANN-based feature matching
- Lowe's ratio test
- RANSAC-based transformation estimation
- Affine and homography transformation evaluation

When insufficient reliable feature correspondences are available, the system retains the original image coordinates.

For the supplied dataset, the registration module selected the identity transformation because reliable transformation estimation could not be established.

This fallback does not guarantee pixel-perfect alignment.

### 8.6 Feature Extraction

Multiple visual features are extracted to compare expected and observed component regions.

#### Structural Similarity Index (SSIM)

Measures structural similarity between reference and inspected component regions.

#### Histogram of Oriented Gradients (HOG)

Captures local edge orientations and component shape characteristics.

#### Gradient Similarity

Compares image intensity gradients to evaluate structural consistency.

#### Boundary Similarity

Measures the correspondence between expected CAD component boundaries and observed image edges.

#### Edge Strength Analysis

Evaluates local structural information and provides additional evidence of component appearance changes.

### 8.7 Component Matching

The system implements two complementary matching strategies.

#### Reference-Based Matching

Used for TestCase1, where a physical reference assembly image is available.

Each inspection image is compared with the corresponding component region in the reference image.

The combined reference similarity score is calculated using:

```text
Reference Score =
    0.45 × SSIM
  + 0.30 × HOG Similarity
  + 0.25 × Gradient Similarity
```

#### CAD-to-Real Matching

Used for TestCase2, where a complete physical reference image is unavailable.

The physical component region is compared directly with the corresponding CAD component region.

```text
CAD Score =
    0.50 × Boundary Similarity
  + 0.30 × HOG Similarity
  + 0.20 × Gradient Similarity
```

These weights are heuristic parameters selected for the prototype and have not been independently optimized.

### 8.8 Component Classification

Each component is assigned one of four inspection statuses.

| Status | Description |
|---|---|
| PRESENT | Sufficient visual evidence of component presence |
| ABSENT | Visual evidence suggests that the expected component is missing |
| UNCERTAIN | Insufficient or ambiguous matching evidence |
| NOT_VISIBLE | Component has no visible region in the supplied CAD segmentation mask |

Separate matching criteria are used for reference-based and CAD-based inspection.

Similarity scores are not calibrated probabilities.

### 8.9 Assembly-Level Inspection

The component-level predictions are aggregated to determine the overall assembly inspection status.

| Assembly Status | Description |
|---|---|
| PASS | All required components have sufficient presence evidence |
| FAIL | One or more components are predicted as absent |
| REVIEW_REQUIRED | One or more components cannot be reliably verified |

---

## 9. Visualization

The visualization module generates annotated CAD and physical assembly images.

### Color Convention

| Color | Meaning |
|---|---|
| Green | Present component |
| Red | Predicted absent component |
| Orange | Uncertain component |
| Gray / Unhighlighted | Non-visible or insufficiently localized component |

Absent components are highlighted at their expected locations rather than as actual detected objects.

The system generates the following visualization files for each inspection image:

- `cad_annotated.png`
- `real_annotated.png`
- `missing_parts.png`
- `present_parts.png`
- `inspection_comparison.png`
- `inspection_dashboard.png`

A total of 30 visualization files are generated across the five physical inspection images.

---

## 10. Installation and Setup

### Prerequisites

- Python 3.10 or compatible version
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/YashChandaria/VizExpert-AI-Inspection.git
cd VizExpert-AI-Inspection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Prepare the Dataset

Place the assignment-provided dataset inside the `data/` directory using the project structure described above.

Ensure that the original filenames and test case folder names are preserved.

---

## 11. Running the Inspection Pipeline

Execute the following commands from the root project directory.

### Dataset Analysis

```bash
python analyze_dataset.py
```

### Component Extraction

```bash
python -m src.part_extraction
```

### Mask Refinement

```bash
python -m src.mask_refinement
```

### Alignment Analysis

```bash
python -m src.alignment_analysis
```

### Image Registration

```bash
python -m src.image_alignment
```

### Feature Matching

```bash
python -m src.feature_matching
```

### Component Detection

```bash
python -m src.part_detection
```

### Visualization Generation

```bash
python -m src.visualization
```

The generated reports and inspection images are saved inside the `outputs/` directory.

---

## 12. Streamlit Dashboard

To launch the interactive inspection dashboard:

```bash
python -m streamlit run app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

The dashboard provides:

- Test case selection
- Inspection image selection
- Assembly inspection status
- CAD and physical image comparison
- Present component visualization
- Missing component visualization
- Component-level inspection results
- Component similarity scores
- Component search and filtering
- Inspection statistics
- Downloadable inspection reports

---

## 13. Experimental Results

The system successfully processed both test cases and all five physical inspection images.

### Component-Level Results

| Test Case | Inspection Image | Present | Absent | Uncertain | Not Visible |
|---|---|---:|---:|---:|---:|
| TestCase1 | BG_00.png | 14 | 0 | 15 | 3 |
| TestCase1 | BG_00_TestImage.png | 12 | 2 | 15 | 3 |
| TestCase1 | BG_00_TestImage2.png | 12 | 0 | 17 | 3 |
| TestCase1 | BG_00_TestImage3.png | 13 | 0 | 16 | 3 |
| TestCase2 | BG_00.png | 4 | 2 | 16 | 10 |
| **Total** | **5 Images** | **55** | **4** | **79** | **22** |

### Overall Inspection Summary

| Metric | Result |
|---|---:|
| Test cases processed | 2 |
| Physical images processed | 5 |
| Component inspection records | 160 |
| Predicted present components | 55 |
| Predicted absent components | 4 |
| Uncertain component records | 79 |
| Non-visible component records | 22 |
| Definite classifications | 59 |
| Overall classification coverage | 36.88% |
| Coverage of reliable mask records | 92.19% |

Classification coverage is calculated as:

```text
Coverage = (Present + Absent) / Total Records × 100

Coverage = (55 + 4) / 160 × 100

Coverage = 36.88%
```

The reported coverage represents the proportion of records receiving definite classifications. It does not represent detection accuracy.

### Assembly-Level Results

| Test Case | Inspection Image | Assembly Status |
|---|---|---|
| TestCase1 | BG_00.png | REVIEW_REQUIRED |
| TestCase1 | BG_00_TestImage.png | FAIL |
| TestCase1 | BG_00_TestImage2.png | REVIEW_REQUIRED |
| TestCase1 | BG_00_TestImage3.png | REVIEW_REQUIRED |
| TestCase2 | BG_00.png | FAIL |

### Predicted Missing Components

| Test Case | Image | Component ID | Component Name | Similarity Score |
|---|---|---:|---|---:|
| TestCase1 | BG_00_TestImage.png | 10 | large_washer_1 | 0.4403 |
| TestCase1 | BG_00_TestImage.png | 24 | hex nut style 1 gradeab_iso-7_BRep_1.021 | 0.3119 |
| TestCase2 | BG_00.png | 30 | Bolts_M8_2 | 0.4552 |
| TestCase2 | BG_00.png | 31 | Bolts_M8_1 | 0.3138 |

The missing-component predictions are consistent with visible changes in the supplied inspection images. Exact component ID correspondence and classification accuracy require further ground-truth validation.

The TestCase1 reference image is compared against itself and therefore is not an independent evaluation sample.

---

## 14. Generated Outputs

The system generates multiple supporting files throughout the inspection pipeline.

| Output | Description |
|---|---|
| Component analysis reports | Component metadata and visibility information |
| Decoded segmentation masks | Pixel-level component labels |
| Colored segmentation masks | Visual representation of individual components |
| Refined masks | Processed component segmentation regions |
| Extracted component images | Individual component regions |
| Registration comparisons | CAD and physical image alignment analysis |
| Feature matching reports | Component-level similarity measurements |
| Inspection reports | Component predictions and inspection status |
| Annotated images | Highlighted present and absent components |
| Inspection dashboards | Visual inspection summaries |

Important consolidated reports:

```text
outputs/overall_feature_report.csv
outputs/overall_inspection_report.csv
```

---

## 15. Project Strengths

- Modular and maintainable Python implementation.
- Automated inspection pipeline.
- Component-level inspection using CAD segmentation masks.
- Support for both reference-based and CAD-to-real matching.
- Multiple complementary visual similarity features.
- Explainable component-level predictions.
- Explicit handling of uncertain and non-visible components.
- Interactive visualization and inspection dashboard.
- No requirement for custom model training.
- Exportable inspection results for further analysis.

---

## 16. Current Limitations

- CAD and physical images may differ in color, lighting, texture, and material appearance.
- Some components are partially or completely occluded.
- Small and fragmented segmentation masks provide insufficient visual information.
- Rotated or visually altered components may receive lower similarity scores even when present.
- Image registration depends on the availability of reliable feature correspondences.
- The current system relies on heuristic feature weights and classification thresholds.
- The available dataset contains a limited number of inspection images.
- Independent component-level ground-truth validation has not yet been completed.
- Accuracy, precision, recall, and F1-score have therefore not been established.
- Components that cannot be observed from the supplied viewpoint require additional images or manual inspection.

The system is intended as a working proof of concept rather than a fully validated production-grade industrial inspection solution.

---

## 17. Future Enhancements

Potential improvements include:

- Rotation-invariant component matching.
- Adaptive segmentation mask refinement.
- Component-level local image alignment.
- Improved CAD-to-real feature matching.
- Adaptive classification thresholds.
- Partial defect and component damage detection.
- Pretrained deep learning-based feature extraction.
- Multi-view assembly inspection.
- Ground-truth-based performance evaluation.
- Real-time camera-based inspection.
- Automated industrial quality control integration.
- Component position and dimensional verification.

---

## 18. Applications

The proposed system can be extended to various industrial applications:

- Manufacturing quality control
- Mechanical assembly verification
- Missing fastener detection
- Industrial visual inspection
- Automated production line inspection
- CAD-based assembly validation
- Maintenance and inspection assistance
- Manufacturing defect analysis

---

## 19. Submission and Supporting Files

### Source Code

GitHub Repository:

https://github.com/YashChandaria/VizExpert-AI-Inspection

### Output and Supporting Files

Google Drive:

[Insert Output Files Google Drive Link Here]

### Complete Assignment Submission

Google Drive:

[Insert Complete Submission Google Drive Link Here]

The supporting files contain generated inspection reports, annotated images, visualization outputs, and additional project documentation.

The original assignment dataset is not redistributed publicly unless permitted by the dataset provider.

---

## 20. Conclusion

The AI-Based Industrial Assembly Inspection System demonstrates a practical computer vision approach for identifying present and potentially missing mechanical components using CAD models, segmentation masks, and physical assembly images.

The implemented pipeline integrates dataset analysis, component extraction, mask refinement, image registration, feature matching, classification, and visualization into a unified inspection workflow.

The system successfully processes both provided test cases and generates component-level inspection results, including four missing-component predictions.

The interactive Streamlit dashboard makes the inspection results accessible and interpretable.

While further improvements and independent validation are required for production deployment, the project establishes a functional foundation for automated CAD-assisted industrial assembly inspection.

---

## 21. Author

**Yash Chandaria**

AI Developer Intern Assignment – VizExpert

GitHub: https://github.com/YashChandaria

---

## 22. Acknowledgements

I would like to thank VizExpert for providing the assignment and the opportunity to explore computer vision-based industrial assembly inspection.

The CAD models, physical assembly images, segmentation masks, and component metadata used in this project were provided as part of the assignment.

---

**Developed for the VizExpert AI Developer Intern Assignment.**
