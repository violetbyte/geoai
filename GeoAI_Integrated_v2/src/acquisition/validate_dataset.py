
"""
EVS - Sentinel-2 Environmental Monitoring System

Module: Dataset Validation
File: validate_dataset.py

Purpose:
    Validate Sentinel-2 satellite scenes before preprocessing.

Checks:
    1. Required spectral bands (B02, B03, B04, B08)
    2. Image dimensions
    3. Coordinate Reference System (CRS)
    4. Geographic bounds
    5. Spatial transform and pixel alignment
    6. NoData pixels
    7. NaN and infinity values
    8. Pixel-value statistics

Outputs:
    outputs/dataset_validation/validation_report.json
    outputs/dataset_validation/validation_report.csv
"""

import argparse
import csv
import json
import math

from pathlib import Path

import numpy as np
import rasterio


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# EVS project root directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Raw satellite image directory
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "raw"

# Validation report directory
REPORT_DIR = PROJECT_DIR / "outputs" / "dataset_validation"

# Required Sentinel-2 bands
REQUIRED_BANDS = ["B02", "B03", "B04", "B08"]

# Supported image formats
SUPPORTED_EXTENSIONS = {".tif", ".tiff"}


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def safe_float(value):
    """Convert a numerical value into a JSON-safe float."""

    value = float(value)

    if math.isfinite(value):
        return value

    return str(value)


def find_band_file(scene_dir, band):
    """
    Find the corresponding band file inside a scene folder.

    Returns:
        file_path, error_message
    """

    matches = [
        file for file in scene_dir.iterdir()
        if file.is_file()
        and file.stem.upper() == band
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if len(matches) == 0:
        return None, f"{band} is missing"

    if len(matches) > 1:
        return None, f"Multiple files found for {band}"

    return matches[0], None


# ============================================================
# 3. INDIVIDUAL BAND VALIDATION
# ============================================================

def inspect_band(file_path):
    """
    Inspect and validate an individual satellite band.

    Returns:
        Dictionary containing raster metadata,
        pixel statistics, warnings and errors.
    """

    result = {
        "file": file_path.name,
        "status": "VALID",
        "errors": [],
        "warnings": []
    }

    try:

        with rasterio.open(file_path) as src:

            # --------------------------------------------
            # Raster metadata
            # --------------------------------------------

            result["width"] = src.width
            result["height"] = src.height
            result["band_count"] = src.count

            result["crs"] = (
                str(src.crs) if src.crs else None
            )

            result["bounds"] = [
                safe_float(value)
                for value in src.bounds
            ]

            result["transform"] = [
                safe_float(value)
                for value in src.transform[:6]
            ]

            result["resolution"] = [
                safe_float(value)
                for value in src.res
            ]

            result["dtype"] = list(src.dtypes)

            result["nodata"] = (
                safe_float(src.nodata)
                if src.nodata is not None
                else None
            )

            result["total_pixels"] = (
                src.width * src.height
            )

            # --------------------------------------------
            # Basic raster validation
            # --------------------------------------------

            if src.count != 1:
                result["errors"].append(
                    f"Expected one band, found {src.count}"
                )

            if src.width <= 0 or src.height <= 0:
                result["errors"].append(
                    "Invalid image dimensions"
                )

            if src.crs is None:
                result["errors"].append(
                    "Missing CRS information"
                )

            if not np.all(np.isfinite(src.transform[:6])):
                result["errors"].append(
                    "Invalid spatial transform"
                )

            # --------------------------------------------
            # Pixel-value validation
            # --------------------------------------------

            if src.count >= 1 and src.width > 0 and src.height > 0:

                data = src.read(1, masked=True)

                raw_data = np.asarray(data.data)

                nodata_mask = np.ma.getmaskarray(data)

                finite_mask = np.isfinite(raw_data)

                valid_mask = (
                    (~nodata_mask) & finite_mask
                )

                valid_pixels = raw_data[valid_mask]

                result["valid_pixels"] = int(
                    valid_pixels.size
                )

                result["nodata_pixels"] = int(
                    np.count_nonzero(nodata_mask)
                )

                result["non_finite_pixels"] = int(
                    np.count_nonzero(~finite_mask)
                )

                # ----------------------------------------
                # Pixel statistics
                # ----------------------------------------

                if valid_pixels.size == 0:

                    result["errors"].append(
                        "No valid pixel values found"
                    )

                else:

                    result["minimum"] = safe_float(
                        np.min(valid_pixels)
                    )

                    result["maximum"] = safe_float(
                        np.max(valid_pixels)
                    )

                    result["mean"] = safe_float(
                        np.mean(valid_pixels)
                    )

                    result["standard_deviation"] = safe_float(
                        np.std(valid_pixels)
                    )

                    # Negative values are flagged,
                    # not automatically rejected.
                    if np.any(valid_pixels < 0):

                        result["warnings"].append(
                            "Negative pixel values detected"
                        )

                # ----------------------------------------
                # Data quality warnings
                # ----------------------------------------

                if result["non_finite_pixels"] > 0:

                    result["warnings"].append(
                        "NaN or infinite pixel values detected"
                    )

                if result["nodata_pixels"] > 0:

                    result["warnings"].append(
                        "NoData pixels detected"
                    )

    except Exception as error:

        result["errors"].append(
            f"Unable to read raster: {str(error)}"
        )

    if result["errors"]:
        result["status"] = "INVALID"

    return result


# ============================================================
# 4. CROSS-BAND SPATIAL ALIGNMENT VALIDATION
# ============================================================

def validate_alignment(band_results):
    """
    Compare the spatial properties of all available bands.

    Checks:
        - Dimensions
        - CRS
        - Geographic bounds
        - Affine transform
    """

    errors = []

    available_bands = [
        (band, result)
        for band, result in band_results.items()
        if result["status"] == "VALID"
    ]

    if len(available_bands) < 2:
        return errors

    reference_band, reference = available_bands[0]

    for band, result in available_bands[1:]:

        # --------------------------------------------
        # Dimension comparison
        # --------------------------------------------

        if (
            result["width"] != reference["width"]
            or result["height"] != reference["height"]
        ):

            errors.append(
                f"{band}: Dimensions do not match "
                f"{reference_band}"
            )

        # --------------------------------------------
        # CRS comparison
        # --------------------------------------------

        if result["crs"] != reference["crs"]:

            errors.append(
                f"{band}: CRS does not match "
                f"{reference_band}"
            )

        # --------------------------------------------
        # Spatial transform comparison
        # --------------------------------------------

        if not np.allclose(
            result["transform"],
            reference["transform"],
            rtol=0,
            atol=1e-10
        ):

            errors.append(
                f"{band}: Spatial transform does not match "
                f"{reference_band}"
            )

        # --------------------------------------------
        # Geographic bounds comparison
        # --------------------------------------------

        if not np.allclose(
            result["bounds"],
            reference["bounds"],
            rtol=0,
            atol=1e-9
        ):

            errors.append(
                f"{band}: Geographic bounds do not match "
                f"{reference_band}"
            )

    return errors


# ============================================================
# 5. SCENE VALIDATION
# ============================================================

def validate_scene(scene_dir):

    print("\n" + "-" * 55)
    print(f"VALIDATING SCENE: {scene_dir.name}")
    print("-" * 55)

    band_results = {}

    scene_errors = []

    # --------------------------------------------
    # Check required bands
    # --------------------------------------------

    for band in REQUIRED_BANDS:

        file_path, error = find_band_file(
            scene_dir,
            band
        )

        if error:

            band_results[band] = {
                "file": None,
                "status": "INVALID",
                "errors": [error],
                "warnings": []
            }

            scene_errors.append(error)

            continue

        # Inspect individual band
        result = inspect_band(file_path)

        band_results[band] = result

        if result["status"] == "INVALID":

            scene_errors.extend(result["errors"])

    # --------------------------------------------
    # Validate alignment
    # --------------------------------------------

    alignment_errors = validate_alignment(
        band_results
    )

    scene_errors.extend(alignment_errors)

    # --------------------------------------------
    # Display band results
    # --------------------------------------------

    for band, result in band_results.items():

        print(
            f"{band}: {result['status']}"
        )

        for error in result["errors"]:

            print(f"    ERROR: {error}")

        for warning in result["warnings"]:

            print(f"    WARNING: {warning}")

    # --------------------------------------------
    # Display alignment status
    # --------------------------------------------

    if alignment_errors:

        print("\nAlignment: FAILED")

        for error in alignment_errors:

            print(f"    ERROR: {error}")

    else:

        print("\nAlignment: PASSED")

    # --------------------------------------------
    # Final scene status
    # --------------------------------------------

    scene_status = (
        "VALID"
        if not scene_errors
        else "INVALID"
    )

    print(f"\nScene Status: {scene_status}")

    return {

        "scene": scene_dir.name,

        "status": scene_status,

        "errors": scene_errors,

        "bands": band_results,

        "alignment_errors": alignment_errors
    }


# ============================================================
# 6. JSON REPORT GENERATION
# ============================================================

def save_json_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "validation_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    print(
        f"\nJSON report saved: {report_path}"
    )


# ============================================================
# 7. CSV REPORT GENERATION
# ============================================================

def save_csv_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "validation_report.csv"
    )

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        # CSV header
        writer.writerow([

            "Scene",
            "Band",
            "Status",
            "Width",
            "Height",
            "CRS",
            "Minimum",
            "Maximum",
            "Mean",
            "Standard Deviation",
            "Valid Pixels",
            "NoData Pixels",
            "Non-Finite Pixels",
            "Errors",
            "Warnings"

        ])

        # Write scene information
        for scene in results["scenes"]:

            for band, data in scene["bands"].items():

                writer.writerow([

                    scene["scene"],

                    band,

                    data["status"],

                    data.get("width", ""),

                    data.get("height", ""),

                    data.get("crs", ""),

                    data.get("minimum", ""),

                    data.get("maximum", ""),

                    data.get("mean", ""),

                    data.get("standard_deviation", ""),

                    data.get("valid_pixels", ""),

                    data.get("nodata_pixels", ""),

                    data.get("non_finite_pixels", ""),

                    "; ".join(data["errors"]),

                    "; ".join(data["warnings"])

                ])

    print(
        f"CSV report saved: {report_path}"
    )


# ============================================================
# 8. MAIN VALIDATION PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Sentinel-2 Environmental Monitoring "
            "Dataset Validation"
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to the raw satellite dataset"
    )

    args = parser.parse_args()

    data_dir = args.data_dir.resolve()

    print("\n" + "=" * 60)

    print(
        "EVS - SENTINEL-2 DATASET VALIDATION"
    )

    print("=" * 60)

    print(f"\nDataset directory: {data_dir}")

    # --------------------------------------------
    # Verify dataset directory
    # --------------------------------------------

    if not data_dir.exists():

        print(
            "\nERROR: Dataset directory does not exist."
        )

        return 1

    if not data_dir.is_dir():

        print(
            "\nERROR: Dataset path is not a directory."
        )

        return 1

    # --------------------------------------------
    # Discover scene directories
    # --------------------------------------------

    scene_dirs = sorted(

        [

            path for path in data_dir.iterdir()

            if path.is_dir()

            and not path.name.startswith(".")

        ]

    )

    if not scene_dirs:

        print(
            "\nNo satellite scene directories found."
        )

        return 1

    # --------------------------------------------
    # Initialize report
    # --------------------------------------------

    results = {

        "project": "EVS",

        "dataset_directory": str(data_dir),

        "required_bands": REQUIRED_BANDS,

        "total_scenes": len(scene_dirs),

        "valid_scenes": 0,

        "invalid_scenes": 0,

        "scenes": []

    }

    # --------------------------------------------
    # Validate every scene
    # --------------------------------------------

    for scene_dir in scene_dirs:

        scene_result = validate_scene(
            scene_dir
        )

        results["scenes"].append(
            scene_result
        )

        if scene_result["status"] == "VALID":

            results["valid_scenes"] += 1

        else:

            results["invalid_scenes"] += 1

    # --------------------------------------------
    # Final summary
    # --------------------------------------------

    print("\n" + "=" * 60)

    print("FINAL DATASET VALIDATION SUMMARY")

    print("=" * 60)

    print(
        f"Total Scenes: {results['total_scenes']}"
    )

    print(
        f"Valid Scenes: {results['valid_scenes']}"
    )

    print(
        f"Invalid Scenes: {results['invalid_scenes']}"
    )

    # --------------------------------------------
    # Generate reports
    # --------------------------------------------

    save_json_report(results)

    save_csv_report(results)

    print("\n" + "=" * 60)

    print(
        "DATASET VALIDATION COMPLETED"
    )

    print("=" * 60)

    return 0


# ============================================================
# 9. EXECUTION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    raise SystemExit(main())
