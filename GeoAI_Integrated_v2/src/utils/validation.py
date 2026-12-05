from pathlib import Path
import json

import numpy as np
import rasterio
from rasterio.windows import Window

from src.utils.scene_discovery import (
    discover_scenes,
    validate_required_bands,
    REQUIRED_BANDS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"

REPORT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"

REPORT_PATH = REPORT_DIR / "raw_input_validation_report.json"

READ_WINDOW_SIZE = 512


def validate_raster(file_path):
    """
    Check whether an individual raster can be opened and read.

    Raw bands are not required to share identical grids.
    """

    result = {
        "file": str(file_path),
        "valid": False,
        "errors": [],
        "warnings": [],
    }

    try:
        with rasterio.open(file_path) as src:

            result["width"] = src.width
            result["height"] = src.height
            result["band_count"] = src.count
            result["crs"] = str(src.crs) if src.crs else None
            result["dtype"] = list(src.dtypes)
            result["nodata"] = list(src.nodatavals)

            if src.width <= 0 or src.height <= 0:
                result["errors"].append(
                    "Invalid raster dimensions."
                )

            if src.count != 1:
                result["errors"].append(
                    "Expected a single-band raster."
                )

            if src.crs is None:
                result["errors"].append(
                    "Coordinate reference system is missing."
                )

            transform_values = (
                src.transform.a,
                src.transform.b,
                src.transform.c,
                src.transform.d,
                src.transform.e,
                src.transform.f,
            )

            if not all(np.isfinite(v) for v in transform_values):
                result["errors"].append(
                    "Raster transform contains non-finite values."
                )

            if src.width > 0 and src.height > 0 and src.count > 0:

                window = Window(
                    col_off=0,
                    row_off=0,
                    width=min(READ_WINDOW_SIZE, src.width),
                    height=min(READ_WINDOW_SIZE, src.height),
                )

                # Verify that raster data can actually be read.
                sample = src.read(
                    1,
                    window=window,
                    masked=True
                )

                result["sample_read_successful"] = True
                result["sample_shape"] = list(sample.shape)

            result["valid"] = len(result["errors"]) == 0

    except Exception as exc:

        result["errors"].append(
            f"{type(exc).__name__}: {exc}"
        )

    return result


def validate_scene(scene_dir, band_files):
    """
    Validate required band availability and individual raster integrity.

    Does not require raw bands to have matching dimensions or transforms.
    """

    band_check = validate_required_bands(band_files)

    result = {
        "scene": scene_dir.name,
        "scene_directory": str(scene_dir),
        "valid": False,
        "missing_bands": band_check["missing_bands"],
        "available_bands": band_check["available_bands"],
        "bands": {},
        "errors": [],
    }

    if not band_check["valid"]:

        result["errors"].append(
            "One or more required Sentinel-2 bands are missing."
        )

    for band in REQUIRED_BANDS:

        if band not in band_files:
            continue

        band_result = validate_raster(band_files[band])

        result["bands"][band] = band_result

        if not band_result["valid"]:

            result["errors"].append(
                f"{band} failed raster validation."
            )

    all_required_valid = all(
        band in result["bands"]
        and result["bands"][band]["valid"]
        for band in REQUIRED_BANDS
    )

    result["valid"] = (
        band_check["valid"]
        and all_required_valid
    )

    return result


def validate_dataset(input_dir=DEFAULT_INPUT_DIR):
    """
    Validate all discovered raw Sentinel-2 scenes.
    """

    input_dir = Path(input_dir)

    scenes = discover_scenes(input_dir)

    report = {
        "input_directory": str(input_dir),
        "required_bands": list(REQUIRED_BANDS),
        "total_scenes": len(scenes),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "overall_status": "NOT_RUN",
        "scenes": [],
    }

    for scene_dir, band_files in scenes.items():

        scene_result = validate_scene(
            scene_dir,
            band_files
        )

        report["scenes"].append(scene_result)

        if scene_result["valid"]:
            report["successful_scenes"] += 1
        else:
            report["failed_scenes"] += 1

    report["overall_status"] = (
        "PASS"
        if report["failed_scenes"] == 0
        and report["total_scenes"] > 0
        else "FAIL"
    )

    return report


def save_report(report, output_path=REPORT_PATH):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    return output_path


def main():

    print("RAW DATASET VALIDATION")
    print("-" * 50)

    report = validate_dataset()

    for scene in report["scenes"]:

        status = "PASS" if scene["valid"] else "FAIL"

        print(f"{scene['scene']}: {status}")

        for error in scene["errors"]:
            print(f"  ERROR: {error}")

    report_path = save_report(report)

    print("\nVALIDATION SUMMARY")
    print("-" * 50)

    print("Scenes discovered:", report["total_scenes"])
    print("Successful:", report["successful_scenes"])
    print("Failed:", report["failed_scenes"])
    print("Overall status:", report["overall_status"])
    print("Report:", report_path)


if __name__ == "__main__":
    main()