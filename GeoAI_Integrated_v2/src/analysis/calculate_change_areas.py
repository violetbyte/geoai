
from pathlib import Path
import json
import csv
import math

import numpy as np
import rasterio

from src.analysis.area_calculations import (
    pixel_area_hectares as crs_pixel_area_hectares,
    row_pixel_areas,
    validate_area_grid,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHANGE_DIR = PROJECT_ROOT / "outputs" / "change_detection" / "rasters"
REPORT_DIR = PROJECT_ROOT / "outputs" / "change_detection"

INPUT_REPORT = REPORT_DIR / "change_detection_report.json"
OUTPUT_JSON = REPORT_DIR / "change_area_report.json"
OUTPUT_CSV = REPORT_DIR / "change_area_summary.csv"


def pixel_area_hectares(transform, row, crs=None):
    return crs_pixel_area_hectares(
        transform,
        row,
        crs,
    )


def calculate_area(array, transform, crs=None):

    pixel_areas = row_pixel_areas(
        transform,
        array.shape[0],
        crs,
        width=array.shape[1],
    )

    total_area = 0.0

    for row in range(array.shape[0]):
        pixel_count = np.count_nonzero(array[row])

        if pixel_count:
            total_area += pixel_count * pixel_areas[row]

    return round(total_area, 4)


def load_raster(path):
    with rasterio.open(path) as src:
        array = src.read(1, masked=True).filled(np.nan)
        array = array.astype(np.float32)

        profile = {
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height
        }

    return array, profile


def validate_thresholds(thresholds):
    required = ("NDVI", "NDWI")

    for name in required:
        if name not in thresholds:
            raise ValueError(
                f"Missing {name} threshold in change report."
            )

        value = float(thresholds[name])

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"Invalid {name} threshold: {value}"
            )


def analyse_pair(pair_dir, thresholds):
    ndvi_path = pair_dir / "NDVI_change.tif"
    ndwi_path = pair_dir / "NDWI_change.tif"

    if not ndvi_path.exists() or not ndwi_path.exists():
        raise FileNotFoundError(
            "Required NDVI_change.tif or NDWI_change.tif is missing."
        )

    ndvi, ndvi_info = load_raster(ndvi_path)
    ndwi, ndwi_info = load_raster(ndwi_path)

    if (
        ndvi_info["crs"] != ndwi_info["crs"]
        or ndvi_info["transform"] != ndwi_info["transform"]
        or ndvi.shape != ndwi.shape
    ):
        raise ValueError("NDVI and NDWI grids do not match.")

    transform = ndvi_info["transform"]
    crs = ndvi_info["crs"]

    validate_area_grid(
        transform,
        ndvi_info["width"],
        ndvi_info["height"],
        crs,
    )

    ndvi_threshold = float(thresholds["NDVI"])
    ndwi_threshold = float(thresholds["NDWI"])

    valid = np.isfinite(ndvi) & np.isfinite(ndwi)

    vegetation_decrease = (
        valid & (ndvi <= -ndvi_threshold)
    )

    vegetation_increase = (
        valid & (ndvi >= ndvi_threshold)
    )

    water_decrease = (
        valid & (ndwi <= -ndwi_threshold)
    )

    water_increase = (
        valid & (ndwi >= ndwi_threshold)
    )

    return {
        "pair": pair_dir.name,
        "valid_comparison_area_ha": calculate_area(
            valid, transform, crs
        ),
        "vegetation_decrease_area_ha": calculate_area(
            vegetation_decrease, transform, crs
        ),
        "vegetation_increase_area_ha": calculate_area(
            vegetation_increase, transform, crs
        ),
        "water_index_decrease_area_ha": calculate_area(
            water_decrease, transform, crs
        ),
        "water_index_increase_area_ha": calculate_area(
            water_increase, transform, crs
        )
    }


def run_change_area_analysis(
    change_dir=None,
    input_report=None,
    output_dir=None,
    pair_dirs=None,
    thresholds=None
):
    change_dir = Path(change_dir or CHANGE_DIR)
    input_report = Path(input_report or INPUT_REPORT)
    output_dir = Path(output_dir or REPORT_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)

    if thresholds is None:
        if not input_report.exists():
            raise FileNotFoundError(
                f"Change detection report not found: {input_report}"
            )

        with open(input_report, "r", encoding="utf-8") as file:
            report = json.load(file)

        thresholds = report["thresholds"]

    validate_thresholds(thresholds)

    if pair_dirs is None:
        if not change_dir.exists():
            raise FileNotFoundError(
                f"Change raster directory not found: {change_dir}"
            )

        pair_dirs = sorted(
            path for path in change_dir.iterdir()
            if path.is_dir()
        )
    else:
        pair_dirs = [Path(path) for path in pair_dirs]

    results = []
    failures = []

    for pair_dir in pair_dirs:
        try:
            result = analyse_pair(pair_dir, thresholds)
            results.append(result)

            print(f"Area calculated: {pair_dir.name}")

        except Exception as error:
            failures.append({
                "pair": pair_dir.name,
                "error": str(error)
            })

            print(f"Failed: {pair_dir.name}: {error}")

    output = {
        "unit": "hectares",
        "calculation_method": (
            "CRS-aware pixel area: geodesic ellipsoidal pixel "
            "polygons for geographic CRS; affine determinant with "
            "CRS linear-unit conversion for projected CRS."
        ),
        "interpretation": (
            "Threshold-based spectral-index change estimates; "
            "not independently verified land-cover changes."
        ),
        "pairs_processed": len(results),
        "failure_count": len(failures),
        "failures": failures,
        "results": results
    }

    output_json = output_dir / "change_area_report.json"
    output_csv = output_dir / "change_area_summary.csv"

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    if results:
        with open(
            output_csv, "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0].keys())
            )
            writer.writeheader()
            writer.writerows(results)

    print("\nCHANGE AREA CALCULATION COMPLETED")
    print(f"Pairs processed: {len(results)}")
    print(f"Failed pairs: {len(failures)}")
    print(f"JSON report: {output_json}")
    print(f"CSV report: {output_csv}")

    return output


def main():
    run_change_area_analysis()


if __name__ == "__main__":
    main()
