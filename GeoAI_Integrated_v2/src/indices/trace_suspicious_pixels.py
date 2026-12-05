
import json
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
ALIGNED_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
INDICES_DIR = PROJECT_ROOT / "data" / "processed" / "indices"

REPORT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"

INPUT_REPORT = REPORT_DIR / "suspicious_pixel_report.json"
OUTPUT_REPORT = REPORT_DIR / "pixel_origin_report.json"

BANDS = ["B02", "B03", "B04", "B08"]
EPSILON = 1e-6
MAX_SAMPLES = 20


def find_band(folder, band):

    pattern = re.compile(
        rf"(?<![A-Z0-9]){re.escape(band)}(?![A-Z0-9])",
        re.IGNORECASE
    )

    matches = [
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".tif", ".tiff"}
        and pattern.search(path.stem)
    ]

    if len(matches) > 1:
        raise ValueError(
            f"Multiple {band} files found in {folder}: {matches}"
        )

    return matches[0] if matches else None


def read_value(dataset, row, col):

    if not (
        0 <= row < dataset.height
        and 0 <= col < dataset.width
    ):
        return {
            "inside_raster": False
        }

    value = dataset.read(
        1,
        window=((row, row + 1), (col, col + 1)),
        masked=True
    )[0, 0]

    masked = bool(np.ma.is_masked(value))

    return {
        "inside_raster": True,
        "value": None if masked else float(value),
        "masked": masked,
    }


def inspect_raw_location(raw_path, x, y, coordinate_crs):

    if raw_path is None:
        return {"status": "RAW_FILE_NOT_FOUND"}

    with rasterio.open(raw_path) as src:

        if src.crs is None:
            return {"status": "RAW_CRS_MISSING"}

        if str(src.crs) != coordinate_crs:

            transformed_x, transformed_y = transform(
                coordinate_crs,
                src.crs,
                [x],
                [y]
            )

            x_raw = transformed_x[0]
            y_raw = transformed_y[0]

        else:
            x_raw, y_raw = x, y

        row, col = src.index(x_raw, y_raw)

        return {
            "status": "INSPECTED",
            "raw_file": str(raw_path),
            "raw_crs": str(src.crs),
            "raw_nodata": (
                float(src.nodata)
                if src.nodata is not None
                else None
            ),
            "raw_row": int(row),
            "raw_column": int(col),
            **read_value(src, row, col),
        }


def inspect_aligned_location(path, row, col):

    if path is None:
        return {"status": "ALIGNED_FILE_NOT_FOUND"}

    with rasterio.open(path) as src:

        center = read_value(src, row, col)

        neighborhood = []

        for r in range(max(0, row - 1), min(src.height, row + 2)):
            for c in range(max(0, col - 1), min(src.width, col + 2)):

                neighborhood.append({
                    "row": r,
                    "column": c,
                    **read_value(src, r, c)
                })

        return {
            "status": "INSPECTED",
            "file": str(path),
            "nodata": (
                float(src.nodata)
                if src.nodata is not None
                else None
            ),
            "center": center,
            "neighborhood_3x3": neighborhood,
        }


def inspect_scene(scene_name, scene_report):

    raw_scene = RAW_DIR / scene_name
    aligned_scene = ALIGNED_DIR / scene_name
    index_scene = INDICES_DIR / scene_name

    result = {
        "raw_band_files": {},
        "suspicious_B08_locations": [],
        "high_reflectance_samples": {},
        "near_zero_band_samples": {},
    }

    raw_paths = {}
    aligned_paths = {}

    for band in BANDS:

        raw_paths[band] = find_band(raw_scene, band)
        aligned_paths[band] = find_band(aligned_scene, band)

        result["raw_band_files"][band] = (
            str(raw_paths[band])
            if raw_paths[band] else None
        )

    # Trace suspicious B08 locations.
    samples = scene_report.get("B08_zero_pixel_samples", [])

    for sample in samples[:MAX_SAMPLES]:

        location = {
            "aligned_row": sample["row"],
            "aligned_column": sample["column"],
            "x": sample["x"],
            "y": sample["y"],
            "crs": sample["crs"],
            "bands": {},
        }

        for band in BANDS:

            location["bands"][band] = {
                "aligned": inspect_aligned_location(
                    aligned_paths[band],
                    sample["row"],
                    sample["column"]
                ),
                "original": inspect_raw_location(
                    raw_paths[band],
                    sample["x"],
                    sample["y"],
                    sample["crs"]
                ),
            }

        result["suspicious_B08_locations"].append(location)

    # Inspect high reflectance values in aligned bands.
    for band in BANDS:

        path = aligned_paths[band]

        if path is None:
            continue

        high_samples = []

        with rasterio.open(path) as src:

            data = src.read(1, masked=True).astype(np.float64)
            array = data.filled(np.nan)

            mask = (
                ~np.ma.getmaskarray(data)
                & np.isfinite(array)
                & (array > 1.0)
            )

            positions = np.argwhere(mask)[:MAX_SAMPLES]

            for row, col in positions:

                x, y = rasterio.transform.xy(
                    src.transform,
                    int(row),
                    int(col)
                )

                high_samples.append({
                    "row": int(row),
                    "column": int(col),
                    "value": float(array[row, col]),
                    "x": float(x),
                    "y": float(y),
                    "original": inspect_raw_location(
                        raw_paths[band],
                        x,
                        y,
                        str(src.crs)
                    )
                })

        result["high_reflectance_samples"][band] = {
            "sample_count": len(high_samples),
            "samples": high_samples,
        }

    # Inspect near-zero values in aligned bands.
    for band in BANDS:

        path = aligned_paths[band]

        if path is None:
            continue

        near_zero_samples = []

        with rasterio.open(path) as src:

            data = src.read(1, masked=True).astype(np.float64)
            array = data.filled(np.nan)

            mask = (
                ~np.ma.getmaskarray(data)
                & np.isfinite(array)
                & (np.abs(array) <= EPSILON)
            )

            positions = np.argwhere(mask)[:MAX_SAMPLES]

            for row, col in positions:

                x, y = rasterio.transform.xy(
                    src.transform,
                    int(row),
                    int(col)
                )

                near_zero_samples.append({
                    "row": int(row),
                    "column": int(col),
                    "value": float(array[row, col]),
                    "x": float(x),
                    "y": float(y),
                    "original": inspect_raw_location(
                        raw_paths[band],
                        x,
                        y,
                        str(src.crs)
                    )
                })

        result["near_zero_band_samples"][band] = {
            "sample_count": len(near_zero_samples),
            "samples": near_zero_samples,
        }

    return result


def main():

    if not INPUT_REPORT.exists():
        raise FileNotFoundError(INPUT_REPORT)

    with open(INPUT_REPORT, "r", encoding="utf-8") as file:
        source_report = json.load(file)

    output = {
        "total_scenes": len(source_report["results"]),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "results": {},
        "failures": {},
    }

    for scene_name, scene_report in source_report["results"].items():

        print(f"\nTracing {scene_name}")

        try:

            result = inspect_scene(
                scene_name,
                scene_report
            )

            output["results"][scene_name] = result
            output["successful_scenes"] += 1

            print(
                "  B08 locations inspected:",
                len(result["suspicious_B08_locations"])
            )

        except Exception as error:

            output["failed_scenes"] += 1
            output["failures"][scene_name] = str(error)

            print("  FAILED:", error)

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nPIXEL ORIGIN INSPECTION COMPLETED")
    print("Total scenes:", output["total_scenes"])
    print("Successful scenes:", output["successful_scenes"])
    print("Failed scenes:", output["failed_scenes"])
    print("Report:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()
