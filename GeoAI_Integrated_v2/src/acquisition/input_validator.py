
from pathlib import Path
import json

import rasterio

from src.utils.validation import validate_raster
from src.preprocessing.align_bands import (
    get_raster_metadata,
    find_common_bounds,
)


REQUIRED_BANDS = ("B02", "B03", "B04", "B08")


def validate_uploaded_scene(scene_dir, save_report=True):
    """
    Validate an uploaded Sentinel-2 scene.

    Supports different native band resolutions and grids.
    Checks individual raster integrity and common geographic
    coverage using the existing alignment implementation.
    """

    scene_dir = Path(scene_dir)

    result = {
        "scene": scene_dir.name,
        "scene_directory": str(scene_dir),
        "status": "FAIL",
        "valid": False,
        "required_bands": list(REQUIRED_BANDS),
        "bands": {},
        "errors": [],
        "warnings": [],
        "common_bounds": None,
    }

    if not scene_dir.exists() or not scene_dir.is_dir():
        result["errors"].append("Scene directory does not exist.")
        return result

    band_files = {}

    for band in REQUIRED_BANDS:

        candidates = [
            scene_dir / f"{band}.tif",
            scene_dir / f"{band}.tiff",
        ]

        existing = [path for path in candidates if path.is_file()]

        if len(existing) == 0:
            result["errors"].append(
                f"Missing required band: {band}"
            )
            continue

        if len(existing) > 1:
            result["errors"].append(
                f"Multiple files found for band: {band}"
            )
            continue

        band_files[band] = existing[0]

    metadata_collection = {}

    # Validate individual rasters.
    for band, file_path in band_files.items():

        band_result = validate_raster(file_path)

        result["bands"][band] = band_result

        if not band_result["valid"]:
            result["errors"].append(
                f"{band} failed individual raster validation."
            )
            continue

        try:
            metadata_collection[band] = get_raster_metadata(
                file_path
            )

        except Exception as exc:
            result["errors"].append(
                f"{band} metadata error: {type(exc).__name__}: {exc}"
            )

    # Perform spatial compatibility checks only if all
    # four required bands passed individual validation.
    all_bands_available = (
        set(band_files.keys()) == set(REQUIRED_BANDS)
    )

    all_bands_valid = (
        set(metadata_collection.keys()) == set(REQUIRED_BANDS)
    )

    if all_bands_available and all_bands_valid:

        try:

            reference_crs = metadata_collection["B02"]["crs"]

            common_bounds = find_common_bounds(
                metadata_collection,
                reference_crs
            )

            result["common_bounds"] = list(common_bounds)

            if not (
                common_bounds[0] < common_bounds[2]
                and common_bounds[1] < common_bounds[3]
            ):
                result["errors"].append(
                    "Invalid common geographic coverage."
                )

            result["spatial_compatibility"] = "PASS"

        except Exception as exc:

            result["spatial_compatibility"] = "FAIL"

            result["errors"].append(
                f"Spatial compatibility failed: "
                f"{type(exc).__name__}: {exc}"
            )

    else:

        result["spatial_compatibility"] = "NOT_CHECKED"

    result["valid"] = len(result["errors"]) == 0

    result["status"] = (
        "PASS" if result["valid"] else "FAIL"
    )

    if save_report:

        report_path = scene_dir / "upload_validation_report.json"

        with open(report_path, "w", encoding="utf-8") as file:

            json.dump(
                result,
                file,
                indent=4
            )

        result["report_path"] = str(report_path)

    return result
