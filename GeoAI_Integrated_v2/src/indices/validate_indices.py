
import json
import re
from pathlib import Path

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALIGNED_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
INDICES_DIR = PROJECT_ROOT / "data" / "processed" / "indices"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "index_validation.json"

# Index definitions and their required source bands.
INDEX_BANDS = {
    "NDVI": ("B08", "B04"),
    "NDWI": ("B03", "B08"),
}

# Thresholds used to flag unusual pixels.
EXTREME_THRESHOLDS = {
    "NDVI": {
        "low": -0.5,
        "high": 0.9,
    },
    "NDWI": {
        "low": -0.5,
        "high": 0.5,
    },
}

EPSILON = 1e-6
RANGE_TOLERANCE = 1e-6


def discover_scenes():
    """Discover scene folders dynamically."""

    if not INDICES_DIR.exists():
        raise FileNotFoundError(
            f"Indices directory not found: {INDICES_DIR}"
        )

    return sorted(
        folder for folder in INDICES_DIR.iterdir()
        if folder.is_dir()
    )


def find_band_file(scene_dir, band_name):
    """Find a specific spectral band without hard-coded filenames."""

    if not scene_dir.exists():
        return None

    pattern = re.compile(
        rf"(?<![A-Z0-9]){re.escape(band_name)}(?![A-Z0-9])",
        re.IGNORECASE
    )

    matches = []

    for path in scene_dir.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue

        if pattern.search(path.stem):
            matches.append(path)

    if len(matches) > 1:
        raise ValueError(
            f"Multiple files found for {band_name} in {scene_dir}: "
            f"{matches}"
        )

    return matches[0] if matches else None


def read_raster(path):
    """Read raster data and preserve its validity mask."""

    with rasterio.open(path) as src:
        data = src.read(1, masked=True).astype(np.float64)
        array = data.filled(np.nan)

        metadata = {
            "width": src.width,
            "height": src.height,
            "crs": str(src.crs),
            "transform": tuple(src.transform),
            "bounds": tuple(src.bounds),
            "nodata": (
                float(src.nodata)
                if src.nodata is not None
                else None
            ),
        }

    valid = np.isfinite(array)

    return array, valid, metadata


def grids_match(first, second):
    """Check whether two rasters share the same spatial grid."""

    return (
        first["width"] == second["width"]
        and first["height"] == second["height"]
        and first["crs"] == second["crs"]
        and np.allclose(
            first["transform"],
            second["transform"],
            rtol=0,
            atol=1e-9
        )
        and np.allclose(
            first["bounds"],
            second["bounds"],
            rtol=0,
            atol=1e-8
        )
    )


def calculate_statistics(values):
    """Calculate descriptive statistics for valid pixels."""

    if values.size == 0:
        return {
            "valid_pixels": 0,
        }

    return {
        "valid_pixels": int(values.size),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "standard_deviation": float(np.std(values)),
        "percentile_2": float(np.percentile(values, 2)),
        "percentile_98": float(np.percentile(values, 98)),
    }


def inspect_index(
    scene_name,
    index_name,
    index_path,
    aligned_scene_dir
):
    """Inspect one index and its corresponding source bands."""

    index_array, index_valid, index_meta = read_raster(index_path)

    required_bands = INDEX_BANDS[index_name]

    source_data = {}
    source_valid = {}
    source_metadata = {}

    band_grid_checks = {}

    for band_name in required_bands:
        band_path = find_band_file(
            aligned_scene_dir,
            band_name
        )

        if band_path is None:
            raise FileNotFoundError(
                f"{band_name} not found for {scene_name}"
            )

        array, valid, metadata = read_raster(band_path)

        source_data[band_name] = array
        source_valid[band_name] = valid
        source_metadata[band_name] = metadata

        band_grid_checks[band_name] = grids_match(
            index_meta,
            metadata
        )

    grid_valid = all(band_grid_checks.values())

    if not grid_valid:
        return {
            "status": "FAILED",
            "reason": "Index and source-band grids do not match.",
            "grid_checks": band_grid_checks,
        }

    valid_mask = index_valid.copy()

    for band_name in required_bands:
        valid_mask &= source_valid[band_name]

    valid_values = index_array[valid_mask]

    thresholds = EXTREME_THRESHOLDS[index_name]

    below_minimum = valid_mask & (
        index_array < -1.0 - RANGE_TOLERANCE
    )

    above_maximum = valid_mask & (
        index_array > 1.0 + RANGE_TOLERANCE
    )

    low_extreme = valid_mask & (
        index_array < thresholds["low"]
    )

    high_extreme = valid_mask & (
        index_array > thresholds["high"]
    )

    exact_negative_one = valid_mask & np.isclose(
        index_array,
        -1.0,
        atol=RANGE_TOLERANCE,
        rtol=0
    )

    exact_positive_one = valid_mask & np.isclose(
        index_array,
        1.0,
        atol=RANGE_TOLERANCE,
        rtol=0
    )

    denominator = (
        source_data[required_bands[0]]
        + source_data[required_bands[1]]
    )

    denominator_valid = np.isfinite(denominator)

    near_zero_denominator = (
        valid_mask
        & denominator_valid
        & (np.abs(denominator) <= EPSILON)
    )

    extreme_mask = low_extreme | high_extreme

    source_diagnostics = {}

    for band_name in required_bands:
        band_array = source_data[band_name]

        selected = band_array[extreme_mask]

        source_diagnostics[band_name] = {
            "extreme_pixel_count": int(selected.size),
            "minimum_at_extremes": (
                float(np.min(selected))
                if selected.size else None
            ),
            "maximum_at_extremes": (
                float(np.max(selected))
                if selected.size else None
            ),
            "near_zero_source_pixels": int(
                np.count_nonzero(
                    extreme_mask
                    & (np.abs(band_array) <= EPSILON)
                )
            ),
        }

    statistics = calculate_statistics(valid_values)

    statistics.update({
        "outside_expected_range": int(
            np.count_nonzero(below_minimum)
            + np.count_nonzero(above_maximum)
        ),
        "below_minus_one": int(
            np.count_nonzero(below_minimum)
        ),
        "above_plus_one": int(
            np.count_nonzero(above_maximum)
        ),
        "low_extreme_pixels": int(
            np.count_nonzero(low_extreme)
        ),
        "high_extreme_pixels": int(
            np.count_nonzero(high_extreme)
        ),
        "exact_minus_one_pixels": int(
            np.count_nonzero(exact_negative_one)
        ),
        "exact_plus_one_pixels": int(
            np.count_nonzero(exact_positive_one)
        ),
        "near_zero_denominator_pixels": int(
            np.count_nonzero(near_zero_denominator)
        ),
        "invalid_index_pixels": int(
            np.count_nonzero(~index_valid)
        ),
        "invalid_source_pixels": int(
            np.count_nonzero(index_valid & ~valid_mask)
        ),
    })

    return {
        "status": "VALID",
        "grid_checks": band_grid_checks,
        "statistics": statistics,
        "source_band_diagnostics": source_diagnostics,
    }


def main():

    scenes = discover_scenes()

    if not scenes:
        raise RuntimeError(
            "No scene folders found in the indices directory."
        )

    report = {
        "total_scenes": len(scenes),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "results": {},
        "failures": {},
    }

    for scene_dir in scenes:

        scene_name = scene_dir.name

        print(f"\nInspecting {scene_name}")

        aligned_scene_dir = ALIGNED_DIR / scene_name

        if not aligned_scene_dir.exists():
            report["failed_scenes"] += 1
            report["failures"][scene_name] = (
                "Corresponding aligned scene folder not found."
            )
            continue

        scene_results = {}
        scene_failed = False

        for index_name in INDEX_BANDS:

            index_path = scene_dir / f"{index_name}.tif"

            if not index_path.exists():
                index_path = scene_dir / f"{index_name}.tiff"

            if not index_path.exists():
                scene_results[index_name] = {
                    "status": "FAILED",
                    "reason": "Index raster not found."
                }
                scene_failed = True
                continue

            try:
                result = inspect_index(
                    scene_name,
                    index_name,
                    index_path,
                    aligned_scene_dir
                )

                scene_results[index_name] = result

                if result["status"] != "VALID":
                    scene_failed = True

                else:
                    stats = result["statistics"]

                    print(
                        f"  {index_name}: "
                        f"{stats['valid_pixels']:,} valid pixels"
                    )

                    print(
                        f"    Extreme pixels: "
                        f"{stats['low_extreme_pixels'] + stats['high_extreme_pixels']:,}"
                    )

                    print(
                        f"    Outside range: "
                        f"{stats['outside_expected_range']:,}"
                    )

            except Exception as error:
                scene_results[index_name] = {
                    "status": "FAILED",
                    "reason": str(error),
                }
                scene_failed = True

        report["results"][scene_name] = scene_results

        if scene_failed:
            report["failed_scenes"] += 1
        else:
            report["successful_scenes"] += 1

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 50)
    print("INDEX QUALITY CONTROL COMPLETED")
    print("=" * 50)

    print(f"Total scenes: {report['total_scenes']}")
    print(f"Successful scenes: {report['successful_scenes']}")
    print(f"Failed scenes: {report['failed_scenes']}")

    print(f"\nReport saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
