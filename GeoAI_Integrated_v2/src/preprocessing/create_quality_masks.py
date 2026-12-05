
from pathlib import Path
import json

import numpy as np
import rasterio


# ---------------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "quality_masks"
REPORT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"

REQUIRED_BANDS = ("B02", "B03", "B04", "B08")

# Numerical tolerance only; this is not a reflectance threshold.
ZERO_TOLERANCE = 1e-6


# ---------------------------------------------------------
# SCENE AND BAND DISCOVERY
# ---------------------------------------------------------

def discover_scenes(input_dir=None):
    """Discover scene folders containing aligned band rasters."""

    input_dir = Path(input_dir) if input_dir else INPUT_DIR

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Aligned input directory does not exist: {input_dir}"
        )

    return sorted(
        folder
        for folder in input_dir.iterdir()
        if folder.is_dir()
        and any(
            path.is_file()
            and path.suffix.lower() in (".tif", ".tiff")
            for path in folder.rglob("*")
        )
    )


def find_band_file(scene_dir, band):
    """Find exactly one raster for the requested band."""

    scene_dir = Path(scene_dir)

    matches = [
        path
        for path in scene_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in (".tif", ".tiff")
        and path.stem.upper() == band
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {band} raster in {scene_dir}, "
            f"found {len(matches)}"
        )

    return matches[0]


# ---------------------------------------------------------
# SINGLE-SCENE QUALITY MASK GENERATION
# ---------------------------------------------------------

def create_scene_masks(scene_dir, output_root=None):
    """
    Generate individual band masks and a common valid-pixel mask.

    Validity is determined using:
    - Raster's existing mask/nodata information
    - Finite pixel values
    - Values greater than ZERO_TOLERANCE

    This does not perform cloud, shadow, or haze detection.
    """

    scene_dir = Path(scene_dir)
    output_root = Path(output_root) if output_root else OUTPUT_DIR

    if not scene_dir.exists() or not scene_dir.is_dir():
        raise NotADirectoryError(
            f"Scene directory does not exist: {scene_dir}"
        )

    band_data = {}
    band_masks = {}

    reference_profile = None
    reference_shape = None
    reference_transform = None
    reference_crs = None

    # Read and validate all required bands.
    for band in REQUIRED_BANDS:

        raster_path = find_band_file(scene_dir, band)

        with rasterio.open(raster_path) as src:

            data = src.read(1, masked=True).astype(np.float32)
            values = np.asarray(data.filled(np.nan))

            if reference_profile is None:
                reference_profile = src.profile.copy()
                reference_shape = src.shape
                reference_transform = src.transform
                reference_crs = src.crs

            else:
                if (
                    src.shape != reference_shape
                    or src.transform != reference_transform
                    or src.crs != reference_crs
                ):
                    raise ValueError(
                        f"{band} does not match the common scene grid"
                    )

            valid = (
                ~np.ma.getmaskarray(data)
                & np.isfinite(values)
                & (values > ZERO_TOLERANCE)
            )

            band_data[band] = values
            band_masks[band] = valid

    # A pixel is common-valid only if all required bands are valid.
    common_valid = np.logical_and.reduce(
        [band_masks[band] for band in REQUIRED_BANDS]
    )

    output_scene = output_root / scene_dir.name
    output_scene.mkdir(parents=True, exist_ok=True)

    output_profile = reference_profile.copy()
    output_profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=0,
        compress="deflate"
    )

    report = {
        "status": "SUCCESS",
        "scene": scene_dir.name,
        "input_directory": str(scene_dir),
        "output_directory": str(output_scene),
        "dimensions": {
            "height": int(reference_shape[0]),
            "width": int(reference_shape[1])
        },
        "bands": {},
        "common_mask": {}
    }

    # Save individual band masks.
    for band in REQUIRED_BANDS:

        mask_path = output_scene / f"{band}_valid_mask.tif"

        with rasterio.open(
            mask_path,
            "w",
            **output_profile
        ) as dst:
            dst.write(band_masks[band].astype(np.uint8), 1)

        values = band_data[band]
        finite = np.isfinite(values)

        valid_count = int(np.count_nonzero(band_masks[band]))

        report["bands"][band] = {
            "valid_pixels": valid_count,
            "invalid_pixels": int(band_masks[band].size - valid_count),
            "zero_or_near_zero_pixels": int(
                np.count_nonzero(
                    finite & (values <= ZERO_TOLERANCE)
                )
            ),
            "non_finite_pixels": int(
                np.count_nonzero(~finite)
            ),
            "mask_file": str(mask_path)
        }

    # Save common valid-pixel mask.
    common_path = output_scene / "common_valid_mask.tif"

    with rasterio.open(
        common_path,
        "w",
        **output_profile
    ) as dst:
        dst.write(common_valid.astype(np.uint8), 1)

    common_count = int(np.count_nonzero(common_valid))

    report["common_mask"] = {
        "valid_pixels": common_count,
        "invalid_pixels": int(common_valid.size - common_count),
        "mask_file": str(common_path)
    }

    return report


# ---------------------------------------------------------
# REUSABLE BATCH PROCESSING FUNCTION
# ---------------------------------------------------------

def run_quality_mask_generation(
    scene_dirs=None,
    input_dir=None,
    output_dir=None,
    report_dir=None
):
    """
    Generate quality masks for supplied scenes or discover them.

    This function is intended for use by the central pipeline.
    It does not require execution through main().
    """

    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    report_dir = Path(report_dir) if report_dir else REPORT_DIR

    if scene_dirs is None:
        scene_dirs = discover_scenes(input_dir)
    else:
        scene_dirs = sorted(Path(path) for path in scene_dirs)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    failures = {}

    for scene_dir in scene_dirs:

        try:
            result = create_scene_masks(
                scene_dir=scene_dir,
                output_root=output_dir
            )

            results[scene_dir.name] = result

            print(f"{scene_dir.name}: SUCCESS")

        except Exception as error:

            failures[scene_dir.name] = str(error)

            print(
                f"{scene_dir.name}: FAILED - {error}"
            )

    report = {
        "total_scenes": len(scene_dirs),
        "successful_scenes": len(results),
        "failed_scenes": len(failures),
        "zero_tolerance": ZERO_TOLERANCE,
        "validity_method": [
            "Existing raster mask and nodata information",
            "Finite pixel values",
            "Values greater than numerical zero tolerance"
        ],
        "cloud_shadow_haze_detection": False,
        "results": results,
        "failures": failures
    }

    report_path = report_dir / "quality_mask_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    report["report_path"] = str(report_path)

    print("\nQUALITY MASK GENERATION COMPLETED")
    print(f"Total scenes: {len(scene_dirs)}")
    print(f"Successful scenes: {len(results)}")
    print(f"Failed scenes: {len(failures)}")
    print(f"Report: {report_path}")

    return report


# ---------------------------------------------------------
# STANDALONE EXECUTION
# ---------------------------------------------------------

def main():
    run_quality_mask_generation()


if __name__ == "__main__":
    main()
