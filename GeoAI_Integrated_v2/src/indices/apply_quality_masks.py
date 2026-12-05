
from pathlib import Path
import json

import numpy as np
import rasterio


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "indices"
MASK_DIR = PROJECT_ROOT / "data" / "processed" / "quality_masks"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "quality_controlled_indices"
REPORT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"

INDEX_NAMES = ("NDVI", "NDWI")


# ---------------------------------------------------------
# SINGLE-SCENE QUALITY MASK APPLICATION
# ---------------------------------------------------------

def apply_scene_mask(
    scene_dir,
    output_root=None,
    mask_root=None
):
    """
    Apply the common numerical-validity mask to one scene.

    Directories can be supplied by the central pipeline.
    """

    scene_dir = Path(scene_dir)
    scene = scene_dir.name

    output_root = (
        Path(output_root) if output_root else OUTPUT_DIR
    )

    mask_root = (
        Path(mask_root) if mask_root else MASK_DIR
    )

    if not scene_dir.exists():
        raise FileNotFoundError(
            f"Index scene directory not found: {scene_dir}"
        )

    mask_path = (
        mask_root / scene / "common_valid_mask.tif"
    )

    if not mask_path.exists():
        raise FileNotFoundError(
            f"Quality mask not found: {mask_path}"
        )

    with rasterio.open(mask_path) as mask_src:

        mask = mask_src.read(1) == 1
        mask_transform = mask_src.transform
        mask_crs = mask_src.crs
        mask_shape = mask_src.shape

    scene_output = output_root / scene
    scene_output.mkdir(parents=True, exist_ok=True)

    scene_results = {}

    for index_name in INDEX_NAMES:

        matches = [
            path
            for path in scene_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in (".tif", ".tiff")
            and path.stem.upper() == index_name
        ]

        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one {index_name} raster "
                f"in {scene_dir}; found {len(matches)}"
            )

        with rasterio.open(matches[0]) as src:

            data = (
                src.read(1, masked=True)
                .filled(np.nan)
                .astype(np.float32)
            )

            if (
                src.shape != mask_shape
                or src.transform != mask_transform
                or src.crs != mask_crs
            ):
                raise ValueError(
                    f"{index_name} grid does not match quality mask"
                )

            valid = (
                mask
                & np.isfinite(data)
                & (data >= -1)
                & (data <= 1)
            )

            cleaned = np.where(
                valid,
                data,
                np.nan
            ).astype(np.float32)

            profile = src.profile.copy()

            profile.update(
                dtype="float32",
                count=1,
                nodata=np.nan,
                compress="deflate"
            )

        output_path = (
            scene_output / f"{index_name}.tif"
        )

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as dst:
            dst.write(cleaned, 1)

        valid_values = cleaned[np.isfinite(cleaned)]

        scene_results[index_name] = {
            "valid_pixels": int(valid_values.size),
            "excluded_pixels": int(
                cleaned.size - valid_values.size
            ),
            "mean": (
                float(np.mean(valid_values))
                if valid_values.size else None
            ),
            "minimum": (
                float(np.min(valid_values))
                if valid_values.size else None
            ),
            "maximum": (
                float(np.max(valid_values))
                if valid_values.size else None
            ),
            "output": str(output_path)
        }

    return {
        "scene": scene,
        "status": "SUCCESS",
        "output_directory": str(scene_output),
        "indices": scene_results
    }


# ---------------------------------------------------------
# REUSABLE BATCH PROCESSING
# ---------------------------------------------------------

def run_quality_control(
    scene_dirs=None,
    input_dir=None,
    mask_root=None,
    output_dir=None,
    report_dir=None
):
    """Apply quality masks to supplied or discovered scenes."""

    input_dir = Path(input_dir) if input_dir else INDEX_DIR
    mask_root = Path(mask_root) if mask_root else MASK_DIR
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    report_dir = Path(report_dir) if report_dir else REPORT_DIR

    if scene_dirs is None:

        if not input_dir.exists():
            raise FileNotFoundError(
                f"Index directory not found: {input_dir}"
            )

        scene_dirs = sorted(
            folder
            for folder in input_dir.iterdir()
            if folder.is_dir()
        )

    else:

        scene_dirs = sorted(
            Path(path) for path in scene_dirs
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    failures = {}

    for scene_dir in scene_dirs:

        scene = scene_dir.name

        try:

            result = apply_scene_mask(
                scene_dir=scene_dir,
                output_root=output_dir,
                mask_root=mask_root
            )

            results[scene] = result

            print(f"{scene}: SUCCESS")

        except Exception as error:

            failures[scene] = str(error)

            print(
                f"{scene}: FAILED - {error}"
            )

    report = {
        "total_scenes": len(scene_dirs),
        "successful_scenes": len(results),
        "failed_scenes": len(failures),
        "results": results,
        "failures": failures
    }

    report_path = (
        report_dir / "quality_controlled_indices_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    report["report_path"] = str(report_path)

    print("\nQUALITY-CONTROLLED INDEX GENERATION COMPLETED")
    print(f"Successful scenes: {len(results)}")
    print(f"Failed scenes: {len(failures)}")
    print(f"Report: {report_path}")

    return report


# ---------------------------------------------------------
# STANDALONE EXECUTION
# ---------------------------------------------------------

def main():
    run_quality_control()


if __name__ == "__main__":
    main()
