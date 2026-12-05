
from pathlib import Path
import json

import numpy as np
import rasterio


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALIGNED_DIR = PROJECT_ROOT / "data/processed/aligned"
INDEX_DIR = PROJECT_ROOT / "data/processed/quality_controlled_indices"
MASK_DIR = PROJECT_ROOT / "data/processed/quality_masks"

OUTPUT_DIR = PROJECT_ROOT / "data/processed/features"
REPORT_DIR = PROJECT_ROOT / "outputs/dataset_validation"

FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI"]


# ---------------------------------------------------------
# SINGLE-SCENE FEATURE PREPARATION
# ---------------------------------------------------------

def prepare_scene_features(
    scene_dir,
    output_dir=None,
    index_root=None,
    mask_root=None
):
    """
    Prepare a six-band feature raster for one scene.

    All input and output directories can be supplied by
    the central pipeline.
    """

    scene_dir = Path(scene_dir)
    scene = scene_dir.name

    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    index_root = Path(index_root) if index_root else INDEX_DIR
    mask_root = Path(mask_root) if mask_root else MASK_DIR

    if not scene_dir.exists():
        raise FileNotFoundError(
            f"Aligned scene directory not found: {scene_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        scene_dir / "B02.tif",
        scene_dir / "B03.tif",
        scene_dir / "B04.tif",
        scene_dir / "B08.tif",
        index_root / scene / "NDVI.tif",
        index_root / scene / "NDWI.tif"
    ]

    mask_path = mask_root / scene / "common_valid_mask.tif"

    missing = [
        str(path)
        for path in paths + [mask_path]
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing required files: {missing}"
        )

    arrays = []
    reference_profile = None
    reference_shape = None

    # Read all six feature layers.
    for path in paths:

        with rasterio.open(path) as src:

            array = (
                src.read(1, masked=True)
                .filled(np.nan)
                .astype(np.float32)
            )

            if reference_profile is None:

                reference_profile = src.profile.copy()
                reference_shape = src.shape

            else:

                if (
                    src.shape != reference_shape
                    or src.transform != reference_profile["transform"]
                    or src.crs != reference_profile["crs"]
                ):
                    raise ValueError(
                        f"Grid mismatch in feature: {path.name}"
                    )

            arrays.append(array)

    # Validate the common quality mask.
    with rasterio.open(mask_path) as mask_src:

        if (
            mask_src.shape != reference_shape
            or mask_src.transform != reference_profile["transform"]
            or mask_src.crs != reference_profile["crs"]
        ):
            raise ValueError(
                "Quality mask grid does not match feature grids."
            )

        valid_mask = (
            mask_src.read(1, masked=True).filled(0) == 1
        )

    # Stack features in the fixed K4 training order.
    features = np.stack(arrays, axis=0)

    valid_mask &= np.all(
        np.isfinite(features),
        axis=0
    )

    features[:, ~valid_mask] = np.nan

    profile = reference_profile.copy()

    profile.update(
        driver="GTiff",
        count=len(FEATURE_NAMES),
        dtype="float32",
        nodata=np.nan,
        compress="deflate"
    )

    output_path = output_dir / f"{scene}_features.tif"

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as dst:

        dst.write(features)

        for index, name in enumerate(FEATURE_NAMES, 1):
            dst.set_band_description(index, name)

    return {
        "scene": scene,
        "status": "SUCCESS",
        "output": str(output_path),
        "valid_pixels": int(np.count_nonzero(valid_mask)),
        "total_pixels": int(valid_mask.size),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES.copy()
    }


# ---------------------------------------------------------
# REUSABLE BATCH PROCESSING
# ---------------------------------------------------------

def run_feature_preparation(
    scene_dirs=None,
    aligned_dir=None,
    index_root=None,
    mask_root=None,
    output_dir=None,
    report_dir=None
):
    """Prepare features for supplied or discovered scenes."""

    aligned_dir = Path(aligned_dir) if aligned_dir else ALIGNED_DIR
    index_root = Path(index_root) if index_root else INDEX_DIR
    mask_root = Path(mask_root) if mask_root else MASK_DIR
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    report_dir = Path(report_dir) if report_dir else REPORT_DIR

    if scene_dirs is None:

        if not aligned_dir.exists():
            raise FileNotFoundError(
                f"Aligned data directory not found: {aligned_dir}"
            )

        scene_dirs = sorted(
            folder
            for folder in aligned_dir.iterdir()
            if folder.is_dir()
        )

    else:

        scene_dirs = sorted(
            Path(path) for path in scene_dirs
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "features": FEATURE_NAMES,
        "successful_scenes": [],
        "failed_scenes": [],
        "total_scenes": len(scene_dirs)
    }

    for scene_dir in scene_dirs:

        scene = scene_dir.name

        try:

            result = prepare_scene_features(
                scene_dir=scene_dir,
                output_dir=output_dir,
                index_root=index_root,
                mask_root=mask_root
            )

            report["successful_scenes"].append(result)

            print(f"Prepared: {scene}")

        except Exception as error:

            report["failed_scenes"].append({
                "scene": scene,
                "error": str(error)
            })

            print(f"Failed: {scene}: {error}")

    report_path = (
        report_dir / "feature_preparation_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    report["report_path"] = str(report_path)

    print("\nFEATURE PREPARATION COMPLETED")
    print(
        f"Successful scenes: "
        f"{len(report['successful_scenes'])}"
    )
    print(
        f"Failed scenes: "
        f"{len(report['failed_scenes'])}"
    )
    print(f"Report: {report_path}")

    return report


# ---------------------------------------------------------
# STANDALONE EXECUTION
# ---------------------------------------------------------

def main():
    run_feature_preparation()


if __name__ == "__main__":
    main()
