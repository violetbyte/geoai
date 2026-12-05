
from pathlib import Path
import json

import numpy as np
import rasterio


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALIGNED_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"

REPORT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# RASTER DISCOVERY
# ---------------------------------------------------------

SUPPORTED_EXTENSIONS = {".tif", ".tiff"}


def discover_scene_files():

    scenes = {}

    if not ALIGNED_DIR.exists():
        raise FileNotFoundError(
            f"Aligned directory not found: {ALIGNED_DIR}"
        )

    for scene_folder in sorted(ALIGNED_DIR.iterdir()):

        if not scene_folder.is_dir():
            continue

        raster_files = sorted(
            file for file in scene_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        if raster_files:
            scenes[scene_folder.name] = raster_files

    return scenes


# ---------------------------------------------------------
# INSPECT ONE RASTER
# ---------------------------------------------------------

def inspect_raster(file_path):

    with rasterio.open(file_path) as src:

        if src.crs is None:
            raise ValueError("Missing coordinate reference system")

        if src.width <= 0 or src.height <= 0:
            raise ValueError("Invalid raster dimensions")

        if src.count != 1:
            raise ValueError(
                f"Expected one band, found {src.count}"
            )

        data = src.read(1, masked=True)

        values = np.asarray(
            data.compressed(),
            dtype=np.float64
        )

        finite_values = values[np.isfinite(values)]

        valid_count = int(len(finite_values))
        total_count = int(src.width * src.height)

        if valid_count == 0:
            raise ValueError("Raster contains no valid pixels")

        metadata = {
            "file": file_path.name,
            "width": src.width,
            "height": src.height,
            "crs": src.crs.to_string(),
            "transform": list(src.transform),
            "bounds": {
                "left": src.bounds.left,
                "bottom": src.bounds.bottom,
                "right": src.bounds.right,
                "top": src.bounds.top
            },
            "nodata": (
                float(src.nodata)
                if src.nodata is not None
                and np.isfinite(src.nodata)
                else None
            ),
            "valid_pixels": valid_count,
            "total_pixels": total_count,
            "valid_percentage": round(
                valid_count / total_count * 100,
                4
            ),
            "minimum": float(finite_values.min()),
            "maximum": float(finite_values.max()),
            "mean": float(finite_values.mean())
        }

        return metadata


# ---------------------------------------------------------
# COMPARE RASTER GRIDS
# ---------------------------------------------------------

def compare_grids(reference, candidate):

    errors = []

    if reference["width"] != candidate["width"]:
        errors.append("Dimensions do not match")

    if reference["height"] != candidate["height"]:
        errors.append("Dimensions do not match")

    if reference["crs"] != candidate["crs"]:
        errors.append("CRS does not match")

    if not np.allclose(
        reference["transform"],
        candidate["transform"],
        rtol=0,
        atol=1e-9
    ):
        errors.append("Spatial transform does not match")

    reference_bounds = list(
        reference["bounds"].values()
    )

    candidate_bounds = list(
        candidate["bounds"].values()
    )

    if not np.allclose(
        reference_bounds,
        candidate_bounds,
        rtol=0,
        atol=1e-8
    ):
        errors.append("Geographic bounds do not match")

    return errors


# ---------------------------------------------------------
# VALIDATE ONE SCENE
# ---------------------------------------------------------

def validate_scene(scene_name, raster_files):

    print("\n" + "=" * 55)
    print(f"Validating: {scene_name}")
    print("=" * 55)

    scene_report = {
        "scene": scene_name,
        "status": "VALID",
        "bands": {},
        "errors": []
    }

    inspected = []

    for file_path in raster_files:

        band_name = file_path.stem

        print(f"\nInspecting {file_path.name}...")

        try:

            metadata = inspect_raster(file_path)

            scene_report["bands"][band_name] = metadata

            inspected.append(metadata)

            print(
                f"VALID | {metadata['width']} x "
                f"{metadata['height']} | "
                f"{metadata['valid_percentage']}% valid"
            )

        except Exception as error:

            message = f"{file_path.name}: {error}"

            scene_report["errors"].append(message)

            print(f"INVALID | {message}")

    # At least two bands are required for a meaningful
    # cross-band alignment check.
    if len(inspected) < 2:

        scene_report["errors"].append(
            "Fewer than two readable raster files found"
        )

    # Compare every raster with the first readable raster.
    if inspected:

        reference = inspected[0]

        for candidate in inspected[1:]:

            differences = compare_grids(
                reference,
                candidate
            )

            for difference in differences:

                message = (
                    f"{candidate['file']}: {difference}"
                )

                scene_report["errors"].append(message)

                print(f"ALIGNMENT ERROR: {message}")

    if scene_report["errors"]:
        scene_report["status"] = "INVALID"

    print(f"\nScene status: {scene_report['status']}")

    return scene_report


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("ALIGNED DATASET VALIDATION")
    print("=" * 55)

    scenes = discover_scene_files()

    if not scenes:
        print("No aligned scenes were found.")
        return

    print(f"Discovered scenes: {len(scenes)}")

    reports = []

    for scene_name, raster_files in scenes.items():

        report = validate_scene(
            scene_name,
            raster_files
        )

        reports.append(report)

    valid_count = sum(
        report["status"] == "VALID"
        for report in reports
    )

    invalid_count = len(reports) - valid_count

    final_report = {
        "total_scenes": len(reports),
        "valid_scenes": valid_count,
        "invalid_scenes": invalid_count,
        "scenes": reports
    }

    report_path = (
        REPORT_DIR / "alignment_validation.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:

        json.dump(
            final_report,
            file,
            indent=4
        )

    print("\n" + "=" * 55)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 55)

    print(f"Total scenes: {len(reports)}")
    print(f"Valid scenes: {valid_count}")
    print(f"Invalid scenes: {invalid_count}")

    print(f"\nReport saved to:\n{report_path}")


if __name__ == "__main__":
    main()
