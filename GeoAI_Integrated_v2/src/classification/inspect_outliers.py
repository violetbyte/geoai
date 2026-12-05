from pathlib import Path
import json
import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification"

FEATURE_NAMES = ["B02", "B03", "B04", "B08"]


def inspect_scene(path):
    scene_report = {}

    with rasterio.open(path) as src:

        for index, band_name in enumerate(FEATURE_NAMES, start=1):

            data = src.read(index).astype(np.float64)

            # Exclude non-finite and nodata pixels
            valid_mask = np.isfinite(data)

            if src.nodata is not None:
                valid_mask &= data != src.nodata

            values = data[valid_mask]

            if values.size == 0:
                scene_report[band_name] = {
                    "error": "No valid pixels"
                }
                continue

            percentile_99 = float(np.percentile(values, 99))

            above_one = values > 1.0
            above_p99 = values > percentile_99

            scene_report[band_name] = {
                "valid_pixels": int(values.size),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "percentile_99": percentile_99,
                "pixels_above_1": int(np.sum(above_one)),
                "percentage_above_1": float(
                    np.mean(above_one) * 100
                ),
                "pixels_above_p99": int(np.sum(above_p99)),
                "percentage_above_p99": float(
                    np.mean(above_p99) * 100
                )
            }

    return scene_report


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "description": "Spectral reflectance outlier inspection",
        "thresholds": {
            "reflectance_threshold": 1.0,
            "percentile_threshold": 99
        },
        "scenes": {}
    }

    feature_files = sorted(
        INPUT_DIR.glob("*_features.tif")
    )

    if not feature_files:
        print("ERROR: No feature rasters found.")
        return

    for path in feature_files:

        try:
            report["scenes"][path.stem] = inspect_scene(path)
            print(f"Inspected: {path.name}")

        except Exception as error:
            report["scenes"][path.stem] = {
                "error": str(error)
            }
            print(f"Failed: {path.name} - {error}")

    output_path = OUTPUT_DIR / "outlier_inspection.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    successful = sum(
        1 for scene in report["scenes"].values()
        if "error" not in scene
    )

    print("\nOUTLIER INSPECTION COMPLETED")
    print(f"Scenes inspected: {len(feature_files)}")
    print(f"Successful scenes: {successful}")
    print(f"Failed scenes: {len(feature_files) - successful}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()