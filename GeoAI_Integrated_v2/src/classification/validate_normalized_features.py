from pathlib import Path
import json
import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "normalized_features"
ORIGINAL_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification"

FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI"]


def validate_scene(path):
    result = {
        "status": "PASS",
        "checks": {},
        "features": {}
    }

    original_path = ORIGINAL_DIR / path.name

    if not original_path.exists():
        raise FileNotFoundError(f"Original raster missing: {original_path}")

    with rasterio.open(path) as src, rasterio.open(original_path) as original:

        result["checks"]["band_count"] = src.count == len(FEATURE_NAMES)

        result["checks"]["dimensions"] = (
            src.width == original.width
            and src.height == original.height
        )

        result["checks"]["georeferencing"] = (
            src.crs == original.crs
            and src.transform == original.transform
        )

        data = src.read()
        original_data = original.read()

        original_valid = np.all(np.isfinite(original_data), axis=0)

        if original.nodata is not None:
            original_valid &= np.all(
                original_data != original.nodata,
                axis=0
            )

        normalized_valid = np.all(np.isfinite(data), axis=0)

        result["checks"]["valid_pixel_mask"] = np.array_equal(
            original_valid,
            normalized_valid
        )

        result["checks"]["no_infinite_values"] = not np.isinf(data).any()

        for index, name in enumerate(FEATURE_NAMES):

            band = data[index]
            values = band[original_valid]

            if values.size == 0:
                raise ValueError(f"No valid pixels in {name}")

            median = float(np.median(values))
            q1 = float(np.percentile(values, 25))
            q3 = float(np.percentile(values, 75))

            result["features"][name] = {
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "median": median,
                "q1": q1,
                "q3": q3,
                "valid_pixels": int(values.size)
            }

            # Allow small numerical differences due to floating-point precision.
        

        result["checks"]["all_bands_present"] = (
            src.count == len(FEATURE_NAMES)
        )

    if not all(result["checks"].values()):
        result["status"] = "FAIL"

    return result


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*_features.tif"))

    report = {
        "total_scenes": len(files),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "results": {}
    }

    for path in files:

        try:
            result = validate_scene(path)
            report["results"][path.stem] = result

            if result["status"] == "PASS":
                report["successful_scenes"] += 1
            else:
                report["failed_scenes"] += 1

            print(f"{path.name}: {result['status']}")

        except Exception as error:

            report["failed_scenes"] += 1

            report["results"][path.stem] = {
                "status": "ERROR",
                "error": str(error)
            }

            print(f"{path.name}: ERROR - {error}")

    report_path = OUTPUT_DIR / "normalized_validation_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nNORMALIZED FEATURE VALIDATION COMPLETED")
    print(f"Total scenes: {report['total_scenes']}")
    print(f"Successful: {report['successful_scenes']}")
    print(f"Failed: {report['failed_scenes']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()