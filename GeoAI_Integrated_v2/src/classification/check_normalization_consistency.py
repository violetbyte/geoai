from pathlib import Path
import json
import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "data/processed/features"
NORMALIZED_DIR = PROJECT_ROOT / "data/processed/normalized_features"
REPORT_DIR = PROJECT_ROOT / "outputs/classification"

FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI"]


def main():
    report_path = REPORT_DIR / "normalization_report.json"

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    parameters = report["parameters"]
    results = {}

    for original_path in sorted(FEATURE_DIR.glob("*_features.tif")):

        normalized_path = NORMALIZED_DIR / original_path.name

        scene_result = {}

        with rasterio.open(original_path) as original, \
             rasterio.open(normalized_path) as normalized:

            original_data = original.read().astype(np.float64)
            normalized_data = normalized.read().astype(np.float64)

            for index, name in enumerate(FEATURE_NAMES):

                original_band = original_data[index]
                normalized_band = normalized_data[index]

                median = parameters[name]["median"]
                iqr = parameters[name]["iqr"]

                expected = (original_band - median) / iqr

                valid = (
                    np.isfinite(original_band)
                    & np.isfinite(normalized_band)
                )

                difference = np.abs(
                    normalized_band[valid] - expected[valid]
                )

                scene_result[name] = {
                    "maximum_difference": float(np.max(difference)),
                    "mean_difference": float(np.mean(difference)),
                    "consistent": bool(
                        np.allclose(
                            normalized_band[valid],
                            expected[valid],
                            rtol=1e-5,
                            atol=1e-5
                        )
                    )
                }

        results[original_path.stem] = scene_result

        print(f"Checked: {original_path.name}")

    output = REPORT_DIR / "normalization_consistency_report.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nNORMALIZATION CONSISTENCY CHECK COMPLETED")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()