
from pathlib import Path
import json

import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data/processed/features"
OUTPUT_DIR = PROJECT_ROOT / "outputs/classification"

FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {"scenes": {}}

    for path in sorted(INPUT_DIR.glob("*_features.tif")):
        try:
            with rasterio.open(path) as src:
                scene_report = {}

                for index, name in enumerate(FEATURE_NAMES, 1):
                    data = src.read(index)
                    valid = np.isfinite(data)

                    values = data[valid]

                    if values.size == 0:
                        raise ValueError(f"No valid values in {name}")

                    scene_report[name] = {
                        "min": float(np.min(values)),
                        "max": float(np.max(values)),
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values)),
                        "p02": float(np.percentile(values, 2)),
                        "p98": float(np.percentile(values, 98)),
                        "valid_pixels": int(values.size)
                    }

                report["scenes"][path.stem] = scene_report

                print(f"Inspected: {path.name}")

        except Exception as error:
            report["scenes"][path.stem] = {
                "error": str(error)
            }

    output_path = OUTPUT_DIR / "feature_statistics.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nFEATURE INSPECTION COMPLETED")
    print(f"Scenes inspected: {len(report['scenes'])}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
