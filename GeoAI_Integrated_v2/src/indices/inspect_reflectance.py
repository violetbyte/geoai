
from pathlib import Path
import json

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALIGNED_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {".tif", ".tiff"}


def inspect_band(file_path):

    with rasterio.open(file_path) as src:

        data = src.read(1, masked=True)

        values = np.asarray(
            data.compressed(),
            dtype=np.float64
        )

        values = values[np.isfinite(values)]

        if values.size == 0:
            raise ValueError("No valid pixel values")

        return {
            "file": file_path.name,
            "dtype": src.dtypes[0],
            "nodata": (
                float(src.nodata)
                if src.nodata is not None
                and np.isfinite(src.nodata)
                else None
            ),
            "valid_pixels": int(values.size),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "standard_deviation": float(np.std(values)),
            "percentile_2": float(np.percentile(values, 2)),
            "percentile_98": float(np.percentile(values, 98))
        }


def main():

    report = {}

    if not ALIGNED_DIR.exists():
        raise FileNotFoundError(ALIGNED_DIR)

    for scene_folder in sorted(ALIGNED_DIR.iterdir()):

        if not scene_folder.is_dir():
            continue

        scene_report = {}

        raster_files = sorted(
            file for file in scene_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for file_path in raster_files:

            band_name = file_path.stem

            try:

                statistics = inspect_band(file_path)

                scene_report[band_name] = statistics

                print(
                    f"{scene_folder.name} | {band_name} | "
                    f"min={statistics['minimum']:.4f}, "
                    f"max={statistics['maximum']:.4f}, "
                    f"mean={statistics['mean']:.4f}"
                )

            except Exception as error:

                scene_report[band_name] = {
                    "error": str(error)
                }

                print(
                    f"ERROR: {scene_folder.name} | "
                    f"{band_name}: {error}"
                )

        report[scene_folder.name] = scene_report

    report_path = OUTPUT_DIR / "reflectance_statistics.json"

    with open(report_path, "w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    print("\nReflectance inspection completed.")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
