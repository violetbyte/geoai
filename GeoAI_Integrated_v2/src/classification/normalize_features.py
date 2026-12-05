
from pathlib import Path
import json

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "normalized_features"
REPORT_DIR = PROJECT_ROOT / "outputs" / "classification"

NORMALIZATION_REPORT_PATH = REPORT_DIR / "normalization_report.json"

FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI"]


def load_saved_normalization_parameters(report_path=None):
    """
    Load the original training normalization parameters.

    These parameters must not be recalculated for prediction scenes.
    """

    if report_path is None:
        report_path = NORMALIZATION_REPORT_PATH

    report_path = Path(report_path)

    if not report_path.exists():
        raise FileNotFoundError(
            f"Normalization report not found: {report_path}"
        )

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    if report.get("method") != "Global median and IQR scaling":
        raise ValueError("Unexpected normalization method.")

    if report.get("features") != FEATURE_NAMES:
        raise ValueError(
            "Saved normalization feature order does not match K4."
        )

    parameters = report.get("parameters")

    if not isinstance(parameters, dict):
        raise ValueError("Normalization parameters are missing.")

    for name in FEATURE_NAMES:

        if name not in parameters:
            raise ValueError(
                f"Missing normalization parameters for {name}"
            )

        values = parameters[name]

        for key in ("median", "iqr"):
            if key not in values or not np.isfinite(values[key]):
                raise ValueError(
                    f"Invalid {key} for feature {name}"
                )

        if values["iqr"] <= 0:
            raise ValueError(
                f"Invalid IQR for feature {name}"
            )

    return parameters


def normalize_scene_features(
    feature_path,
    parameters=None,
    output_dir=None,
    report_path=None
):
    """
    Normalize one scene using saved training parameters.

    Does not calculate new medians, quartiles, or IQR values.
    """

    feature_path = Path(feature_path)

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature raster not found: {feature_path}"
        )

    if parameters is None:
        parameters = load_saved_normalization_parameters(
            report_path
        )

    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(feature_path) as src:

        if src.count != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(FEATURE_NAMES)} feature bands, "
                f"found {src.count}"
            )

        band_descriptions = list(src.descriptions)

        if band_descriptions != FEATURE_NAMES:
            raise ValueError(
                f"Unexpected feature band order: {band_descriptions}"
            )

        data = (
            src.read(masked=True)
            .filled(np.nan)
            .astype(np.float32)
        )

        profile = src.profile.copy()

    valid_mask = np.all(np.isfinite(data), axis=0)

    if not np.any(valid_mask):
        raise ValueError("Feature raster contains no valid pixels.")

    normalized = np.full(
        data.shape,
        np.nan,
        dtype=np.float32
    )

    for index, name in enumerate(FEATURE_NAMES):

        median = parameters[name]["median"]
        iqr = parameters[name]["iqr"]

        normalized_band = (
            data[index] - median
        ) / iqr

        normalized[index][valid_mask] = (
            normalized_band[valid_mask]
        )

    output_path = output_dir / feature_path.name

    profile.update(
        dtype="float32",
        nodata=np.nan,
        count=len(FEATURE_NAMES),
        compress="deflate"
    )

    with rasterio.open(output_path, "w", **profile) as dst:

        dst.write(normalized)

        for index, name in enumerate(FEATURE_NAMES, 1):
            dst.set_band_description(index, name)

    return {
        "scene": feature_path.stem,
        "status": "SUCCESS",
        "output": str(output_path),
        "valid_pixels": int(np.count_nonzero(valid_mask)),
        "total_pixels": int(valid_mask.size),
        "feature_count": len(FEATURE_NAMES),
        "normalization_method": "Saved global median and IQR"
    }


def main():
    """
    Original dataset-wide normalization workflow.

    This is for fitting the training dataset, not new prediction scenes.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*_features.tif"))

    if not files:
        raise FileNotFoundError("No feature rasters found.")

    feature_values = {
        name: [] for name in FEATURE_NAMES
    }

    for path in files:

        with rasterio.open(path) as src:

            data = (
                src.read(masked=True)
                .filled(np.nan)
                .astype(np.float32)
            )

            valid_mask = np.all(
                np.isfinite(data),
                axis=0
            )

            for index, name in enumerate(FEATURE_NAMES):

                values = data[index][valid_mask]

                if values.size:
                    feature_values[name].append(values)

    parameters = {}

    for name in FEATURE_NAMES:

        if not feature_values[name]:
            raise ValueError(
                f"No valid data found for {name}"
            )

        values = np.concatenate(
            feature_values[name]
        )

        median = float(np.median(values))
        q1 = float(np.percentile(values, 25))
        q3 = float(np.percentile(values, 75))
        iqr = q3 - q1

        if not np.isfinite(iqr) or iqr <= 0:
            raise ValueError(
                f"Invalid IQR for {name}"
            )

        parameters[name] = {
            "median": median,
            "q1": q1,
            "q3": q3,
            "iqr": iqr
        }

    scene_results = {}

    for path in files:

        result = normalize_scene_features(
            feature_path=path,
            parameters=parameters,
            output_dir=OUTPUT_DIR
        )

        scene_results[path.stem] = {
            "output": result["output"],
            "valid_pixels": result["valid_pixels"]
        }

        print(f"Normalized: {path.name}")

    report = {
        "method": "Global median and IQR scaling",
        "features": FEATURE_NAMES,
        "parameters": parameters,
        "scenes": scene_results
    }

    with open(
        NORMALIZATION_REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nNORMALIZATION COMPLETED")
    print(f"Scenes processed: {len(scene_results)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Report: {NORMALIZATION_REPORT_PATH}")


if __name__ == "__main__":
    main()
