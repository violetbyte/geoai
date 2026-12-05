
from pathlib import Path
import json
import traceback

import joblib
import numpy as np
import rasterio
from rasterio.windows import Window


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "classification"
    / "final_k4"
    / "models"
    / "k4_final_model.joblib"
)

NORMALIZATION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "classification"
    / "normalization_report.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions_k4"
REPORT_PATH = OUTPUT_DIR / "k4_prediction_report.json"

FEATURE_NAMES = [
    "B02",
    "B03",
    "B04",
    "B08",
    "NDVI",
    "NDWI",
]

N_CLUSTERS = 4
WINDOW_SIZE = 512


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

def load_model(model_path=None):

    if model_path is None:
        model_path = MODEL_PATH

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Final K4 model not found: {model_path}"
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict"):
        raise TypeError(
            "Loaded model does not support predict()."
        )

    if getattr(model, "n_features_in_", None) != len(FEATURE_NAMES):
        raise ValueError(
            "Model feature count does not match expected features."
        )

    if getattr(model, "n_clusters", None) != N_CLUSTERS:
        raise ValueError(
            "Loaded model is not the expected K4 model."
        )

    return model


# ---------------------------------------------------------
# NORMALIZATION PARAMETERS
# ---------------------------------------------------------

def load_normalization_parameters(report_path=None):

    if report_path is None:
        report_path = NORMALIZATION_PATH

    report_path = Path(report_path)

    if not report_path.exists():
        raise FileNotFoundError(
            f"Normalization report not found: {report_path}"
        )

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    if report.get("method") != "Global median and IQR scaling":
        raise ValueError(
            "Unexpected normalization method."
        )

    if report.get("features") != FEATURE_NAMES:
        raise ValueError(
            "Normalization feature order does not match model input."
        )

    parameters = report.get("parameters", {})

    normalization = {}

    for feature in FEATURE_NAMES:

        if feature not in parameters:
            raise ValueError(
                f"Missing normalization parameters for {feature}."
            )

        median = float(parameters[feature]["median"])
        iqr = float(parameters[feature]["iqr"])

        if not np.isfinite(median) or not np.isfinite(iqr):
            raise ValueError(
                f"Invalid normalization parameters for {feature}."
            )

        if iqr <= 0:
            raise ValueError(
                f"Non-positive IQR for {feature}."
            )

        normalization[feature] = {
            "median": median,
            "iqr": iqr,
        }

    return normalization


# ---------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------

def validate_feature_raster(src, input_path):

    if src.count != len(FEATURE_NAMES):
        raise ValueError(
            f"{input_path.name}: expected 6 bands, found {src.count}."
        )

    descriptions = list(src.descriptions)

    if all(description is not None for description in descriptions):

        actual = [
            description.strip()
            for description in descriptions
        ]

        if actual != FEATURE_NAMES:
            raise ValueError(
                f"{input_path.name}: incorrect feature order. "
                f"Expected {FEATURE_NAMES}, found {actual}."
            )

    if src.crs is None:
        raise ValueError(
            f"{input_path.name}: missing CRS."
        )

    if src.width <= 0 or src.height <= 0:
        raise ValueError(
            f"{input_path.name}: invalid raster dimensions."
        )


# ---------------------------------------------------------
# NORMALIZATION
# ---------------------------------------------------------

def normalize_pixels(pixels, normalization):

    normalized = pixels.astype(
        np.float32,
        copy=True
    )

    for index, feature in enumerate(FEATURE_NAMES):

        median = normalization[feature]["median"]
        iqr = normalization[feature]["iqr"]

        normalized[:, index] = (
            normalized[:, index] - median
        ) / iqr

    return normalized


# ---------------------------------------------------------
# SCENE PREDICTION
# ---------------------------------------------------------

def predict_scene(
    model,
    normalization,
    input_path,
    output_dir=None
):
    """
    Predict spectral groups for one feature raster.

    Can be called independently by the central pipeline.
    Does not train or modify the K4 model.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Feature raster not found: {input_path}"
        )

    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / f"{input_path.stem}_K4_prediction.tif"
    )

    total_pixels = 0
    valid_pixels = 0
    invalid_pixels = 0

    cluster_counts = {
        str(cluster_id): 0
        for cluster_id in range(1, N_CLUSTERS + 1)
    }

    with rasterio.open(input_path) as src:

        validate_feature_raster(src, input_path)

        profile = src.profile.copy()

        profile.update(
            count=1,
            dtype="uint8",
            nodata=0,
            compress="deflate",
            predictor=2,
        )

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as dst:

            for row in range(0, src.height, WINDOW_SIZE):

                for col in range(0, src.width, WINDOW_SIZE):

                    window = Window(
                        col,
                        row,
                        min(WINDOW_SIZE, src.width - col),
                        min(WINDOW_SIZE, src.height - row),
                    )

                    masked_data = src.read(
                        window=window,
                        masked=True,
                    )

                    data = np.asarray(
                        masked_data.filled(np.nan),
                        dtype=np.float32,
                    )

                    band_masks = np.ma.getmaskarray(
                        masked_data
                    )

                    valid_mask = (
                        ~np.any(band_masks, axis=0)
                        & np.all(np.isfinite(data), axis=0)
                    )

                    total_pixels += valid_mask.size

                    invalid_pixels += int(
                        valid_mask.size
                        - np.count_nonzero(valid_mask)
                    )

                    prediction = np.zeros(
                        valid_mask.shape,
                        dtype=np.uint8,
                    )

                    if np.any(valid_mask):

                        pixels = data[:, valid_mask].T

                        normalized_pixels = normalize_pixels(
                            pixels,
                            normalization,
                        )

                        if not np.all(
                            np.isfinite(normalized_pixels)
                        ):
                            raise ValueError(
                                f"Non-finite normalized values in "
                                f"{input_path.name}."
                            )

                        predicted = model.predict(
                            normalized_pixels
                        )

                        predicted = np.asarray(predicted)

                        if not np.all(
                            np.isin(predicted, range(N_CLUSTERS))
                        ):
                            raise ValueError(
                                "Model returned cluster IDs outside "
                                "the expected range 0-3."
                            )

                        # Convert model IDs 0-3 to output IDs 1-4.
                        predicted = predicted.astype(
                            np.uint8
                        ) + 1

                        prediction[valid_mask] = predicted

                        valid_pixels += len(predicted)

                        unique_ids, counts = np.unique(
                            predicted,
                            return_counts=True,
                        )

                        for cluster_id, count in zip(
                            unique_ids,
                            counts,
                        ):

                            cluster_counts[str(int(cluster_id))] += int(
                                count
                            )

                    dst.write(
                        prediction,
                        1,
                        window=window,
                    )

    return {
        "input": str(input_path),
        "output": str(output_path),
        "status": "SUCCESS",
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "invalid_pixels": invalid_pixels,
        "cluster_pixel_counts": cluster_counts,
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "model": str(MODEL_PATH),
        "model_type": "MiniBatchKMeans",
        "number_of_clusters": N_CLUSTERS,
        "normalization_report": str(NORMALIZATION_PATH),
        "normalization_method": "Saved global median and IQR scaling",
        "feature_order": FEATURE_NAMES,
        "prediction_interpretation": (
            "Unsupervised spectral group IDs. "
            "These are not validated land-cover labels."
        ),
        "scenes_discovered": 0,
        "scenes_successful": 0,
        "scenes_failed": 0,
        "scenes": [],
    }

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Feature input directory not found: {INPUT_DIR}"
        )

    input_files = sorted(
        path
        for path in INPUT_DIR.glob("*_features.tif")
        if path.is_file()
    )

    report["scenes_discovered"] = len(input_files)

    if not input_files:
        raise FileNotFoundError(
            f"No feature rasters found in {INPUT_DIR}"
        )

    model = load_model()

    normalization = load_normalization_parameters()

    for input_path in input_files:

        try:

            result = predict_scene(
                model,
                normalization,
                input_path,
            )

            report["scenes_successful"] += 1
            report["scenes"].append(result)

            print(
                f"SUCCESS: {input_path.name} | "
                f"Valid pixels: {result['valid_pixels']}"
            )

        except Exception as error:

            report["scenes_failed"] += 1

            failure = {
                "input": str(input_path),
                "status": "FAILED",
                "error": str(error),
                "traceback": traceback.format_exc(),
            }

            report["scenes"].append(failure)

            print(
                f"FAILED: {input_path.name} | {error}"
            )

    report["overall_status"] = (
        "PASS"
        if report["scenes_failed"] == 0
        else "PARTIAL"
        if report["scenes_successful"] > 0
        else "FAIL"
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n========== K4 PREDICTION SUMMARY ==========")
    print("Discovered:", report["scenes_discovered"])
    print("Successful:", report["scenes_successful"])
    print("Failed:", report["scenes_failed"])
    print("Status:", report["overall_status"])
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
