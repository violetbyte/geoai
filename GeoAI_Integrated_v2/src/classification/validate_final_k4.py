
from pathlib import Path
import json

import joblib
import numpy as np
import rasterio
from rasterio.windows import Window


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "normalized_features"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "final_k4"
)

MODEL_PATH = (
    OUTPUT_DIR / "models"
    / "k4_final_model.joblib"
)

MAP_DIR = OUTPUT_DIR / "cluster_maps"

TRAINING_REPORT_PATH = (
    OUTPUT_DIR / "k4_final_training_report.json"
)

VALIDATION_REPORT_PATH = (
    OUTPUT_DIR / "k4_final_validation_report.json"
)

N_CLUSTERS = 4
EXPECTED_FEATURE_COUNT = 6
WINDOW_SIZE = 512

EXPECTED_FEATURE_ORDER = [
    "B02", "B03", "B04",
    "B08", "NDVI", "NDWI"
]

EXPECTED_PARAMETERS = {
    "n_clusters": 4,
    "init": "k-means++",
    "n_init": 20,
    "batch_size": 4096,
    "max_iter": 100,
    "max_no_improvement": 10,
    "reassignment_ratio": 0.01,
    "tol": 0.001,
    "random_state": 42
}


def check_model():

    print("\nVALIDATING SAVED MODEL")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = joblib.load(MODEL_PATH)

    checks = {
        "cluster_count": (
            model.n_clusters == N_CLUSTERS
        ),
        "feature_count": (
            model.n_features_in_ == EXPECTED_FEATURE_COUNT
        )
    }

    actual_parameters = model.get_params()

    for key, expected in EXPECTED_PARAMETERS.items():

        actual = actual_parameters.get(key)

        checks[key] = (
            actual == expected
        )

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return model, checks


def validate_scene(input_path, training_scene_report):

    output_path = (
        MAP_DIR /
        f"{input_path.stem}_k4_final_clusters.tif"
    )

    print(f"\nVALIDATING: {input_path.name}")
    print("-" * 60)

    checks = {}

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    if not output_path.exists():
        raise FileNotFoundError(output_path)

    cluster_counts = np.zeros(
        N_CLUSTERS,
        dtype=np.int64
    )

    valid_pixels = 0
    invalid_pixels = 0
    unexpected_values = 0

    with rasterio.open(input_path) as src, \
         rasterio.open(output_path) as dst:

        # Raster structure checks
        checks["dimensions"] = (
            src.width == dst.width
            and src.height == dst.height
        )

        checks["crs"] = (
            src.crs == dst.crs
        )

        checks["transform"] = (
            src.transform == dst.transform
        )

        checks["band_count"] = (
            dst.count == 1
        )

        checks["dtype"] = (
            dst.dtypes[0] == "uint8"
        )

        checks["nodata_value"] = (
            dst.nodata == 0
        )

        checks["input_feature_count"] = (
            src.count == EXPECTED_FEATURE_COUNT
        )

        for name, passed in checks.items():

            print(
                f"{name}: "
                f"{'PASS' if passed else 'FAIL'}"
            )

        if not all(checks.values()):
            raise ValueError(
                "Raster metadata validation failed"
            )

        # Pixel-level validation
        for row in range(
            0, src.height, WINDOW_SIZE
        ):

            for col in range(
                0, src.width, WINDOW_SIZE
            ):

                height = min(
                    WINDOW_SIZE,
                    src.height - row
                )

                width = min(
                    WINDOW_SIZE,
                    src.width - col
                )

                window = Window(
                    col, row, width, height
                )

                features = src.read(
                    window=window
                )

                source_mask = (
                    src.dataset_mask(
                        window=window
                    ) > 0
                )

                expected_valid = (
                    source_mask
                    & np.all(
                        np.isfinite(features),
                        axis=0
                    )
                )

                predicted = dst.read(
                    1,
                    window=window
                )

                actual_valid = predicted != 0

                # Validity must match the input data.
                if not np.array_equal(
                    expected_valid,
                    actual_valid
                ):
                    checks["validity_mask"] = False

                values = predicted[actual_valid]

                if len(values):

                    cluster_counts += np.bincount(
                        values[
                            (values >= 1)
                            & (values <= N_CLUSTERS)
                        ].astype(np.int64) - 1,
                        minlength=N_CLUSTERS
                    )

                    unexpected_values += int(
                        np.count_nonzero(
                            (values < 1)
                            | (values > N_CLUSTERS)
                        )
                    )

                valid_pixels += int(
                    np.count_nonzero(actual_valid)
                )

                invalid_pixels += int(
                    np.count_nonzero(~actual_valid)
                )

        checks.setdefault(
            "validity_mask", True
        )

        checks["cluster_values"] = (
            unexpected_values == 0
        )

        checks["pixel_count"] = (
            valid_pixels + invalid_pixels
            == src.width * src.height
        )

        # Compare against training report
        checks["valid_pixel_count"] = (
            valid_pixels
            == training_scene_report["valid_pixels"]
        )

        checks["invalid_pixel_count"] = (
            invalid_pixels
            == training_scene_report["invalid_pixels"]
        )

        expected_distribution = (
            training_scene_report["cluster_distribution"]
        )

        distribution_matches = True

        for cluster_id in range(
            1, N_CLUSTERS + 1
        ):

            expected_count = int(
                expected_distribution[
                    str(cluster_id)
                ]["pixels"]
            )

            actual_count = int(
                cluster_counts[cluster_id - 1]
            )

            if expected_count != actual_count:
                distribution_matches = False

        checks["cluster_distribution"] = (
            distribution_matches
        )

        checks["cluster_counts_sum"] = (
            int(cluster_counts.sum()) == valid_pixels
        )

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    success = all(checks.values())

    return {
        "scene": input_path.stem,
        "input": str(input_path),
        "output": str(output_path),
        "status": "PASS" if success else "FAIL",
        "checks": checks,
        "valid_pixels": int(valid_pixels),
        "invalid_pixels": int(invalid_pixels),
        "unexpected_values": int(unexpected_values),
        "cluster_counts": {
            str(index + 1): int(count)
            for index, count in enumerate(cluster_counts)
        }
    }


def main():

    print("FINAL K4 MODEL VALIDATION")
    print("=" * 60)

    if not TRAINING_REPORT_PATH.exists():
        raise FileNotFoundError(
            TRAINING_REPORT_PATH
        )

    with open(
        TRAINING_REPORT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        training_report = json.load(file)

    model, model_checks = check_model()

    if not all(model_checks.values()):
        raise ValueError(
            "Saved model configuration is incorrect"
        )

    feature_files = sorted(
        INPUT_DIR.glob("*_features.tif")
    )

    if not feature_files:
        raise FileNotFoundError(
            f"No feature files found in {INPUT_DIR}"
        )

    training_scene_lookup = {
        item["input"]: item
        for item in training_report["scene_results"]
    }

    scene_results = []
    failures = []

    for input_path in feature_files:

        try:

            scene_report = training_scene_lookup.get(
                input_path.name
            )

            if scene_report is None:
                raise ValueError(
                    "Scene missing from training report"
                )

            result = validate_scene(
                input_path,
                scene_report
            )

            scene_results.append(result)

        except Exception as error:

            failures.append({
                "scene": input_path.name,
                "error": str(error)
            })

            print(f"\nFAILED: {input_path.name}")
            print(error)

    successful = sum(
        item["status"] == "PASS"
        for item in scene_results
    )

    failed = (
        len(feature_files) - successful
    )

    report = {
        "model_path": str(MODEL_PATH),
        "model_checks": model_checks,
        "scenes_discovered": len(feature_files),
        "scenes_successful": successful,
        "scenes_failed": failed,
        "scene_results": scene_results,
        "failures": failures,
        "overall_status": (
            "PASS"
            if failed == 0 and all(model_checks.values())
            else "FAIL"
        )
    }

    with open(
        VALIDATION_REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nFINAL K4 VALIDATION COMPLETED")
    print("=" * 60)

    print("Scenes discovered:", len(feature_files))
    print("Successful:", successful)
    print("Failed:", failed)

    print(
        "Overall status:",
        report["overall_status"]
    )

    print(
        "Validation report:",
        VALIDATION_REPORT_PATH
    )


if __name__ == "__main__":
    main()
