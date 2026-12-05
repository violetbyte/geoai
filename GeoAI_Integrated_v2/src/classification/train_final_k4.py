
from pathlib import Path
import json

import joblib
import numpy as np
import rasterio

from rasterio.windows import Window
from sklearn.cluster import MiniBatchKMeans


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "normalized_features"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "final_k4"
)

MODEL_DIR = OUTPUT_DIR / "models"
MAP_DIR = OUTPUT_DIR / "cluster_maps"

MODEL_PATH = MODEL_DIR / "k4_final_model.joblib"
REPORT_PATH = OUTPUT_DIR / "k4_final_training_report.json"

# Final selected configuration
N_CLUSTERS = 4
INIT_METHOD = "k-means++"
N_INIT = 20
BATCH_SIZE = 4096
MAX_ITER = 100
MAX_NO_IMPROVEMENT = 10
REASSIGNMENT_RATIO = 0.01
TOL = 0.001
RANDOM_STATE = 42

# Training sample configuration
SAMPLES_PER_SCENE = 10000
SAMPLE_SEED = 999

# Prediction processing
PREDICTION_WINDOW_SIZE = 512

EXPECTED_FEATURE_COUNT = 6


def discover_feature_files():

    files = sorted(
        INPUT_DIR.glob("*_features.tif")
    )

    if not files:
        raise FileNotFoundError(
            f"No feature rasters found in {INPUT_DIR}"
        )

    return files


def collect_training_samples(feature_files):

    rng = np.random.default_rng(SAMPLE_SEED)

    samples = []
    scene_details = []

    print("\nCOLLECTING TRAINING SAMPLES")
    print("=" * 60)

    for path in feature_files:

        print(f"\nReading: {path.name}")

        with rasterio.open(path) as src:

            if src.count != EXPECTED_FEATURE_COUNT:
                raise ValueError(
                    f"{path.name}: expected "
                    f"{EXPECTED_FEATURE_COUNT} bands, "
                    f"found {src.count}"
                )

            features = src.read().astype(np.float32)

            valid_mask = (
                (src.dataset_mask() > 0)
                & np.all(np.isfinite(features), axis=0)
            )

            valid_indices = np.flatnonzero(
                valid_mask.ravel()
            )

            if len(valid_indices) == 0:
                raise ValueError(
                    f"No valid pixels in {path.name}"
                )

            sample_count = min(
                SAMPLES_PER_SCENE,
                len(valid_indices)
            )

            selected_indices = rng.choice(
                valid_indices,
                size=sample_count,
                replace=False
            )

            flattened = features.reshape(
                features.shape[0], -1
            ).T

            scene_samples = flattened[
                selected_indices
            ]

            samples.append(scene_samples)

            scene_details.append({
                "scene": path.stem,
                "valid_pixels": int(
                    len(valid_indices)
                ),
                "training_samples": int(
                    sample_count
                )
            })

            print(f"Valid pixels: {len(valid_indices):,}")
            print(f"Samples selected: {sample_count:,}")

    training_data = np.concatenate(
        samples,
        axis=0
    )

    if not np.all(np.isfinite(training_data)):
        raise ValueError(
            "Training dataset contains non-finite values"
        )

    print("\nTOTAL TRAINING SAMPLES:", len(training_data))
    print("FEATURE COUNT:", training_data.shape[1])

    return training_data, scene_details


def train_model(training_data):

    print("\nTRAINING FINAL K4 MODEL")
    print("=" * 60)

    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        init=INIT_METHOD,
        n_init=N_INIT,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
        max_no_improvement=MAX_NO_IMPROVEMENT,
        reassignment_ratio=REASSIGNMENT_RATIO,
        tol=TOL,
        random_state=RANDOM_STATE
    )

    model.fit(training_data)

    print("\nMODEL TRAINING COMPLETED")
    print("Inertia:", model.inertia_)
    print("Iterations:", model.n_iter_)
    print("Cluster centers:", model.cluster_centers_.shape)

    return model


def save_model(model):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    print("\nMODEL SAVED:")
    print(MODEL_PATH)


def predict_scene(model, input_path):

    output_path = (
        MAP_DIR /
        f"{input_path.stem}_k4_final_clusters.tif"
    )

    print(f"\nCLASSIFYING: {input_path.name}")

    MAP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cluster_counts = np.zeros(
        N_CLUSTERS,
        dtype=np.int64
    )

    valid_pixel_count = 0
    invalid_pixel_count = 0

    with rasterio.open(input_path) as src:

        if src.count != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Unexpected band count in {input_path.name}"
            )

        profile = src.profile.copy()

        profile.update(
            count=1,
            dtype="uint8",
            nodata=0,
            compress="deflate",
            predictor=2
        )

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as dst:

            for row in range(
                0, src.height, PREDICTION_WINDOW_SIZE
            ):

                for col in range(
                    0, src.width, PREDICTION_WINDOW_SIZE
                ):

                    height = min(
                        PREDICTION_WINDOW_SIZE,
                        src.height - row
                    )

                    width = min(
                        PREDICTION_WINDOW_SIZE,
                        src.width - col
                    )

                    window = Window(
                        col, row, width, height
                    )

                    features = src.read(
                        window=window
                    ).astype(np.float32)

                    valid_mask = (
                        (src.dataset_mask(
                            window=window
                        ) > 0)
                        & np.all(
                            np.isfinite(features),
                            axis=0
                        )
                    )

                    output = np.zeros(
                        (height, width),
                        dtype=np.uint8
                    )

                    if np.any(valid_mask):

                        pixels = features[
                            :, valid_mask
                        ].T

                        predictions = model.predict(
                            pixels
                        )

                        # Convert cluster IDs from 0-3 to 1-4.
                        predictions = (
                            predictions + 1
                        ).astype(np.uint8)

                        output[valid_mask] = predictions

                        cluster_counts += np.bincount(
                            predictions.astype(np.int64) - 1,
                            minlength=N_CLUSTERS
                        )

                        valid_pixel_count += len(
                            predictions
                        )

                    invalid_pixel_count += (
                        height * width
                        - int(np.count_nonzero(valid_mask))
                    )

                    dst.write(
                        output,
                        1,
                        window=window
                    )

    total_pixels = (
        valid_pixel_count + invalid_pixel_count
    )

    distribution = {}

    for cluster_id in range(1, N_CLUSTERS + 1):

        count = int(
            cluster_counts[cluster_id - 1]
        )

        percentage = (
            count / valid_pixel_count * 100
            if valid_pixel_count else 0
        )

        distribution[str(cluster_id)] = {
            "pixels": count,
            "percentage": round(
                percentage, 4
            )
        }

    scene_report = {
        "input": input_path.name,
        "output": str(output_path),
        "width": int(profile["width"]),
        "height": int(profile["height"]),
        "valid_pixels": int(valid_pixel_count),
        "invalid_pixels": int(invalid_pixel_count),
        "total_pixels": int(total_pixels),
        "cluster_distribution": distribution
    }

    print("Valid pixels:", f"{valid_pixel_count:,}")
    print("Invalid pixels:", f"{invalid_pixel_count:,}")
    print("Output:", output_path)

    return scene_report


def main():

    feature_files = discover_feature_files()

    print("SCENES DISCOVERED:", len(feature_files))

    training_data, scene_details = (
        collect_training_samples(feature_files)
    )

    model = train_model(training_data)

    save_model(model)

    print("\nGENERATING FINAL K4 CLASSIFICATION MAPS")
    print("=" * 60)

    scene_reports = []
    failures = []

    for path in feature_files:

        try:

            result = predict_scene(
                model,
                path
            )

            scene_reports.append(result)

        except Exception as error:

            failures.append({
                "scene": path.name,
                "error": str(error)
            })

            print(f"FAILED: {path.name}")
            print(error)

    report = {
        "model": "MiniBatchKMeans",
        "model_path": str(MODEL_PATH),
        "cluster_count": N_CLUSTERS,
        "feature_count": EXPECTED_FEATURE_COUNT,
        "feature_order": [
            "B02", "B03", "B04",
            "B08", "NDVI", "NDWI"
        ],
        "configuration": {
            "n_clusters": N_CLUSTERS,
            "init": INIT_METHOD,
            "n_init": N_INIT,
            "batch_size": BATCH_SIZE,
            "max_iter": MAX_ITER,
            "max_no_improvement": MAX_NO_IMPROVEMENT,
            "reassignment_ratio": REASSIGNMENT_RATIO,
            "tol": TOL,
            "random_state": RANDOM_STATE
        },
        "training": {
            "total_samples": int(
                len(training_data)
            ),
            "sample_seed": SAMPLE_SEED,
            "samples_per_scene": SAMPLES_PER_SCENE,
            "inertia": float(model.inertia_),
            "iterations": int(model.n_iter_),
            "scene_details": scene_details
        },
        "cluster_centers": (
            model.cluster_centers_.tolist()
        ),
        "scenes_discovered": len(feature_files),
        "scenes_successful": len(scene_reports),
        "scenes_failed": len(failures),
        "scene_results": scene_reports,
        "failures": failures,
        "limitations": [
            "Clusters are unsupervised spectral groups",
            "Cluster IDs do not represent verified land-cover classes",
            "No ground-truth labels are available for accuracy assessment",
            "Input features must use the existing normalization parameters",
            "Environmental interpretation remains provisional"
        ]
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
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

    print("\nFINAL K4 TRAINING COMPLETED")
    print("=" * 60)

    print("Scenes discovered:", len(feature_files))
    print("Scenes successful:", len(scene_reports))
    print("Scenes failed:", len(failures))
    print("Model:", MODEL_PATH)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
