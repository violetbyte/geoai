
from pathlib import Path
import json
import joblib
import numpy as np
import rasterio
from sklearn.cluster import MiniBatchKMeans


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "normalized_features"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification" / "cluster_maps"
)

REPORT_DIR = PROJECT_ROOT / "outputs" / "classification"

MODEL_DIR = (
    PROJECT_ROOT / "outputs" / "classification" / "models"
)

FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI"]

# Configurable classification parameters
N_CLUSTERS = 6
SAMPLES_PER_SCENE = 50000
RANDOM_STATE = 42
BATCH_SIZE = 4096


def collect_training_samples(files):
    """Collect a balanced random sample from each scene."""

    rng = np.random.default_rng(RANDOM_STATE)
    scene_samples = []

    for path in files:
        with rasterio.open(path) as src:

            data = src.read().astype(np.float32)

            valid = np.all(np.isfinite(data), axis=0)

            if src.nodata is not None:
                valid &= np.all(data != src.nodata, axis=0)

            valid_indices = np.flatnonzero(valid)

            if valid_indices.size == 0:
                print(f"Skipping scene without valid pixels: {path.name}")
                continue

            sample_count = min(
                SAMPLES_PER_SCENE,
                valid_indices.size
            )

            selected = rng.choice(
                valid_indices,
                size=sample_count,
                replace=False
            )

            samples = data.reshape(
                len(FEATURE_NAMES), -1
            )[:, selected].T

            scene_samples.append(samples)

            print(
                f"Training samples collected: "
                f"{path.name} - {sample_count}"
            )

    if not scene_samples:
        raise ValueError("No valid training samples found.")

    return np.concatenate(scene_samples, axis=0)


def classify_scene(path, model):
    """Classify a scene window by window."""

    output_path = OUTPUT_DIR / f"{path.stem}_clusters.tif"

    with rasterio.open(path) as src:

        profile = src.profile.copy()

        profile.update(
            count=1,
            dtype="uint8",
            nodata=0,
            compress="lzw"
        )

        cluster_counts = {
            str(i): 0 for i in range(1, N_CLUSTERS + 1)
        }

        valid_pixel_count = 0

        with rasterio.open(output_path, "w", **profile) as dst:

            for _, window in src.block_windows(1):

                data = src.read(
                    window=window
                ).astype(np.float32)

                valid = np.all(np.isfinite(data), axis=0)

                if src.nodata is not None:
                    valid &= np.all(data != src.nodata, axis=0)

                output = np.zeros(
                    valid.shape,
                    dtype=np.uint8
                )

                if np.any(valid):

                    pixels = data[:, valid].T

                    predictions = model.predict(pixels) + 1

                    output[valid] = predictions.astype(np.uint8)

                    unique, counts = np.unique(
                        predictions,
                        return_counts=True
                    )

                    for cluster, count in zip(unique, counts):
                        cluster_counts[str(int(cluster))] += int(count)

                    valid_pixel_count += int(valid.sum())

                dst.write(output, 1, window=window)

        return {
            "output": str(output_path),
            "valid_pixels": valid_pixel_count,
            "cluster_pixel_counts": cluster_counts
        }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*_features.tif"))

    if not files:
        raise FileNotFoundError(
            f"No normalized feature rasters found in {INPUT_DIR}"
        )

    print(f"Scenes discovered: {len(files)}")

    training_samples = collect_training_samples(files)

    if training_samples.shape[0] < N_CLUSTERS:
        raise ValueError("Not enough training samples for clustering.")

    print(f"\nTotal training samples: {len(training_samples)}")
    print("Fitting MiniBatch K-Means...")

    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        batch_size=BATCH_SIZE,
        n_init=10
    )

    model.fit(training_samples)

    # Save the fitted KMeans model for future predictions.
    model_path = MODEL_DIR / "sentinel2_kmeans_model.joblib"

    joblib.dump(model, model_path)

    print(f"Trained model saved to: {model_path}")

    report = {
        "algorithm": "MiniBatchKMeans",
        "number_of_clusters": N_CLUSTERS,
        "feature_names": FEATURE_NAMES,
        "training_samples": int(len(training_samples)),
        "random_state": RANDOM_STATE,
        "scenes_discovered": len(files),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "cluster_centers": model.cluster_centers_.tolist(),
        "model_path": str(model_path),
        "results": {}
    }

    for path in files:

        try:
            result = classify_scene(path, model)

            report["results"][path.stem] = result
            report["successful_scenes"] += 1

            print(f"Classified: {path.name}")

        except Exception as error:

            report["failed_scenes"] += 1

            report["results"][path.stem] = {
                "error": str(error)
            }

            print(f"Failed: {path.name} - {error}")

    report_path = REPORT_DIR / "unsupervised_classification_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nUNSUPERVISED CLASSIFICATION COMPLETED")
    print(f"Successful scenes: {report['successful_scenes']}")
    print(f"Failed scenes: {report['failed_scenes']}")
    print(f"Model: {model_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
