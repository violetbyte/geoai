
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
    PROJECT_ROOT / "outputs" / "classification" / "experiments" / "k4"
)

MAP_DIR = OUTPUT_DIR / "cluster_maps"

MODEL_PATH = OUTPUT_DIR / "k4_kmeans_model.joblib"

REPORT_PATH = OUTPUT_DIR / "k4_classification_report.json"

N_CLUSTERS = 4
SAMPLES_PER_SCENE = 10000
RANDOM_STATE = 42
BATCH_SIZE = 4096


def main():

    files = sorted(INPUT_DIR.glob("*_features.tif"))

    if not files:
        raise FileNotFoundError(
            f"No feature rasters found in {INPUT_DIR}"
        )

    MAP_DIR.mkdir(parents=True, exist_ok=True)

    training_samples = []

    # Collect balanced samples across scenes.

    for path in files:

        with rasterio.open(path) as src:

            data = src.read().astype(np.float32)

            pixels = np.moveaxis(
                data, 0, -1
            ).reshape(-1, data.shape[0])

            valid = np.all(
                np.isfinite(pixels), axis=1
            )

            pixels = pixels[valid]

            if len(pixels) == 0:
                continue

            rng = np.random.default_rng(RANDOM_STATE)

            count = min(
                SAMPLES_PER_SCENE,
                len(pixels)
            )

            indices = rng.choice(
                len(pixels),
                size=count,
                replace=False
            )

            training_samples.append(
                pixels[indices]
            )

            print(
                f"Training samples from {path.name}: {count}"
            )

    if not training_samples:
        raise ValueError("No training samples available")

    training_samples = np.concatenate(
        training_samples,
        axis=0
    )

    print(
        f"\nTotal training samples: {len(training_samples)}"
    )

    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        batch_size=BATCH_SIZE,
        n_init=10,
    )

    model.fit(training_samples)

    joblib.dump(model, MODEL_PATH)

    results = {}

    # Classify every scene with the same fitted model.

    for path in files:

        scene_name = path.stem.replace(
            "_features", ""
        )

        output_path = (
            MAP_DIR / f"{scene_name}_k4_clusters.tif"
        )

        with rasterio.open(path) as src:

            data = src.read().astype(np.float32)

            profile = src.profile.copy()

            pixels = np.moveaxis(
                data, 0, -1
            ).reshape(-1, data.shape[0])

            valid = np.all(
                np.isfinite(pixels), axis=1
            )

            predictions = np.zeros(
                len(pixels),
                dtype=np.uint8
            )

            if np.any(valid):

                predictions[valid] = (
                    model.predict(pixels[valid]) + 1
                ).astype(np.uint8)

            prediction_map = predictions.reshape(
                src.height,
                src.width
            )

            profile.update(
                count=1,
                dtype="uint8",
                nodata=0,
                compress="lzw"
            )

            with rasterio.open(
                output_path, "w", **profile
            ) as dst:

                dst.write(
                    prediction_map,
                    1
                )

            counts = np.bincount(
                predictions[valid],
                minlength=N_CLUSTERS + 1
            )[1:]

            total = int(counts.sum())

            results[scene_name] = {
                "status": "success",
                "valid_pixels": total,
                "cluster_distribution": {
                    str(index + 1): {
                        "pixels": int(count),
                        "percentage": round(
                            float(count / total * 100), 4
                        ) if total else 0
                    }
                    for index, count in enumerate(counts)
                },
                "output": str(output_path),
            }

        print(
            f"Classified: {scene_name}"
        )

    report = {
        "algorithm": "MiniBatchKMeans",
        "clusters": N_CLUSTERS,
        "features": [
            "B02", "B03", "B04",
            "B08", "NDVI", "NDWI"
        ],
        "training_samples": len(training_samples),
        "model_path": str(MODEL_PATH),
        "cluster_centers": model.cluster_centers_.tolist(),
        "results": results,
        "limitations": [
            "Experimental model; does not replace the existing K=6 model",
            "Cluster IDs are specific to this fitted model",
            "No ground-truth land-cover labels are available",
        ],
    }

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

    print("\nEXPERIMENTAL K=4 CLASSIFICATION COMPLETED")
    print(f"Model: {MODEL_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
