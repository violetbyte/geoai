
import json
import random
from pathlib import Path

import numpy as np
import rasterio
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "data" / "processed" / "normalized_features"
CLUSTER_DIR = PROJECT_ROOT / "outputs" / "classification" / "cluster_maps"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification"

REPORT_PATH = OUTPUT_DIR / "cluster_quality_report.json"

MAX_SAMPLES = 50000
RANDOM_STATE = 42


def discover_scenes():
    """Discover feature rasters and their matching cluster maps."""

    feature_files = sorted(FEATURE_DIR.glob("*_features.tif"))

    scenes = []

    for feature_file in feature_files:
        scene_name = feature_file.name.replace("_features.tif", "")

        cluster_file = (
            CLUSTER_DIR / f"{scene_name}_features_clusters.tif"
        )

        if cluster_file.exists():
            scenes.append((scene_name, feature_file, cluster_file))

    return scenes


def evaluate_scene(scene_name, feature_file, cluster_file):
    """Evaluate cluster quality for one scene."""

    rng = np.random.default_rng(RANDOM_STATE)

    with rasterio.open(feature_file) as feature_src, \
            rasterio.open(cluster_file) as cluster_src:

        if feature_src.count != 6:
            raise ValueError(
                f"Expected 6 feature bands, found {feature_src.count}"
            )

        if (
            feature_src.width != cluster_src.width
            or feature_src.height != cluster_src.height
            or feature_src.transform != cluster_src.transform
            or feature_src.crs != cluster_src.crs
        ):
            raise ValueError("Feature and cluster rasters are not aligned")

        features = feature_src.read().astype(np.float32)
        clusters = cluster_src.read(1)

        feature_valid = np.all(np.isfinite(features), axis=0)

        if feature_src.dataset_mask().shape != clusters.shape:
            raise ValueError("Feature mask dimensions do not match")

        feature_valid &= feature_src.dataset_mask() > 0
        cluster_valid = cluster_src.dataset_mask() > 0

        valid_mask = (
            feature_valid
            & cluster_valid
            & (clusters > 0)
        )

        valid_rows, valid_cols = np.where(valid_mask)

        total_valid_pixels = len(valid_rows)

        if total_valid_pixels == 0:
            raise ValueError("No valid pixels available")

        sample_count = min(MAX_SAMPLES, total_valid_pixels)

        selected = rng.choice(
            total_valid_pixels,
            size=sample_count,
            replace=False,
        )

        rows = valid_rows[selected]
        cols = valid_cols[selected]

        X = features[:, rows, cols].T
        y = clusters[rows, cols].astype(np.int32)

        finite_samples = np.all(np.isfinite(X), axis=1)
        X = X[finite_samples]
        y = y[finite_samples]

        unique_clusters = np.unique(y)
        number_of_clusters = len(unique_clusters)

        if number_of_clusters < 2:
            raise ValueError(
                "At least two clusters are required for evaluation"
            )

        if number_of_clusters >= len(y):
            raise ValueError(
                "Insufficient samples relative to cluster count"
            )

        silhouette = silhouette_score(
            X,
            y,
            sample_size=min(10000, len(y)),
            random_state=RANDOM_STATE,
        )

        davies_bouldin = davies_bouldin_score(X, y)

        calinski_harabasz = calinski_harabasz_score(X, y)

        return {
            "status": "success",
            "total_valid_pixels": int(total_valid_pixels),
            "sampled_pixels": int(len(y)),
            "number_of_clusters": int(number_of_clusters),
            "cluster_ids": [
                int(cluster_id) for cluster_id in unique_clusters
            ],
            "silhouette_score": float(silhouette),
            "davies_bouldin_index": float(davies_bouldin),
            "calinski_harabasz_index": float(calinski_harabasz),
        }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scenes = discover_scenes()

    report = {
        "total_scenes_discovered": len(scenes),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "sampling_limit_per_scene": MAX_SAMPLES,
        "random_state": RANDOM_STATE,
        "results": {},
    }

    if not scenes:
        print("No matching feature and cluster rasters found.")
        return

    for scene_name, feature_file, cluster_file in scenes:

        print(f"Evaluating: {scene_name}")

        try:
            result = evaluate_scene(
                scene_name,
                feature_file,
                cluster_file,
            )

            report["results"][scene_name] = result
            report["successful_scenes"] += 1

            print(
                f"  Silhouette: "
                f"{result['silhouette_score']:.4f}"
            )
            print(
                f"  Davies-Bouldin: "
                f"{result['davies_bouldin_index']:.4f}"
            )
            print(
                f"  Calinski-Harabasz: "
                f"{result['calinski_harabasz_index']:.2f}"
            )

        except Exception as error:

            report["results"][scene_name] = {
                "status": "failed",
                "error": str(error),
            }

            report["failed_scenes"] += 1

            print(f"  FAILED: {error}")

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nCLUSTER QUALITY ASSESSMENT COMPLETED")
    print(f"Scenes discovered: {report['total_scenes_discovered']}")
    print(f"Successful: {report['successful_scenes']}")
    print(f"Failed: {report['failed_scenes']}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
