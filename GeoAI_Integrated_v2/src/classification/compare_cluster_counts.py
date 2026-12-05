
from pathlib import Path
import json

import numpy as np
import rasterio

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "normalized_features"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "cluster_count_comparison.json"
)

CLUSTER_COUNTS = [3, 4, 5, 6, 7, 8]

SAMPLES_PER_SCENE = 10000

RANDOM_STATE = 42


def collect_samples():

    files = sorted(INPUT_DIR.glob("*_features.tif"))

    if not files:
        raise FileNotFoundError(
            f"No feature rasters found in {INPUT_DIR}"
        )

    all_samples = []

    for path in files:

        with rasterio.open(path) as src:

            data = src.read().astype(np.float32)

            if data.shape[0] != 6:
                raise ValueError(
                    f"Expected six feature bands: {path.name}"
                )

            pixels = np.moveaxis(data, 0, -1).reshape(-1, 6)

            valid = np.all(np.isfinite(pixels), axis=1)

            pixels = pixels[valid]

            if len(pixels) == 0:
                continue

            rng = np.random.default_rng(
                RANDOM_STATE
            )

            sample_count = min(
                SAMPLES_PER_SCENE,
                len(pixels)
            )

            indices = rng.choice(
                len(pixels),
                size=sample_count,
                replace=False
            )

            all_samples.append(pixels[indices])

            print(
                f"Sampled {sample_count:,} pixels "
                f"from {path.name}"
            )

    if not all_samples:
        raise ValueError("No valid samples collected")

    return np.concatenate(all_samples, axis=0)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    samples = collect_samples()

    print(
        f"\nTotal samples: {len(samples):,}"
    )

    results = []

    for k in CLUSTER_COUNTS:

        print(f"\nTesting K = {k}")

        model = MiniBatchKMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            batch_size=4096,
            n_init=10,
        )

        labels = model.fit_predict(samples)

        silhouette = silhouette_score(
            samples,
            labels,
            sample_size=min(10000, len(samples)),
            random_state=RANDOM_STATE,
        )

        db_index = davies_bouldin_score(
            samples,
            labels,
        )

        ch_index = calinski_harabasz_score(
            samples,
            labels,
        )

        result = {
            "clusters": k,
            "inertia": float(model.inertia_),
            "silhouette_score": float(silhouette),
            "davies_bouldin_score": float(db_index),
            "calinski_harabasz_score": float(ch_index),
            "cluster_population": {
                str(cluster_id): int(count)
                for cluster_id, count in zip(
                    *np.unique(
                        labels,
                        return_counts=True
                    )
                )
            },
        }

        results.append(result)

        print(
            f"Silhouette: {silhouette:.5f}"
        )

        print(
            f"Davies-Bouldin: {db_index:.5f}"
        )

        print(
            f"Calinski-Harabasz: {ch_index:.2f}"
        )

        print(
            f"Inertia: {model.inertia_:.2f}"
        )

    report = {
        "algorithm": "MiniBatchKMeans",
        "feature_count": 6,
        "total_samples": len(samples),
        "samples_per_scene": SAMPLES_PER_SCENE,
        "tested_cluster_counts": CLUSTER_COUNTS,
        "results": results,
        "limitations": [
            "Metrics measure feature-space clustering quality",
            "No ground-truth land-cover labels are used",
            "Best internal metric does not guarantee best "
            "environmental interpretation",
            "Results depend on sampling and initialization",
        ],
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nCLUSTER COUNT COMPARISON COMPLETED")
    print(f"Report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
