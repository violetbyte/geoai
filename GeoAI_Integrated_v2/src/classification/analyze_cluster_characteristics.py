
from pathlib import Path
import json

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT / "data" / "processed" / "features"
)

CLUSTER_DIR = (
    PROJECT_ROOT / "outputs" / "classification" / "cluster_maps"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
)

FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI"]

N_CLUSTERS = 6


def create_accumulator():

    return {
        "count": 0,
        "sum": np.zeros(len(FEATURE_NAMES), dtype=np.float64),
        "sum_sq": np.zeros(len(FEATURE_NAMES), dtype=np.float64),
        "minimum": np.full(len(FEATURE_NAMES), np.inf),
        "maximum": np.full(len(FEATURE_NAMES), -np.inf)
    }


def update_accumulator(accumulator, pixels):

    if pixels.size == 0:
        return

    accumulator["count"] += pixels.shape[0]
    accumulator["sum"] += np.sum(pixels, axis=0, dtype=np.float64)
    accumulator["sum_sq"] += np.sum(
        pixels.astype(np.float64) ** 2, axis=0
    )

    accumulator["minimum"] = np.minimum(
        accumulator["minimum"], np.min(pixels, axis=0)
    )

    accumulator["maximum"] = np.maximum(
        accumulator["maximum"], np.max(pixels, axis=0)
    )


def finalize_accumulator(accumulator):

    count = accumulator["count"]

    if count == 0:
        return {
            "pixel_count": 0,
            "features": None
        }

    means = accumulator["sum"] / count

    variance = (
        accumulator["sum_sq"] / count
        - means ** 2
    )

    std = np.sqrt(np.maximum(variance, 0))

    features = {}

    for index, name in enumerate(FEATURE_NAMES):

        features[name] = {
            "mean": float(means[index]),
            "standard_deviation": float(std[index]),
            "minimum": float(accumulator["minimum"][index]),
            "maximum": float(accumulator["maximum"][index])
        }

    return {
        "pixel_count": int(count),
        "features": features
    }


def check_alignment(source, cluster):

    return (
        source.width == cluster.width
        and source.height == cluster.height
        and source.crs == cluster.crs
        and source.transform == cluster.transform
    )


def analyze_scene(feature_path, cluster_path, global_accumulators):

    scene_accumulators = {
        cluster_id: create_accumulator()
        for cluster_id in range(1, N_CLUSTERS + 1)
    }

    with rasterio.open(feature_path) as source, \
            rasterio.open(cluster_path) as cluster:

        if not check_alignment(source, cluster):
            raise ValueError("Feature and cluster rasters are not aligned.")

        if source.count != len(FEATURE_NAMES):
            raise ValueError("Unexpected number of feature bands.")

        total_valid_pixels = 0

        for _, window in cluster.block_windows(1):

            cluster_data = cluster.read(1, window=window)

            feature_data = source.read(
                window=window
            ).astype(np.float32)

            valid = (
                np.all(np.isfinite(feature_data), axis=0)
                & (cluster_data >= 1)
                & (cluster_data <= N_CLUSTERS)
            )

            if source.nodata is not None:
                valid &= np.all(
                    feature_data != source.nodata, axis=0
                )

            total_valid_pixels += int(valid.sum())

            for cluster_id in range(1, N_CLUSTERS + 1):

                mask = valid & (cluster_data == cluster_id)

                if not np.any(mask):
                    continue

                pixels = feature_data[:, mask].T

                update_accumulator(
                    scene_accumulators[cluster_id], pixels
                )

                update_accumulator(
                    global_accumulators[cluster_id], pixels
                )

    cluster_results = {}

    for cluster_id, accumulator in scene_accumulators.items():

        statistics = finalize_accumulator(accumulator)

        count = statistics["pixel_count"]

        statistics["percentage_of_valid_pixels"] = (
            round(count / total_valid_pixels * 100, 4)
            if total_valid_pixels else 0
        )

        cluster_results[str(cluster_id)] = statistics

    return {
        "valid_pixels": total_valid_pixels,
        "clusters": cluster_results
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_files = sorted(
        FEATURE_DIR.glob("*_features.tif")
    )

    if not feature_files:
        raise FileNotFoundError("No feature rasters found.")

    global_accumulators = {
        cluster_id: create_accumulator()
        for cluster_id in range(1, N_CLUSTERS + 1)
    }

    report = {
        "algorithm": "MiniBatchKMeans",
        "feature_names": FEATURE_NAMES,
        "number_of_clusters": N_CLUSTERS,
        "total_scenes": len(feature_files),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "scenes": {},
        "overall_cluster_statistics": {}
    }

    for feature_path in feature_files:

        cluster_path = (
            CLUSTER_DIR /
            f"{feature_path.stem}_clusters.tif"
        )

        try:

            if not cluster_path.exists():
                raise FileNotFoundError(
                    f"Cluster map missing: {cluster_path}"
                )

            result = analyze_scene(
                feature_path,
                cluster_path,
                global_accumulators
            )

            report["scenes"][feature_path.stem] = result
            report["successful_scenes"] += 1

            print(f"Analysed: {feature_path.name}")

        except Exception as error:

            report["failed_scenes"] += 1

            report["scenes"][feature_path.stem] = {
                "error": str(error)
            }

            print(f"Failed: {feature_path.name} - {error}")

    total_valid_pixels = sum(
        accumulator["count"]
        for accumulator in global_accumulators.values()
    )

    for cluster_id, accumulator in global_accumulators.items():

        statistics = finalize_accumulator(accumulator)

        count = statistics["pixel_count"]

        statistics["percentage_of_all_valid_pixels"] = (
            round(count / total_valid_pixels * 100, 4)
            if total_valid_pixels else 0
        )

        report["overall_cluster_statistics"][
            str(cluster_id)
        ] = statistics

    report_path = (
        OUTPUT_DIR / "cluster_characteristics_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nCLUSTER CHARACTERISTICS ANALYSIS COMPLETED")
    print(f"Successful scenes: {report['successful_scenes']}")
    print(f"Failed scenes: {report['failed_scenes']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
