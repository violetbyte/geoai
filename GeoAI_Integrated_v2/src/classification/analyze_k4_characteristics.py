
from pathlib import Path
import json

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT / "data" / "processed" / "features"
)

CLUSTER_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4" / "cluster_maps"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4"
)

OUTPUT_JSON = (
    OUTPUT_DIR / "k4_cluster_characteristics.json"
)

BAND_NAMES = [
    "B02", "B03", "B04", "B08", "NDVI", "NDWI"
]


def main():

    cluster_files = sorted(
        CLUSTER_DIR.glob("*_k4_clusters.tif")
    )

    if not cluster_files:
        raise FileNotFoundError(
            f"No K4 cluster maps found in {CLUSTER_DIR}"
        )

    cluster_values = {}

    for cluster_id in range(1, 5):

        cluster_values[str(cluster_id)] = {
            band: [] for band in BAND_NAMES
        }

    scene_results = {}

    for cluster_path in cluster_files:

        scene_name = cluster_path.name.replace(
            "_k4_clusters.tif", ""
        )

        feature_path = (
            FEATURE_DIR / f"{scene_name}_features.tif"
        )

        if not feature_path.exists():
            print(
                f"Skipping missing feature file: {scene_name}"
            )
            continue

        with rasterio.open(feature_path) as feature_src, \
             rasterio.open(cluster_path) as cluster_src:

            if (
                feature_src.shape != cluster_src.shape
                or feature_src.transform != cluster_src.transform
                or feature_src.crs != cluster_src.crs
            ):
                raise ValueError(
                    f"Grid mismatch: {scene_name}"
                )

            features = feature_src.read().astype(
                np.float32
            )

            clusters = cluster_src.read(1)

            valid = (
                (clusters >= 1)
                & (clusters <= 4)
                & np.all(
                    np.isfinite(features),
                    axis=0
                )
            )

            scene_results[scene_name] = {}

            for cluster_id in range(1, 5):

                mask = valid & (
                    clusters == cluster_id
                )

                count = int(mask.sum())

                if count == 0:
                    continue

                scene_results[scene_name][
                    str(cluster_id)
                ] = {
                    "pixel_count": count
                }

                for band_index, band_name in enumerate(
                    BAND_NAMES
                ):

                    values = features[
                        band_index
                    ][mask]

                    cluster_values[
                        str(cluster_id)
                    ][band_name].append(values)

    overall = {}

    total_pixels = 0

    for cluster_id, band_data in cluster_values.items():

        pixel_count = 0

        band_statistics = {}

        for band_name, arrays in band_data.items():

            if not arrays:
                continue

            values = np.concatenate(arrays)

            if band_name == BAND_NAMES[0]:
                pixel_count = len(values)

            band_statistics[band_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
            }

        total_pixels += pixel_count

        overall[cluster_id] = {
            "pixel_count": pixel_count,
            "percentage_of_valid_pixels": None,
            "features": band_statistics,
        }

    for item in overall.values():

        item["percentage_of_valid_pixels"] = round(
            item["pixel_count"] / total_pixels * 100,
            4
        ) if total_pixels else 0

    report = {
        "number_of_clusters": 4,
        "total_scenes": len(scene_results),
        "total_valid_pixels": total_pixels,
        "overall_cluster_statistics": overall,
        "scene_results": scene_results,
        "interpretation_note": (
            "Spectral characteristics are preliminary. "
            "They do not constitute validated land-cover labels."
        ),
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nK=4 CLUSTER CHARACTERISTICS COMPLETED")
    print(f"Scenes analyzed: {len(scene_results)}")
    print(f"Total valid pixels: {total_pixels:,}")

    for cluster_id, item in overall.items():

        features = item["features"]

        print(
            f"\nCluster {cluster_id}: "
            f"{item['percentage_of_valid_pixels']}%"
        )

        print(
            f"Mean NDVI: "
            f"{features['NDVI']['mean']:.4f}"
        )

        print(
            f"Mean NDWI: "
            f"{features['NDWI']['mean']:.4f}"
        )

    print(f"\nReport: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
