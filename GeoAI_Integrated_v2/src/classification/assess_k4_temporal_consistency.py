
from pathlib import Path
import json

import numpy as np
import rasterio

from rasterio.warp import reproject, Resampling


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4" / "cluster_maps"
)

DATES_PATH = (
    PROJECT_ROOT / "configs" / "scene_dates.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "k4_temporal_consistency_report.json"
)

NODATA = 0


def load_dates():

    with open(DATES_PATH, "r", encoding="utf-8") as file:
        dates = json.load(file)

    return dates


def load_raster(path):

    with rasterio.open(path) as src:

        data = src.read(1)

        return {
            "data": data,
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
        }


def same_grid(first, second):

    return (
        first["width"] == second["width"]
        and first["height"] == second["height"]
        and first["transform"] == second["transform"]
        and first["crs"] == second["crs"]
    )


def calculate_transition(earlier, later):

    common_valid = (
        (earlier >= 1)
        & (earlier <= 4)
        & (later >= 1)
        & (later <= 4)
    )

    earlier_valid = earlier[common_valid]
    later_valid = later[common_valid]

    matrix = np.zeros((4, 4), dtype=np.int64)

    np.add.at(
        matrix,
        (earlier_valid - 1, later_valid - 1),
        1
    )

    total = int(common_valid.sum())

    stable = int(
        np.sum(earlier_valid == later_valid)
    )

    retention = {}

    for cluster_id in range(1, 5):

        earlier_mask = (
            earlier_valid == cluster_id
        )

        earlier_count = int(earlier_mask.sum())

        retained = int(
            np.sum(
                later_valid[earlier_mask] == cluster_id
            )
        )

        retention[str(cluster_id)] = {
            "earlier_pixels": earlier_count,
            "retained_pixels": retained,
            "changed_pixels": earlier_count - retained,
            "retention_percentage": round(
                retained / earlier_count * 100,
                4
            ) if earlier_count else None
        }

    return {
        "common_valid_pixels": total,
        "stable_pixels": stable,
        "changed_pixels": total - stable,
        "stable_percentage": round(
            stable / total * 100, 4
        ) if total else None,
        "changed_percentage": round(
            (total - stable) / total * 100, 4
        ) if total else None,
        "cluster_ids": [1, 2, 3, 4],
        "transition_matrix": {
            str(i + 1): {
                str(j + 1): int(matrix[i, j])
                for j in range(4)
            }
            for i in range(4)
        },
        "per_cluster_retention": retention,
    }


def main():

    dates = load_dates()

    files = sorted(
        INPUT_DIR.glob("*_k4_clusters.tif")
    )

    scenes = []

    for path in files:

        scene_name = path.name.replace(
            "_k4_clusters.tif", ""
        )

        if scene_name not in dates:
            continue

        scenes.append({
            "name": scene_name,
            "date": dates[scene_name],
            "path": path,
        })

    scenes.sort(
        key=lambda item: item["date"]
    )

    results = {}

    matching_pairs = 0
    successful_pairs = 0

    for index, earlier_scene in enumerate(scenes):

        for later_scene in scenes[index + 1:]:

            earlier = load_raster(
                earlier_scene["path"]
            )

            later = load_raster(
                later_scene["path"]
            )

            if not same_grid(earlier, later):
                continue

            matching_pairs += 1

            pair_name = (
                f"{earlier_scene['name']}_to_"
                f"{later_scene['name']}"
            )

            try:

                result = calculate_transition(
                    earlier["data"],
                    later["data"]
                )

                result["status"] = "success"
                result["earlier_date"] = (
                    earlier_scene["date"]
                )
                result["later_date"] = (
                    later_scene["date"]
                )

                results[pair_name] = result

                successful_pairs += 1

                print(
                    f"Assessed: {pair_name}"
                )

            except Exception as error:

                results[pair_name] = {
                    "status": "failed",
                    "error": str(error)
                }

    report = {
        "total_scenes_discovered": len(scenes),
        "matching_pairs_discovered": matching_pairs,
        "successful_pairs": successful_pairs,
        "failed_pairs": matching_pairs - successful_pairs,
        "cluster_count": 4,
        "results": results,
        "limitations": [
            "Temporal retention measures spectral cluster persistence",
            "Cluster transitions do not prove physical land-cover change",
            "Seasonality and acquisition conditions may affect assignments",
            "Only identical spatial grids are compared",
        ],
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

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

    print("\nK=4 TEMPORAL CONSISTENCY COMPLETED")
    print(f"Scenes: {len(scenes)}")
    print(f"Matching pairs: {matching_pairs}")
    print(f"Successful pairs: {successful_pairs}")
    print(f"Failed pairs: {matching_pairs - successful_pairs}")
    print(f"Report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
