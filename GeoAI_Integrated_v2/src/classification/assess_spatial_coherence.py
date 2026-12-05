
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLUSTER_DIR = PROJECT_ROOT / "outputs" / "classification" / "cluster_maps"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification"

REPORT_PATH = OUTPUT_DIR / "spatial_coherence_report.json"

CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)


def assess_scene(scene_name, cluster_file):
    results = {}

    with rasterio.open(cluster_file) as src:
        cluster_map = src.read(1)
        valid_mask = (src.dataset_mask() > 0) & (cluster_map > 0)

        cluster_ids = np.unique(cluster_map[valid_mask])

        for cluster_id in cluster_ids:
            cluster_mask = valid_mask & (cluster_map == cluster_id)

            total_pixels = int(np.count_nonzero(cluster_mask))

            if total_pixels == 0:
                continue

            # Label connected regions using 8-neighbour connectivity.
            labeled, component_count = ndimage.label(
                cluster_mask,
                structure=CONNECTIVITY,
            )

            component_sizes = np.bincount(labeled.ravel())[1:]

            largest_component = (
                int(component_sizes.max())
                if len(component_sizes) > 0
                else 0
            )

            largest_component_percentage = (
                largest_component / total_pixels
            ) * 100

            # Count pixels with no same-cluster neighbour
            # among their eight surrounding pixels.
            neighbour_count = ndimage.convolve(
                cluster_mask.astype(np.uint8),
                CONNECTIVITY,
                mode="constant",
                cval=0,
            ) - cluster_mask.astype(np.uint8)

            isolated_pixels = int(
                np.count_nonzero(
                    cluster_mask & (neighbour_count == 0)
                )
            )

            isolated_percentage = (
                isolated_pixels / total_pixels
            ) * 100

            results[str(int(cluster_id))] = {
                "total_pixels": total_pixels,
                "connected_components": int(component_count),
                "largest_component_pixels": largest_component,
                "largest_component_percentage": round(
                    largest_component_percentage, 4
                ),
                "isolated_pixels": isolated_pixels,
                "isolated_pixel_percentage": round(
                    isolated_percentage, 4
                ),
            }

    return {
        "status": "success",
        "clusters": results,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cluster_files = sorted(
        CLUSTER_DIR.glob("*_features_clusters.tif")
    )

    report = {
        "total_scenes_discovered": len(cluster_files),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "connectivity": "8-neighbour",
        "results": {},
    }

    if not cluster_files:
        print("No cluster maps found.")
        return

    for cluster_file in cluster_files:
        scene_name = cluster_file.name.replace(
            "_features_clusters.tif", ""
        )

        print(f"Assessing: {scene_name}")

        try:
            result = assess_scene(scene_name, cluster_file)

            report["results"][scene_name] = result
            report["successful_scenes"] += 1

            for cluster_id, stats in result["clusters"].items():
                print(
                    f"  Cluster {cluster_id}: "
                    f"{stats['connected_components']} components, "
                    f"{stats['isolated_pixel_percentage']}% isolated"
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

    print("\nSPATIAL COHERENCE ASSESSMENT COMPLETED")
    print(f"Scenes discovered: {report['total_scenes_discovered']}")
    print(f"Successful: {report['successful_scenes']}")
    print(f"Failed: {report['failed_scenes']}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
