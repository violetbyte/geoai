
from pathlib import Path
import json

import numpy as np
import rasterio
from scipy import ndimage


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4" / "cluster_maps"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "k4_spatial_coherence_report.json"
)

STRUCTURE = np.ones((3, 3), dtype=np.uint8)


def main():

    files = sorted(
        INPUT_DIR.glob("*_k4_clusters.tif")
    )

    if not files:
        raise FileNotFoundError(
            f"No cluster maps found in {INPUT_DIR}"
        )

    results = {}

    for path in files:

        scene_name = path.name.replace(
            "_k4_clusters.tif", ""
        )

        with rasterio.open(path) as src:
            data = src.read(1)

        valid = (
            (data >= 1)
            & (data <= 4)
        )

        scene_result = {
            "status": "success",
            "clusters": {}
        }

        for cluster_id in range(1, 5):

            mask = (
                valid
                & (data == cluster_id)
            )

            total_pixels = int(mask.sum())

            if total_pixels == 0:
                scene_result["clusters"][
                    str(cluster_id)
                ] = {
                    "total_pixels": 0
                }
                continue

            labels, component_count = (
                ndimage.label(
                    mask,
                    structure=STRUCTURE
                )
            )

            component_sizes = np.bincount(
                labels.ravel()
            )[1:]

            largest_component = int(
                component_sizes.max()
            ) if len(component_sizes) else 0

            isolated_pixels = int(
                np.sum(
                    component_sizes == 1
                )
            )

            scene_result["clusters"][
                str(cluster_id)
            ] = {

                "total_pixels": total_pixels,

                "connected_components": int(
                    component_count
                ),

                "largest_component_pixels": (
                    largest_component
                ),

                "largest_component_percentage": round(
                    largest_component / total_pixels * 100,
                    4
                ),

                "isolated_pixels": isolated_pixels,

                "isolated_pixel_percentage": round(
                    isolated_pixels / total_pixels * 100,
                    4
                ),
            }

        results[scene_name] = scene_result

        print(
            f"Spatial assessment completed: {scene_name}"
        )

    report = {
        "algorithm": "8-neighbour connected components",
        "total_scenes": len(results),
        "successful_scenes": len(results),
        "failed_scenes": 0,
        "connectivity": "8-neighbour",
        "results": results,
        "limitations": [
            "Spatial coherence does not prove land-cover correctness",
            "Connected components depend on image resolution",
            "Cluster geometry is not equivalent to ecological habitat structure"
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

    print("\nK=4 SPATIAL COHERENCE COMPLETED")
    print(f"Report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
