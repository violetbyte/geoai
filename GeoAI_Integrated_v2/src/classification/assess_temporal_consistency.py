
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLUSTER_DIR = PROJECT_ROOT / "outputs" / "classification" / "cluster_maps"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification"

DATE_FILE = CONFIG_DIR / "scene_dates.json"
REPORT_PATH = OUTPUT_DIR / "temporal_consistency_report.json"


def load_dates():
    if not DATE_FILE.exists():
        return {}

    with open(DATE_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def discover_scenes():
    return sorted(CLUSTER_DIR.glob("*_features_clusters.tif"))


def get_grid_signature(src):
    return (
        src.width,
        src.height,
        str(src.crs),
        tuple(src.transform),
    )


def evaluate_pair(earlier_file, later_file):
    with rasterio.open(earlier_file) as earlier_src, \
            rasterio.open(later_file) as later_src:

        if get_grid_signature(earlier_src) != get_grid_signature(later_src):
            raise ValueError("Scenes do not share the same spatial grid")

        earlier_map = earlier_src.read(1)
        later_map = later_src.read(1)

        earlier_valid = (
            (earlier_src.dataset_mask() > 0)
            & (earlier_map > 0)
        )

        later_valid = (
            (later_src.dataset_mask() > 0)
            & (later_map > 0)
        )

        common_valid = earlier_valid & later_valid

        earlier_labels = earlier_map[common_valid].astype(np.int32)
        later_labels = later_map[common_valid].astype(np.int32)

        total_pixels = len(earlier_labels)

        if total_pixels == 0:
            raise ValueError("No common valid pixels between scenes")

        cluster_ids = sorted(
            set(np.unique(earlier_labels).tolist())
            | set(np.unique(later_labels).tolist())
        )

        max_cluster_id = max(cluster_ids)
        base = max_cluster_id + 1

        encoded = earlier_labels * base + later_labels

        counts = np.bincount(
            encoded,
            minlength=base * base,
        ).reshape(base, base)

        transition_matrix = {}
        per_cluster = {}

        for earlier_id in cluster_ids:
            transition_matrix[str(earlier_id)] = {
                str(later_id): int(counts[earlier_id, later_id])
                for later_id in cluster_ids
            }

            earlier_count = int(np.sum(counts[earlier_id, :]))
            retained_count = int(counts[earlier_id, earlier_id])
            changed_count = earlier_count - retained_count

            retention_percentage = (
                retained_count / earlier_count * 100
                if earlier_count > 0
                else None
            )

            per_cluster[str(earlier_id)] = {
                "earlier_pixels": earlier_count,
                "retained_pixels": retained_count,
                "changed_pixels": changed_count,
                "retention_percentage": (
                    round(retention_percentage, 4)
                    if retention_percentage is not None
                    else None
                ),
            }

        stable_pixels = int(np.sum(earlier_labels == later_labels))
        changed_pixels = total_pixels - stable_pixels

        return {
            "status": "success",
            "common_valid_pixels": int(total_pixels),
            "stable_pixels": stable_pixels,
            "changed_pixels": changed_pixels,
            "stable_percentage": round(
                stable_pixels / total_pixels * 100, 4
            ),
            "changed_percentage": round(
                changed_pixels / total_pixels * 100, 4
            ),
            "cluster_ids": [int(x) for x in cluster_ids],
            "transition_matrix": transition_matrix,
            "per_cluster_retention": per_cluster,
        }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scene_files = discover_scenes()
    dates = load_dates()

    report = {
        "total_scenes_discovered": len(scene_files),
        "matching_pairs_discovered": 0,
        "successful_pairs": 0,
        "failed_pairs": 0,
        "results": {},
    }

    # Group scenes by identical spatial grid.
    grid_groups = {}

    for scene_file in scene_files:
        scene_name = scene_file.name.replace(
            "_features_clusters.tif", ""
        )

        try:
            with rasterio.open(scene_file) as src:
                signature = get_grid_signature(src)

            grid_groups.setdefault(signature, []).append(
                (scene_name, scene_file)
            )

        except Exception as error:
            report["results"][scene_name] = {
                "status": "failed",
                "error": str(error),
            }
            report["failed_pairs"] += 1

    pairs = []

    for group in grid_groups.values():
        if len(group) < 2:
            continue

        # Order by acquisition date when available.
        group.sort(
            key=lambda item: (
                dates.get(item[0], "9999-99-99"),
                item[0],
            )
        )

        pairs.extend(combinations(group, 2))

    report["matching_pairs_discovered"] = len(pairs)

    if not pairs:
        print("No matching spatial-grid pairs discovered.")

    for earlier, later in pairs:
        earlier_name, earlier_file = earlier
        later_name, later_file = later

        pair_name = f"{earlier_name}_to_{later_name}"

        print(f"Assessing: {pair_name}")

        try:
            result = evaluate_pair(earlier_file, later_file)

            result["earlier_date"] = dates.get(earlier_name)
            result["later_date"] = dates.get(later_name)

            report["results"][pair_name] = result
            report["successful_pairs"] += 1

            print(
                f"  Stable: {result['stable_percentage']}%"
            )
            print(
                f"  Changed: {result['changed_percentage']}%"
            )

        except Exception as error:
            report["results"][pair_name] = {
                "status": "failed",
                "error": str(error),
            }

            report["failed_pairs"] += 1
            print(f"  FAILED: {error}")

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nTEMPORAL CONSISTENCY ASSESSMENT COMPLETED")
    print(f"Scenes discovered: {report['total_scenes_discovered']}")
    print(f"Matching pairs: {report['matching_pairs_discovered']}")
    print(f"Successful pairs: {report['successful_pairs']}")
    print(f"Failed pairs: {report['failed_pairs']}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
