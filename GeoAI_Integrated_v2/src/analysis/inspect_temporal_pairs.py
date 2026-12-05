
from pathlib import Path
import json

import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
INDEX_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "quality_controlled_indices"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "change_detection"


def inspect_pair(scene_a, scene_b):
    result = {"scene_a": scene_a, "scene_b": scene_b}

    for folder_name, scene in [
        ("aligned", scene_a),
        ("aligned", scene_b)
    ]:
        scene_dir = IMAGE_DIR / scene

        for band_path in sorted(scene_dir.glob("*.tif")):
            with rasterio.open(band_path) as src:
                result.setdefault(scene, {})[band_path.stem] = {
                    "width": src.width,
                    "height": src.height,
                    "crs": str(src.crs),
                    "transform": str(src.transform),
                    "bounds": str(src.bounds)
                }

    a = result[scene_a]
    b = result[scene_b]

    comparison = {}

    for band in sorted(set(a) & set(b)):
        comparison[band] = {
            "same_dimensions": (
                a[band]["width"] == b[band]["width"]
                and a[band]["height"] == b[band]["height"]
            ),
            "same_crs": a[band]["crs"] == b[band]["crs"],
            "same_transform": (
                a[band]["transform"] == b[band]["transform"]
            ),
            "same_bounds": a[band]["bounds"] == b[band]["bounds"]
        }

    result["comparison"] = comparison

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scenes = sorted(
        folder.name for folder in IMAGE_DIR.iterdir()
        if folder.is_dir()
    )

    if len(scenes) < 2:
        raise RuntimeError("At least two scenes are required")

    # Inspect every discovered scene pair.
    results = []

    for i in range(len(scenes)):
        for j in range(i + 1, len(scenes)):
            results.append(inspect_pair(scenes[i], scenes[j]))

    report_path = OUTPUT_DIR / "temporal_pair_inspection.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("TEMPORAL PAIR INSPECTION COMPLETED")
    print(f"Scenes discovered: {len(scenes)}")
    print(f"Pairs inspected: {len(results)}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
