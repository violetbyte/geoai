
from pathlib import Path
import json
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "change_detection"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {}

    for scene_dir in sorted(INPUT_DIR.iterdir()):
        if not scene_dir.is_dir():
            continue

        scene_info = {}

        for path in sorted(scene_dir.glob("*.tif")):
            with rasterio.open(path) as src:
                scene_info[path.stem] = {
                    "tags": src.tags(),
                    "dataset_tags": src.tags(1),
                    "crs": str(src.crs),
                    "bounds": str(src.bounds)
                }

        report[scene_dir.name] = scene_info

    output_path = OUTPUT_DIR / "scene_metadata_report.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, default=str)

    print("SCENE METADATA INSPECTION COMPLETED")
    print(f"Scenes inspected: {len(report)}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
