from pathlib import Path
import json
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "change_detection"

DATE_KEYS = [
    "DATE_ACQUIRED",
    "ACQUISITION_DATE",
    "SENSING_TIME",
    "DATATAKE_IDENTIFIER",
    "PRODUCT_START_TIME",
    "TIFFTAG_DATETIME"
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = []

    files = list(RAW_DIR.rglob("*.tif")) + list(RAW_DIR.rglob("*.tiff"))

    for path in sorted(set(files)):
        try:
            with rasterio.open(path) as src:
                tags = src.tags()
                date_metadata = {
                    key: value
                    for key, value in tags.items()
                    if key in DATE_KEYS
                }

                report.append({
                    "file": str(path.relative_to(PROJECT_ROOT)),
                    "filename": path.name,
                    "parent_folder": path.parent.name,
                    "tags": tags,
                    "date_metadata": date_metadata
                })

        except Exception as error:
            report.append({
                "file": str(path.relative_to(PROJECT_ROOT)),
                "error": str(error)
            })

    output_path = OUTPUT_DIR / "raw_metadata_report.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)

    print("RAW METADATA INSPECTION COMPLETED")
    print(f"Files inspected: {len(files)}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()