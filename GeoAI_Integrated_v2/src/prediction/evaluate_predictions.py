
from pathlib import Path
import json
import csv
import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "outputs" / "predictions"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions"

EXPECTED_CLUSTERS = list(range(1, 7))
NODATA_VALUE = 0


def evaluate_scene(raster_path):

    with rasterio.open(raster_path) as src:

        prediction = src.read(1)

        total_pixels = int(prediction.size)

        nodata_pixels = int(
            np.count_nonzero(prediction == NODATA_VALUE)
        )

        valid_mask = np.isin(
            prediction,
            EXPECTED_CLUSTERS
        )

        valid_pixels = int(np.count_nonzero(valid_mask))

        unexpected_mask = ~np.isin(
            prediction,
            [NODATA_VALUE] + EXPECTED_CLUSTERS
        )

        unexpected_values = np.unique(
            prediction[unexpected_mask]
        ).tolist()

        cluster_counts = {}

        for cluster_id in EXPECTED_CLUSTERS:

            count = int(
                np.count_nonzero(prediction == cluster_id)
            )

            percentage = (
                (count / valid_pixels) * 100
                if valid_pixels > 0
                else 0.0
            )

            cluster_counts[str(cluster_id)] = {
                "pixel_count": count,
                "percentage": round(percentage, 6)
            }

        present_clusters = [
            int(cluster_id)
            for cluster_id, details in cluster_counts.items()
            if details["pixel_count"] > 0
        ]

        missing_clusters = [
            cluster
            for cluster in EXPECTED_CLUSTERS
            if cluster not in present_clusters
        ]

        cluster_total = sum(
            details["pixel_count"]
            for details in cluster_counts.values()
        )

        pixel_accounting_valid = (
            cluster_total + nodata_pixels == total_pixels
        )

        valid = (
            pixel_accounting_valid
            and not unexpected_values
        )

        return {
            "file": raster_path.name,

            "dimensions": {
                "height": src.height,
                "width": src.width
            },

            "crs": str(src.crs),

            "total_pixels": total_pixels,
            "valid_pixels": valid_pixels,
            "nodata_pixels": nodata_pixels,

            "valid_percentage": round(
                valid_pixels / total_pixels * 100,
                6
            ) if total_pixels else 0.0,

            "nodata_percentage": round(
                nodata_pixels / total_pixels * 100,
                6
            ) if total_pixels else 0.0,

            "cluster_counts": cluster_counts,

            "present_clusters": present_clusters,
            "missing_clusters": missing_clusters,

            "all_clusters_present": (
                len(missing_clusters) == 0
            ),

            "unexpected_values": unexpected_values,

            "pixel_accounting_valid": pixel_accounting_valid,
            "valid": valid
        }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_files = sorted(
        INPUT_DIR.glob("*_predicted.tif")
    )

    if not prediction_files:
        raise FileNotFoundError(
            f"No prediction rasters found in {INPUT_DIR}"
        )

    results = []
    failures = []

    for raster_path in prediction_files:

        try:

            result = evaluate_scene(raster_path)

            results.append(result)

            status = (
                "PASS"
                if result["valid"]
                else "CHECK"
            )

            print(
                f"{raster_path.name}: {status}"
            )

            print(
                f"    Valid pixels: {result['valid_pixels']}"
            )

            print(
                f"    NoData pixels: {result['nodata_pixels']}"
            )

            print(
                f"    Present clusters: {result['present_clusters']}"
            )

            if result["missing_clusters"]:
                print(
                    f"    Missing clusters: {result['missing_clusters']}"
                )

            if result["unexpected_values"]:
                print(
                    f"    Unexpected values: {result['unexpected_values']}"
                )

        except Exception as error:

            failures.append({
                "file": raster_path.name,
                "error": str(error)
            })

            print(
                f"FAILED: {raster_path.name}: {error}"
            )

    report = {

        "expected_clusters": EXPECTED_CLUSTERS,

        "nodata_value": NODATA_VALUE,

        "total_scenes": len(prediction_files),

        "successful_scenes": len(results),

        "failed_scenes": len(failures),

        "valid_scenes": sum(
            1 for result in results if result["valid"]
        ),

        "scenes_requiring_review": sum(
            1 for result in results if not result["valid"]
        ),

        "results": results,

        "failures": failures
    }

    json_path = (
        OUTPUT_DIR / "prediction_evaluation_report.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    csv_path = (
        OUTPUT_DIR / "prediction_cluster_distribution.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "scene",
            "cluster_id",
            "pixel_count",
            "percentage_valid",
            "valid_pixels",
            "nodata_pixels",
            "total_pixels"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            for cluster_id, details in result[
                "cluster_counts"
            ].items():

                writer.writerow({

                    "scene": result["file"],

                    "cluster_id": cluster_id,

                    "pixel_count": details["pixel_count"],

                    "percentage_valid": details["percentage"],

                    "valid_pixels": result["valid_pixels"],

                    "nodata_pixels": result["nodata_pixels"],

                    "total_pixels": result["total_pixels"]
                })

    print("\nPREDICTION EVALUATION COMPLETED")

    print(
        f"Scenes discovered: {len(prediction_files)}"
    )

    print(
        f"Scenes evaluated: {len(results)}"
    )

    print(
        f"Valid scenes: {report['valid_scenes']}"
    )

    print(
        f"Scenes requiring review: {report['scenes_requiring_review']}"
    )

    print(
        f"Failed scenes: {len(failures)}"
    )

    print(
        f"JSON report: {json_path}"
    )

    print(
        f"CSV report: {csv_path}"
    )


if __name__ == "__main__":
    main()
