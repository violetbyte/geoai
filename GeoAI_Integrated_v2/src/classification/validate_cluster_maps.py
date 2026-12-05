
from pathlib import Path
import json

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT / "data" / "processed" / "normalized_features"
)

CLUSTER_DIR = (
    PROJECT_ROOT / "outputs" / "classification" / "cluster_maps"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
)

N_CLUSTERS = 6


def validate_cluster_map(cluster_path):

    result = {
        "status": "PASS",
        "checks": {},
        "cluster_counts": {}
    }

    source_path = FEATURE_DIR / cluster_path.name.replace(
        "_clusters.tif", ".tif"
    )

    if not source_path.exists():
        raise FileNotFoundError(
            f"Source feature raster missing: {source_path}"
        )

    with rasterio.open(cluster_path) as cluster, \
            rasterio.open(source_path) as source:

        result["checks"]["dimensions"] = (
            cluster.width == source.width
            and cluster.height == source.height
        )

        result["checks"]["georeferencing"] = (
            cluster.crs == source.crs
            and cluster.transform == source.transform
        )

        result["checks"]["single_band"] = cluster.count == 1

        result["checks"]["data_type"] = (
            cluster.dtypes[0] == "uint8"
        )

        result["checks"]["nodata_defined"] = (
            cluster.nodata == 0
        )

        cluster_data = cluster.read(1)
        source_data = source.read()

        source_valid = np.all(
            np.isfinite(source_data), axis=0
        )

        if source.nodata is not None:
            source_valid &= np.all(
                source_data != source.nodata, axis=0
            )

        cluster_valid = cluster_data != 0

        result["checks"]["valid_pixel_mask"] = np.array_equal(
            source_valid, cluster_valid
        )

        valid_values = cluster_data[source_valid]

        if valid_values.size == 0:
            raise ValueError("No valid classified pixels found.")

        allowed_ids = np.arange(1, N_CLUSTERS + 1)

        observed_ids = np.unique(valid_values)

        result["checks"]["valid_cluster_ids"] = bool(
            np.all(np.isin(observed_ids, allowed_ids))
        )

        for cluster_id in allowed_ids:
            count = int(np.count_nonzero(
                valid_values == cluster_id
            ))

            result["cluster_counts"][str(cluster_id)] = count

        result["valid_pixels"] = int(valid_values.size)

        result["observed_cluster_ids"] = (
            observed_ids.astype(int).tolist()
        )

    if not all(result["checks"].values()):
        result["status"] = "FAIL"

    return result


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(CLUSTER_DIR.glob("*_clusters.tif"))

    report = {
        "total_maps": len(files),
        "successful_maps": 0,
        "failed_maps": 0,
        "results": {}
    }

    for path in files:

        try:
            result = validate_cluster_map(path)

            report["results"][path.stem] = result

            if result["status"] == "PASS":
                report["successful_maps"] += 1
            else:
                report["failed_maps"] += 1

            print(f"{path.name}: {result['status']}")

        except Exception as error:

            report["failed_maps"] += 1

            report["results"][path.stem] = {
                "status": "ERROR",
                "error": str(error)
            }

            print(f"{path.name}: ERROR - {error}")

    report_path = (
        OUTPUT_DIR / "cluster_map_validation_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nCLUSTER MAP VALIDATION COMPLETED")
    print(f"Total maps: {report['total_maps']}")
    print(f"Successful: {report['successful_maps']}")
    print(f"Failed: {report['failed_maps']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
