
from pathlib import Path
import json
import csv
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASSIFICATION_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
)

CHARACTERISTICS_PATH = (
    CLASSIFICATION_DIR / "cluster_characteristics_report.json"
)

SPATIAL_PATH = (
    CLASSIFICATION_DIR / "spatial_coherence_report.json"
)

TEMPORAL_PATH = (
    CLASSIFICATION_DIR / "temporal_consistency_report.json"
)

OUTPUT_DIR = (
    CLASSIFICATION_DIR / "interpretation"
)

OUTPUT_JSON = (
    OUTPUT_DIR / "cluster_interpretation_report.json"
)

OUTPUT_CSV = (
    OUTPUT_DIR / "cluster_interpretation_summary.csv"
)


# These are provisional spectral interpretation thresholds.
# They are not ground-truth class definitions.

WATER_NDWI_THRESHOLD = 0.20
WATER_NDVI_MAXIMUM = 0.10

STRONG_VEGETATION_NDVI = 0.60
MODERATE_VEGETATION_NDVI = 0.40
SPARSE_VEGETATION_NDVI = 0.20

ANOMALOUS_BAND_MAXIMUM = 1.0
ANOMALOUS_BAND_COUNT = 2


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def calculate_spatial_statistics(spatial_report, cluster_ids):

    collected = {
        str(cluster_id): []
        for cluster_id in cluster_ids
    }

    for scene_name, scene_data in spatial_report.get(
        "results", {}
    ).items():

        if scene_data.get("status") != "success":
            continue

        for cluster_id, metrics in scene_data.get(
            "clusters", {}
        ).items():

            if cluster_id not in collected:
                continue

            collected[cluster_id].append({
                "scene": scene_name,
                "connected_components": metrics.get(
                    "connected_components"
                ),
                "largest_component_percentage": metrics.get(
                    "largest_component_percentage"
                ),
                "isolated_pixel_percentage": metrics.get(
                    "isolated_pixel_percentage"
                ),
            })

    output = {}

    for cluster_id, observations in collected.items():

        largest_values = [
            item["largest_component_percentage"]
            for item in observations
            if item["largest_component_percentage"] is not None
        ]

        isolated_values = [
            item["isolated_pixel_percentage"]
            for item in observations
            if item["isolated_pixel_percentage"] is not None
        ]

        component_values = [
            item["connected_components"]
            for item in observations
            if item["connected_components"] is not None
        ]

        output[cluster_id] = {
            "scenes_assessed": len(observations),

            "mean_largest_component_percentage": (
                round(float(np.mean(largest_values)), 6)
                if largest_values else None
            ),

            "mean_isolated_pixel_percentage": (
                round(float(np.mean(isolated_values)), 6)
                if isolated_values else None
            ),

            "mean_connected_components": (
                round(float(np.mean(component_values)), 3)
                if component_values else None
            ),

            "scene_observations": observations,
        }

    return output


def calculate_temporal_statistics(temporal_report, cluster_ids):

    collected = {
        str(cluster_id): []
        for cluster_id in cluster_ids
    }

    pair_results = {}

    for pair_name, pair_data in temporal_report.get(
        "results", {}
    ).items():

        if pair_data.get("status") != "success":
            continue

        pair_results[pair_name] = {
            "earlier_date": pair_data.get("earlier_date"),
            "later_date": pair_data.get("later_date"),
            "stable_percentage": pair_data.get(
                "stable_percentage"
            ),
            "changed_percentage": pair_data.get(
                "changed_percentage"
            ),
        }

        for cluster_id, metrics in pair_data.get(
            "per_cluster_retention", {}
        ).items():

            if cluster_id not in collected:
                continue

            collected[cluster_id].append({
                "pair": pair_name,
                "earlier_pixels": metrics.get(
                    "earlier_pixels"
                ),
                "retained_pixels": metrics.get(
                    "retained_pixels"
                ),
                "changed_pixels": metrics.get(
                    "changed_pixels"
                ),
                "retention_percentage": metrics.get(
                    "retention_percentage"
                ),
            })

    output = {}

    for cluster_id, observations in collected.items():

        retention_values = [
            item["retention_percentage"]
            for item in observations
            if item["retention_percentage"] is not None
        ]

        output[cluster_id] = {
            "pairs_assessed": len(observations),

            "mean_retention_percentage": (
                round(float(np.mean(retention_values)), 6)
                if retention_values else None
            ),

            "minimum_retention_percentage": (
                round(float(np.min(retention_values)), 6)
                if retention_values else None
            ),

            "maximum_retention_percentage": (
                round(float(np.max(retention_values)), 6)
                if retention_values else None
            ),

            "pair_observations": observations,
        }

    return output, pair_results


def count_anomalous_reflectance_bands(features):

    spectral_bands = [
        "B02",
        "B03",
        "B04",
        "B08",
    ]

    count = 0
    anomalous_bands = []

    for band in spectral_bands:

        maximum = features.get(band, {}).get("maximum")

        if maximum is not None and maximum > ANOMALOUS_BAND_MAXIMUM:
            count += 1
            anomalous_bands.append(band)

    return count, anomalous_bands


def interpret_cluster(cluster_id, statistics,
                      spatial_metrics, temporal_metrics):

    features = statistics["features"]

    ndvi = features["NDVI"]["mean"]
    ndwi = features["NDWI"]["mean"]

    percentage = statistics.get(
        "percentage_of_all_valid_pixels"
    )

    anomalous_count, anomalous_bands = (
        count_anomalous_reflectance_bands(features)
    )

    evidence = []
    limitations = []

    # Spectral candidate interpretation

    if (
        ndwi >= WATER_NDWI_THRESHOLD
        and ndvi <= WATER_NDVI_MAXIMUM
    ):

        candidate = "water_candidate"

        evidence.append(
            "Positive mean NDWI and low mean NDVI"
        )

        limitations.append(
            "NDWI alone cannot confirm water; "
            "wet soil and mixed pixels may produce similar responses"
        )

    elif ndvi >= STRONG_VEGETATION_NDVI:

        candidate = "strong_vegetation_candidate"

        evidence.append(
            "High mean NDVI"
        )

        limitations.append(
            "High NDVI does not establish vegetation type, "
            "species or ecological condition"
        )

    elif ndvi >= MODERATE_VEGETATION_NDVI:

        candidate = "moderate_vegetation_candidate"

        evidence.append(
            "Moderately high mean NDVI"
        )

        limitations.append(
            "Could include mixed vegetation and other surfaces"
        )

    elif ndvi >= SPARSE_VEGETATION_NDVI:

        candidate = "sparse_vegetation_or_mixed_surface"

        evidence.append(
            "Positive but relatively low mean NDVI"
        )

        limitations.append(
            "Mixed pixels and non-vegetated surfaces may contribute"
        )

    else:

        candidate = "non_vegetated_or_mixed_surface"

        evidence.append(
            "Low mean NDVI"
        )

        limitations.append(
            "Available features cannot reliably distinguish "
            "built-up, bare soil, shadow and other surfaces"
        )

    # Spectral anomaly flag

    anomaly_flag = (
        anomalous_count >= ANOMALOUS_BAND_COUNT
    )

    if anomaly_flag:

        evidence.append(
            "Multiple spectral bands have maximum reflectance "
            "above the configured anomaly screening threshold"
        )

        limitations.append(
            "Extreme values require source-data investigation; "
            "they are not automatically errors"
        )

        candidate = "anomalous_or_mixed_spectral_group"

    # Spatial evidence

    largest_component = spatial_metrics.get(
        "mean_largest_component_percentage"
    )

    isolated_percentage = spatial_metrics.get(
        "mean_isolated_pixel_percentage"
    )

    if largest_component is not None:
        evidence.append(
            "Mean largest connected component: "
            f"{largest_component}%"
        )

    if isolated_percentage is not None:
        evidence.append(
            "Mean isolated-pixel percentage: "
            f"{isolated_percentage}%"
        )

    if spatial_metrics["scenes_assessed"] == 0:
        limitations.append(
            "No usable spatial coherence observations"
        )

    # Temporal evidence

    retention = temporal_metrics.get(
        "mean_retention_percentage"
    )

    if retention is not None:

        evidence.append(
            "Mean temporal cluster retention: "
            f"{retention}%"
        )

        limitations.append(
            "Cluster retention measures spectral-group persistence, "
            "not confirmed land-cover stability"
        )

    else:

        limitations.append(
            "No usable temporal retention observations"
        )

    limitations.append(
        "No ground-truth reference labels are available"
    )

    limitations.append(
        "No dedicated cloud, shadow and atmospheric correction "
        "assessment is included in this interpretation"
    )

    return {
        "cluster_id": int(cluster_id),

        "candidate_interpretation": candidate,

        "mean_ndvi": round(float(ndvi), 6),

        "mean_ndwi": round(float(ndwi), 6),

        "percentage_of_valid_pixels": percentage,

        "spectral_anomaly_flag": anomaly_flag,

        "anomalous_reflectance_band_count": anomalous_count,

        "anomalous_reflectance_bands": anomalous_bands,

        "spatial_evidence": spatial_metrics,

        "temporal_evidence": temporal_metrics,

        "supporting_evidence": evidence,

        "limitations": limitations,

        "interpretation_status": "provisional_unvalidated",
    }


def main():

    characteristics = load_json(CHARACTERISTICS_PATH)
    spatial_report = load_json(SPATIAL_PATH)
    temporal_report = load_json(TEMPORAL_PATH)

    overall_statistics = characteristics.get(
        "overall_cluster_statistics", {}
    )

    if not overall_statistics:
        raise ValueError(
            "No overall cluster statistics found"
        )

    cluster_ids = sorted(
        overall_statistics.keys(),
        key=int
    )

    spatial_statistics = calculate_spatial_statistics(
        spatial_report,
        cluster_ids
    )

    temporal_statistics, pair_results = (
        calculate_temporal_statistics(
            temporal_report,
            cluster_ids
        )
    )

    interpretations = {}

    for cluster_id in cluster_ids:

        statistics = overall_statistics[cluster_id]

        interpretation = interpret_cluster(
            cluster_id,
            statistics,
            spatial_statistics[cluster_id],
            temporal_statistics[cluster_id],
        )

        interpretations[cluster_id] = interpretation

    report = {

        "algorithm": characteristics.get("algorithm"),

        "number_of_clusters": len(cluster_ids),

        "total_scenes": characteristics.get("total_scenes"),

        "successful_characteristic_scenes": (
            characteristics.get("successful_scenes")
        ),

        "spatial_scenes_assessed": (
            spatial_report.get("successful_scenes")
        ),

        "temporal_pairs_assessed": (
            temporal_report.get("successful_pairs")
        ),

        "interpretation_method": (
            "Spectral heuristics combined with spatial and "
            "temporal evidence"
        ),

        "interpretation_status": "provisional_unvalidated",

        "clusters": interpretations,

        "temporal_pair_summary": pair_results,

        "global_limitations": [
            "No ground-truth land-cover labels",
            "No supervised classification accuracy assessment",
            "Spectral clusters are not guaranteed to represent "
            "unique land-cover classes",
            "Spatial fragmentation metrics describe cluster geometry, "
            "not confirmed habitat fragmentation",
            "Temporal cluster transitions do not prove physical "
            "land-cover conversion",
            "Cloud, shadow and atmospheric effects may influence "
            "spectral observations",
        ],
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

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "cluster_id",
            "candidate_interpretation",
            "mean_ndvi",
            "mean_ndwi",
            "percentage_of_valid_pixels",
            "spectral_anomaly_flag",
            "mean_largest_component_percentage",
            "mean_isolated_pixel_percentage",
            "mean_temporal_retention_percentage",
            "interpretation_status",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for cluster_id, item in interpretations.items():

            spatial = item["spatial_evidence"]
            temporal = item["temporal_evidence"]

            writer.writerow({

                "cluster_id": cluster_id,

                "candidate_interpretation": (
                    item["candidate_interpretation"]
                ),

                "mean_ndvi": item["mean_ndvi"],

                "mean_ndwi": item["mean_ndwi"],

                "percentage_of_valid_pixels": (
                    item["percentage_of_valid_pixels"]
                ),

                "spectral_anomaly_flag": (
                    item["spectral_anomaly_flag"]
                ),

                "mean_largest_component_percentage": (
                    spatial["mean_largest_component_percentage"]
                ),

                "mean_isolated_pixel_percentage": (
                    spatial["mean_isolated_pixel_percentage"]
                ),

                "mean_temporal_retention_percentage": (
                    temporal["mean_retention_percentage"]
                ),

                "interpretation_status": (
                    item["interpretation_status"]
                ),
            })

    print("\nCLUSTER INTERPRETATION COMPLETED")

    print(f"Clusters interpreted: {len(interpretations)}")

    print(
        f"Spatial scenes assessed: "
        f"{report['spatial_scenes_assessed']}"
    )

    print(
        f"Temporal pairs assessed: "
        f"{report['temporal_pairs_assessed']}"
    )

    print(f"JSON report: {OUTPUT_JSON}")
    print(f"CSV report: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
