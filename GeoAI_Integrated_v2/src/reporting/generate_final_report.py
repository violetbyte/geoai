
from pathlib import Path
from datetime import datetime
import json


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

OUTPUT_JSON = OUTPUT_DIR / "final_environmental_report.json"
OUTPUT_TEXT = OUTPUT_DIR / "final_environmental_report.txt"


# ---------------------------------------------------------
# SOURCE REPORTS
# ---------------------------------------------------------

REPORT_PATHS = {
    "k4_validation": (
        PROJECT_ROOT / "outputs/classification/final_k4/"
        "k4_final_validation_report.json"
    ),

    "k4_characteristics": (
        PROJECT_ROOT / "outputs/classification/experiments/k4/"
        "k4_cluster_characteristics.json"
    ),

    "k4_spatial": (
        PROJECT_ROOT / "outputs/classification/experiments/k4/"
        "k4_spatial_coherence_report.json"
    ),

    "k4_temporal": (
        PROJECT_ROOT / "outputs/classification/experiments/k4/"
        "k4_temporal_consistency_report.json"
    ),

    "k4_prediction": (
        PROJECT_ROOT / "outputs/predictions_k4/"
        "k4_prediction_report.json"
    ),

    "vegetation": (
        PROJECT_ROOT / "outputs/vegetation_analysis/"
        "vegetation_analysis_report.json"
    ),

    "water": (
        PROJECT_ROOT / "outputs/water_analysis/"
        "water_analysis_report.json"
    ),

    "change_detection": (
        PROJECT_ROOT / "outputs/change_detection/"
        "change_detection_report.json"
    ),

    "change_area": (
        PROJECT_ROOT / "outputs/change_detection/"
        "change_area_report.json"
    ),

    "habitat": (
        PROJECT_ROOT / "outputs/habitat_analysis/"
        "habitat_analysis_report.json"
    ),
}


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_all_reports(report_paths=None):

    active_paths = (
        REPORT_PATHS
        if report_paths is None
        else {
            **REPORT_PATHS,
            **{
                name: Path(path)
                for name, path in report_paths.items()
            }
        }
    )

    reports = {}
    source_status = {}

    for name, path in active_paths.items():

        path = Path(path)

        if not path.exists():

            reports[name] = None

            source_status[name] = {
                "status": "UNAVAILABLE",
                "path": str(path),
            }

            continue

        try:

            reports[name] = load_json(path)

            source_status[name] = {
                "status": "LOADED",
                "path": str(path),
            }

        except Exception as exc:

            reports[name] = None

            source_status[name] = {
                "status": "INVALID",
                "path": str(path),
                "error": str(exc),
            }

    return reports, source_status


def scene_name(value):
    """
    Convert names such as scene_001_features into scene_001.
    """

    if not isinstance(value, str):
        return ""

    suffix = "_features"

    if value.endswith(suffix):
        return value[:-len(suffix)]

    return value


def pair_name(earlier, later):

    return f"{earlier}_to_{later}"


def get_scene_dictionary(report, field="results"):

    if not report:
        return {}

    value = report.get(field, {})

    return value if isinstance(value, dict) else {}


def get_pair_dictionary(report):

    if not report:
        return {}

    results = report.get("results", [])

    if isinstance(results, dict):
        return results

    output = {}

    if not isinstance(results, list):
        return output

    for item in results:

        if not isinstance(item, dict):
            continue

        # Change-area reports provide the pair directly.
        pair = item.get("pair")

        if pair:
            output[pair] = item
            continue

        # Other temporal reports provide scene identifiers.
        earlier = item.get("earlier_scene")
        later = item.get("later_scene")

        if earlier and later:

            output[pair_name(earlier, later)] = item

    return output


# ---------------------------------------------------------
# CLASSIFICATION
# ---------------------------------------------------------

def build_classification_section(reports):

    validation = reports.get("k4_validation")
    characteristics = reports.get("k4_characteristics")
    spatial = reports.get("k4_spatial")
    temporal = reports.get("k4_temporal")

    if not validation:

        return {
            "status": "UNAVAILABLE",
        }

    cluster_statistics = {}

    if characteristics:

        cluster_statistics = characteristics.get(
            "overall_cluster_statistics", {}
        )

    return {

        "status": validation.get(
            "overall_status",
            "UNKNOWN"
        ),

        "model": {

            "path": validation.get("model_path"),

            "cluster_count": (
                characteristics.get("number_of_clusters")
                if characteristics else None
            ),

            "total_scenes": validation.get(
                "scenes_discovered"
            ),

            "successful_scenes": validation.get(
                "scenes_successful"
            ),

            "failed_scenes": validation.get(
                "scenes_failed"
            ),

            "model_checks": validation.get(
                "model_checks", {}
            ),
        },

        "cluster_statistics": cluster_statistics,

        "interpretation": {

            "1": "Strong vegetation candidate",

            "2": (
                "Water candidate; spectral variability is high"
            ),

            "3": (
                "Moderate vegetation or mixed spectral group"
            ),

            "4": (
                "Non-vegetated or mixed spectral group"
            ),
        },

        "interpretation_status": "PROVISIONAL_UNVALIDATED",

        "spatial_assessment": {

            "successful_scenes": (
                spatial.get("successful_scenes")
                if spatial else None
            ),

            "failed_scenes": (
                spatial.get("failed_scenes")
                if spatial else None
            ),

            "results": (
                spatial.get("results", {})
                if spatial else {}
            ),

            "limitations": (
                spatial.get("limitations", [])
                if spatial else []
            ),
        },

        "temporal_assessment": {

            "successful_pairs": (
                temporal.get("successful_pairs")
                if temporal else None
            ),

            "failed_pairs": (
                temporal.get("failed_pairs")
                if temporal else None
            ),

            "results": (
                temporal.get("results", {})
                if temporal else {}
            ),

            "limitations": (
                temporal.get("limitations", [])
                if temporal else []
            ),
        },

        "interpretation_note": (
            characteristics.get("interpretation_note")
            if characteristics else None
        ),
    }


# ---------------------------------------------------------
# K4 PREDICTION SUMMARY
# ---------------------------------------------------------

def get_prediction_scene_items(report):

    scene_items = report.get("scenes")

    if not isinstance(scene_items, list):
        scene_items = report.get("results", [])

    if not isinstance(scene_items, list):
        return []

    return [
        item
        for item in scene_items
        if isinstance(item, dict)
    ]


def has_prediction_scene_results(report):

    return any(
        isinstance(report.get(field), list)
        for field in ("scenes", "results")
    )


def get_prediction_scene_status_counts(scene_items):

    scene_statuses = [
        str(item.get("status", "")).strip().upper()
        for item in scene_items
    ]

    counts = {
        "successful": 0,
        "failed": 0,
        "partial": 0,
        "unknown": 0,
    }

    for status in scene_statuses:
        if status in {"SUCCESS", "PASS", "COMPLETED"}:
            counts["successful"] += 1
        elif status in {"FAILED", "FAIL", "ERROR"}:
            counts["failed"] += 1
        elif status == "PARTIAL":
            counts["partial"] += 1
        else:
            counts["unknown"] += 1

    return counts


def get_status_from_prediction_counts(status_counts):

    successful = status_counts["successful"]
    failed = status_counts["failed"]
    partial = status_counts["partial"]
    unknown = status_counts["unknown"]

    if successful and (failed or partial or unknown):
        return "PARTIAL"

    if failed and (partial or unknown):
        return "PARTIAL"

    if partial:
        return "PARTIAL"

    if failed:
        return "FAIL"

    if successful:
        return "PASS"

    return "UNKNOWN"


def get_prediction_status(report, status_counts, scene_results_available):

    if scene_results_available:
        return get_status_from_prediction_counts(status_counts)

    count_fields = (
        "scenes_successful",
        "scenes_failed",
        "scenes_unknown",
    )
    top_level_counts = {}
    counts_available = False

    for field in count_fields:
        value = report.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            top_level_counts[field] = value
            counts_available = True
        else:
            top_level_counts[field] = 0

    if counts_available:
        count_status = get_status_from_prediction_counts({
            "successful": top_level_counts["scenes_successful"],
            "failed": top_level_counts["scenes_failed"],
            "partial": 0,
            "unknown": top_level_counts["scenes_unknown"],
        })
        if count_status != "UNKNOWN":
            return count_status

    for status in (
        report.get("overall_status"),
        report.get("status"),
    ):
        if isinstance(status, str):
            normalized_status = status.strip().upper()
            if normalized_status in {"PASS", "SUCCESS"}:
                return "PASS"
            if normalized_status in {"FAIL", "FAILED", "ERROR"}:
                return "FAIL"
            if normalized_status == "PARTIAL":
                return "PARTIAL"

    return "UNKNOWN"


def build_prediction_section(report):

    if not report:

        return {
            "status": "UNAVAILABLE",
            "scenes": {},
        }

    scene_results = {}

    scene_items = get_prediction_scene_items(report)
    scene_results_available = has_prediction_scene_results(report)
    scene_status_counts = get_prediction_scene_status_counts(
        scene_items
    )

    for item in scene_items:

        scene_identifier = item.get("scene") or Path(
            item.get("input", "")
        ).stem
        name = scene_name(scene_identifier)

        if not name:
            continue

        scene_results[name] = {

            "status": item.get("status"),

            "output": item.get("output"),

            "total_pixels": item.get("total_pixels"),

            "valid_pixels": item.get("valid_pixels"),

            "invalid_pixels": item.get("invalid_pixels"),

            "cluster_pixel_counts": item.get(
                "cluster_pixel_counts", {}
            ),
        }

    return {

        "status": get_prediction_status(
            report,
            scene_status_counts,
            scene_results_available,
        ),

        "model": report.get("model"),

        "model_type": report.get("model_type"),

        "number_of_clusters": report.get(
            "number_of_clusters"
        ),

        "normalization_method": report.get(
            "normalization_method"
        ),

        "normalization_report": report.get(
            "normalization_report"
        ),

        "feature_order": report.get(
            "feature_order", []
        ),

        "scenes_discovered": (
            len(scene_items)
            if scene_results_available
            else report.get(
                "scenes_discovered",
                report.get("scene_count", 0),
            )
        ),

        "scenes_successful": (
            scene_status_counts["successful"]
            if scene_results_available
            else report.get("scenes_successful", 0)
        ),

        "scenes_failed": (
            scene_status_counts["failed"]
            if scene_results_available
            else report.get("scenes_failed", 0)
        ),

        "scenes_unknown": (
            scene_status_counts["unknown"]
            if scene_results_available
            else report.get("scenes_unknown", 0)
        ),

        "scene_results": scene_results,

        "interpretation": (
            "Predicted IDs 1-4 represent unsupervised spectral "
            "groups. They are not validated land-cover labels."
        ),
    }


# ---------------------------------------------------------
# PER-SCENE ENVIRONMENTAL SUMMARY
# ---------------------------------------------------------

def build_scene_summaries(reports):

    validation = reports.get("k4_validation")
    characteristics = reports.get("k4_characteristics")
    vegetation = reports.get("vegetation")
    water = reports.get("water")
    spatial = reports.get("k4_spatial")
    prediction = reports.get("k4_prediction")
    habitat = reports.get("habitat")

    scenes = {}

    # K4 validation
    if validation:

        for item in validation.get("scene_results", []):

            name = scene_name(item.get("scene", ""))

            if not name:
                continue

            scenes.setdefault(name, {})

            scenes[name]["classification_validation"] = {

                "status": item.get("status"),

                "valid_pixels": item.get("valid_pixels"),

                "invalid_pixels": item.get("invalid_pixels"),

                "unexpected_values": item.get(
                    "unexpected_values"
                ),

                "cluster_counts": item.get(
                    "cluster_counts", {}
                ),
            }

    # K4 predictions
    if prediction:

        for item in get_prediction_scene_items(prediction):

            scene_identifier = item.get("scene") or Path(
                item.get("input", "")
            ).stem

            name = scene_name(scene_identifier)

            if not name:
                continue

            scenes.setdefault(name, {})

            scenes[name]["prediction"] = {

                "status": item.get("status"),

                "output": item.get("output"),

                "total_pixels": item.get("total_pixels"),

                "valid_pixels": item.get("valid_pixels"),

                "invalid_pixels": item.get("invalid_pixels"),

                "cluster_pixel_counts": item.get(
                    "cluster_pixel_counts", {}
                ),
            }

    # Vegetation
    for name, item in get_scene_dictionary(
        vegetation
    ).items():

        scenes.setdefault(name, {})

        scenes[name]["vegetation"] = {

            "valid_pixels": item.get("valid_pixels"),

            "mean_ndvi": item.get("mean_ndvi"),

            "median_ndvi": item.get("median_ndvi"),

            "vegetation_coverage_percent": (
                item.get("vegetation_coverage_percent")
            ),

            "classes": item.get("classes", {}),
        }

    # Water
    for name, item in get_scene_dictionary(
        water
    ).items():

        scenes.setdefault(name, {})

        scenes[name]["water"] = {

            "mean_ndwi": item.get("mean_ndwi"),

            "water_candidate_pixels": (
                item.get("water_candidate_pixels")
            ),

            "water_candidate_percentage": (
                item.get("water_candidate_percentage")
            ),
        }

    # Single-scene habitat indicators
    if habitat:

        for item in habitat.get("single_scene_results", []):

            if not isinstance(item, dict):
                continue

            name = scene_name(item.get("scene", ""))

            if not name:
                continue

            scenes.setdefault(name, {})

            scenes[name]["habitat_single_scene"] = {
                "date": item.get("date"),
                **item.get("habitat_metrics", {})
            }

    # K4 cluster distribution
    if characteristics:

        for name, clusters in characteristics.get(
            "scene_results", {}
        ).items():

            scenes.setdefault(name, {})

            scenes[name]["cluster_distribution"] = clusters

    # Spatial coherence
    if spatial:

        for name, item in get_scene_dictionary(
            spatial
        ).items():

            scenes.setdefault(name, {})

            scenes[name]["spatial_coherence"] = item

    return dict(sorted(scenes.items()))


# ---------------------------------------------------------
# TEMPORAL ENVIRONMENTAL SUMMARY
# ---------------------------------------------------------

def build_temporal_summaries(reports):

    change_detection = get_pair_dictionary(
        reports.get("change_detection")
    )

    change_area = get_pair_dictionary(
        reports.get("change_area")
    )

    habitat = get_pair_dictionary(
        reports.get("habitat")
    )

    k4_temporal_report = reports.get("k4_temporal")

    k4_temporal = (
        k4_temporal_report.get("results", {})
        if k4_temporal_report else {}
    )

    all_pairs = set(change_detection)

    all_pairs.update(change_area)
    all_pairs.update(habitat)
    all_pairs.update(k4_temporal)

    results = {}

    for pair in sorted(all_pairs):

        results[pair] = {

            "spectral_index_change": (
                change_detection.get(pair)
            ),

            "change_area": (
                change_area.get(pair)
            ),

            "habitat_indicators": (
                habitat.get(pair)
            ),

            "k4_cluster_consistency": (
                k4_temporal.get(pair)
            ),
        }

    return results


# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------

def generate_report(report_paths=None, pipeline_metadata=None):
    """
    Generate the consolidated environmental report.

    report_paths:
        Optional dictionary mapping source report names
        to custom JSON file paths.

    pipeline_metadata:
        Optional dictionary containing pipeline execution
        status, run identifier and other execution details.

    Existing standalone behavior is preserved when omitted.
    """

    reports, source_status = load_all_reports(
        report_paths=report_paths
    )

    classification = build_classification_section(
        reports
    )

    prediction = build_prediction_section(
        reports.get("k4_prediction")
    )

    scenes = build_scene_summaries(reports)

    temporal = build_temporal_summaries(
        reports
    )

    report = {

        "report_title": (
            "Sentinel-2 Environmental Monitoring Report"
        ),

        "generated_at": datetime.now().astimezone().isoformat(),

        "pipeline": (
            pipeline_metadata
            if pipeline_metadata is not None
            else {"status": "NOT_PROVIDED"}
        ),

        "project": {

            "satellite": "Sentinel-2",

            "input_bands": [
                "B02",
                "B03",
                "B04",
                "B08"
            ],

            "indices": [
                "NDVI",
                "NDWI"
            ],

            "classification_method": (
                "Unsupervised MiniBatchKMeans"
            ),

            "classification_clusters": 4,

            "prediction_method": (
                "Final K4 MiniBatchKMeans model"
            ),
        },

        "source_report_status": source_status,

        "classification": classification,

        "prediction": prediction,

        "scene_summaries": scenes,

        "temporal_analysis": {

            "comparison_pair_count": len(temporal),

            "pairs": temporal,
        },

        "environmental_limitations": [

            "No ground-truth labels are currently available.",

            "K4 clusters are spectral groups, not validated land-cover classes.",

            "Prediction outputs represent unsupervised spectral group assignments.",

            "NDWI-positive pixels are water candidates, not confirmed water.",

            "NDVI threshold categories are provisional vegetation indicators.",

            "Habitat metrics are structural proxies, not ecological ground truth.",

            "Spectral cluster transitions do not prove physical land-cover conversion.",

            "Seasonality and acquisition conditions can influence temporal comparisons.",

            "Cloud, shadow and haze screening is not currently implemented.",

            "Reflectance anomalies require further investigation.",
        ],

        "overall_interpretation": (
            "This report combines spectral classification, K4 "
            "prediction and environmental indicator analyses. "
            "Results should be treated as preliminary monitoring "
            "evidence rather than validated environmental or "
            "ecological conclusions."
        ),
    }

    return report


# ---------------------------------------------------------
# TEXT SUMMARY
# ---------------------------------------------------------

def generate_text_summary(report):

    lines = []

    lines.append(report["report_title"])

    lines.append(
        "=" * len(report["report_title"])
    )

    lines.append("")

    lines.append(
        f"Generated: {report['generated_at']}"
    )

    # Pipeline
    pipeline = report.get("pipeline", {})

    lines.append("")
    lines.append("PIPELINE")
    lines.append("-" * 40)

    lines.append(
        f"Pipeline status: {pipeline.get('status', 'NOT_PROVIDED')}"
    )

    if pipeline.get("run_id") is not None:

        lines.append(
            f"Run ID: {pipeline.get('run_id')}"
        )

    # Classification
    classification = report["classification"]

    lines.append("")
    lines.append("CLASSIFICATION")
    lines.append("-" * 40)

    model = classification.get("model", {})

    lines.append(
        f"Model: {model.get('path')}"
    )

    lines.append(
        f"Validation status: "
        f"{classification.get('status')}"
    )

    lines.append(
        f"Scenes successful: "
        f"{model.get('successful_scenes')}"
    )

    lines.append(
        f"Scenes failed: "
        f"{model.get('failed_scenes')}"
    )

    lines.append(
        f"Clusters: "
        f"{model.get('cluster_count')}"
    )

    # Prediction summary
    prediction = report["prediction"]

    lines.append("")
    lines.append("K4 PREDICTION")
    lines.append("-" * 40)

    lines.append(
        f"Prediction status: "
        f"{prediction.get('status')}"
    )

    lines.append(
        f"Prediction scenes successful: "
        f"{prediction.get('scenes_successful')}"
    )

    lines.append(
        f"Prediction scenes failed: "
        f"{prediction.get('scenes_failed')}"
    )

    lines.append(
        f"Prediction scenes unknown: "
        f"{prediction.get('scenes_unknown')}"
    )

    lines.append(
        f"Prediction clusters: "
        f"{prediction.get('number_of_clusters')}"
    )

    lines.append(
        f"Normalization: "
        f"{prediction.get('normalization_method')}"
    )

    # Per-scene summaries
    lines.append("")
    lines.append("SCENE SUMMARIES")
    lines.append("-" * 40)

    for name, scene in report[
        "scene_summaries"
    ].items():

        lines.append("")
        lines.append(name)

        prediction_result = scene.get(
            "prediction", {}
        )

        if prediction_result:

            lines.append(
                "  Prediction status: "
                f"{prediction_result.get('status')}"
            )

            lines.append(
                "  Prediction valid pixels: "
                f"{prediction_result.get('valid_pixels')}"
            )

            lines.append(
                "  Prediction invalid pixels: "
                f"{prediction_result.get('invalid_pixels')}"
            )

            counts = prediction_result.get(
                "cluster_pixel_counts", {}
            )

            lines.append(
                "  Predicted cluster pixel counts:"
            )

            for cluster_id in sorted(
                counts,
                key=lambda value: int(value)
            ):

                lines.append(
                    f"    Cluster {cluster_id}: "
                    f"{counts[cluster_id]}"
                )

        vegetation = scene.get(
            "vegetation", {}
        )

        if vegetation:

            lines.append(
                "  Mean NDVI: "
                f"{vegetation.get('mean_ndvi')}"
            )

            lines.append(
                "  Vegetation coverage (%): "
                f"{vegetation.get('vegetation_coverage_percent')}"
            )

        water = scene.get(
            "water", {}
        )

        if water:

            lines.append(
                "  Water candidate coverage (%): "
                f"{water.get('water_candidate_percentage')}"
            )

        habitat = scene.get(
            "habitat_single_scene", {}
        )

        if habitat:

            lines.append(
                "  Habitat vegetation candidate area (ha): "
                f"{habitat.get('vegetation_candidate_area_ha')}"
            )

            lines.append(
                "  Habitat vegetation coverage (%): "
                f"{habitat.get('vegetation_coverage_percent')}"
            )

            lines.append(
                "  Habitat patch count: "
                f"{habitat.get('patch_count')}"
            )

            lines.append(
                "  Habitat largest patch area (ha): "
                f"{habitat.get('largest_patch_area_ha')}"
            )

        validation = scene.get(
            "classification_validation", {}
        )

        if validation:

            lines.append(
                "  K4 validation: "
                f"{validation.get('status')}"
            )

    # Temporal analysis
    lines.append("")
    lines.append("TEMPORAL ANALYSIS")
    lines.append("-" * 40)

    for pair, data in report[
        "temporal_analysis"
    ]["pairs"].items():

        lines.append("")
        lines.append(pair)

        change = data.get(
            "spectral_index_change"
        )

        if change:

            lines.append(
                "  Mean NDVI change: "
                f"{change.get('mean_ndvi_change')}"
            )

            lines.append(
                "  Vegetation decrease candidate (%): "
                f"{change.get('vegetation_decrease_candidate_percent')}"
            )

        area = data.get("change_area")

        if area:

            lines.append(
                "  Vegetation decrease area (ha): "
                f"{area.get('vegetation_decrease_area_ha')}"
            )

            lines.append(
                "  Vegetation increase area (ha): "
                f"{area.get('vegetation_increase_area_ha')}"
            )

        habitat = data.get(
            "habitat_indicators"
        )

        if habitat:

            lines.append(
                "  Patch count change: "
                f"{habitat.get('change', {}).get('patch_count_change')}"
            )

        cluster = data.get(
            "k4_cluster_consistency"
        )

        if cluster:

            lines.append(
                "  K4 spectral stability (%): "
                f"{cluster.get('stable_percentage')}"
            )

    # Source status
    lines.append("")
    lines.append("SOURCE REPORT STATUS")
    lines.append("-" * 40)

    for name, item in report[
        "source_report_status"
    ].items():

        lines.append(
            f"  {name}: {item.get('status')}"
        )

    # Limitations
    lines.append("")
    lines.append("LIMITATIONS")
    lines.append("-" * 40)

    for limitation in report[
        "environmental_limitations"
    ]:

        lines.append(f"- {limitation}")

    lines.append("")
    lines.append("OVERALL INTERPRETATION")
    lines.append("-" * 40)

    lines.append(
        report["overall_interpretation"]
    )

    return "\n".join(lines)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print(
        "GENERATING FINAL ENVIRONMENTAL REPORT"
    )

    print("=" * 50)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = generate_report()

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    text_summary = generate_text_summary(
        report
    )

    with open(
        OUTPUT_TEXT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(text_summary)

    loaded = sum(
        1
        for item in report[
            "source_report_status"
        ].values()
        if item["status"] == "LOADED"
    )

    unavailable = sum(
        1
        for item in report[
            "source_report_status"
        ].values()
        if item["status"] != "LOADED"
    )

    print(
        "Source reports loaded:",
        loaded
    )

    print(
        "Source reports unavailable or invalid:",
        unavailable
    )

    print(
        "Scenes summarized:",
        len(report["scene_summaries"])
    )

    print(
        "Prediction scenes:",
        report["prediction"].get(
            "scenes_successful"
        )
    )

    print(
        "Temporal pairs summarized:",
        report["temporal_analysis"][
            "comparison_pair_count"
        ]
    )

    print("\nGenerated files:")

    print(OUTPUT_JSON)
    print(OUTPUT_TEXT)


if __name__ == "__main__":
    main()
