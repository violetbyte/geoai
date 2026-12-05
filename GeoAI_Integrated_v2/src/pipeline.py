
from pathlib import Path
from datetime import datetime
import json
import uuid

import rasterio

from src.utils.validation import validate_dataset, save_report

from src.preprocessing.align_bands import run_alignment
from src.preprocessing.create_quality_masks import (
    run_quality_mask_generation,
)

from src.indices.calculate_indices import run_index_calculation
from src.indices.apply_quality_masks import run_quality_control

from src.classification.prepare_features import run_feature_preparation

from src.prediction.predict_land_cover import (
    load_model,
    load_normalization_parameters,
    predict_scene,
)

from src.analysis.vegetation_analysis import run_vegetation_analysis
from src.analysis.water_analysis import run_water_analysis
from src.analysis.change_detection import run_change_detection
from src.analysis.calculate_change_areas import run_change_area_analysis
from src.analysis.habitat_analysis import run_habitat_analysis

from src.reporting.generate_final_report import (
    generate_report,
    generate_text_summary,
)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATE_FILE = PROJECT_ROOT / "configs" / "scene_dates.json"

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs/classification/final_k4/models/k4_final_model.joblib"
)

NORMALIZATION_PATH = (
    PROJECT_ROOT
    / "outputs/classification/normalization_report.json"
)

K4_VALIDATION_REPORT = (
    PROJECT_ROOT
    / "outputs/classification/final_k4/"
    "k4_final_validation_report.json"
)

K4_CHARACTERISTICS_REPORT = (
    PROJECT_ROOT
    / "outputs/classification/experiments/k4/"
    "k4_cluster_characteristics.json"
)

K4_SPATIAL_REPORT = (
    PROJECT_ROOT
    / "outputs/classification/experiments/k4/"
    "k4_spatial_coherence_report.json"
)

K4_TEMPORAL_REPORT = (
    PROJECT_ROOT
    / "outputs/classification/experiments/k4/"
    "k4_temporal_consistency_report.json"
)


# =========================================================
# RUN DIRECTORY
# =========================================================

def create_run_directory():
    """Create a unique directory for one pipeline execution."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_id = f"run_{timestamp}_{uuid.uuid4().hex[:6]}"

    run_dir = (
        PROJECT_ROOT / "outputs" / "runs" / run_id
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_id, run_dir


# =========================================================
# DISCOVERY UTILITIES
# =========================================================

def discover_output_scenes(directory):
    """
    Discover scene folders containing GeoTIFF files.

    Only direct child scene directories are considered.
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Processing output directory not found: {directory}"
        )

    scenes = sorted(
        path
        for path in directory.iterdir()
        if path.is_dir()
        and any(
            file.is_file()
            and file.suffix.lower() in (".tif", ".tiff")
            for file in path.iterdir()
        )
    )

    if not scenes:
        raise RuntimeError(
            f"No scene folders containing GeoTIFF files found "
            f"in {directory}"
        )

    return scenes


def discover_feature_rasters(directory):
    """
    Discover six-band feature GeoTIFFs stored directly
    inside the features directory.

    Feature files are expected to follow names such as:
        scene_001_features.tif
        scene_002_features.tif
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Feature directory not found: {directory}"
        )

    feature_rasters = []

    for path in sorted(directory.iterdir()):

        if (
            not path.is_file()
            or path.suffix.lower() not in (".tif", ".tiff")
        ):
            continue

        try:
            with rasterio.open(path) as src:

                if src.count == 6:
                    feature_rasters.append(path)

        except Exception as exc:
            raise RuntimeError(
                f"Could not inspect feature raster {path}: {exc}"
            ) from exc

    if not feature_rasters:
        raise RuntimeError(
            f"No valid six-band feature rasters found in {directory}"
        )

    return feature_rasters


# =========================================================
# DATE CONFIGURATION
# =========================================================

def load_acquisition_dates():
    """Load acquisition dates from the project configuration."""

    if not DATE_FILE.exists():

        print(
            "WARNING: Scene date configuration not found. "
            "Temporal analyses will have no dated scenes."
        )

        return {}

    with open(
        DATE_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        dates = json.load(file)

    if not isinstance(dates, dict):
        raise ValueError(
            "Scene date configuration must contain a JSON object."
        )

    return dates


# =========================================================
# REPORT UTILITIES
# =========================================================

def write_json(data, output_path):
    """Write a JSON report."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )

    return output_path


def verify_stage_report(report, stage_name):
    """Stop execution when a processing stage reports failures."""

    if not isinstance(report, dict):
        raise RuntimeError(
            f"{stage_name} returned an invalid report."
        )

    failed = report.get("failed_scenes", 0)

    if isinstance(failed, list):
        failed = len(failed)

    if failed:
        raise RuntimeError(
            f"{stage_name} failed for {failed} scenes. "
            "Check the corresponding stage report."
        )

    successful = report.get("successful_scenes")

    if isinstance(successful, list) and not successful:
        raise RuntimeError(
            f"{stage_name} did not successfully process any scenes."
        )

    if isinstance(successful, int) and successful == 0:
        raise RuntimeError(
            f"{stage_name} did not successfully process any scenes."
        )

    return report


def normalize_analysis_status(result, stage_name):
    """
    Convert analysis result statuses into pipeline stage statuses.

    PASS    -> COMPLETED
    PARTIAL -> PARTIAL
    FAIL    -> FAILED
    """

    if not isinstance(result, dict):
        raise RuntimeError(
            f"{stage_name} returned an invalid result."
        )

    status = result.get("status")

    status_mapping = {
        "PASS": "COMPLETED",
        "PARTIAL": "PARTIAL",
        "FAIL": "FAILED",
    }

    if status not in status_mapping:
        raise RuntimeError(
            f"{stage_name} returned an unknown status: {status}"
        )

    return status_mapping[status]


# =========================================================
# MAIN PIPELINE
# =========================================================

def execute_pipeline(raw_dir=None, acquisition_dates=None):
    """
    Execute the Sentinel-2 environmental monitoring pipeline.

    Processing stages:

    1. Raw input validation
    2. Band alignment
    3. Quality-mask generation
    4. Spectral-index calculation
    5. Index quality control
    6. Feature preparation
    7. Existing K4 prediction
    8. Vegetation and water analysis
    9. Temporal change detection
    10. Change-area and habitat analysis
    11. Consolidated environmental reporting

    Existing model files and baseline reports are preserved.
    All new processing outputs are stored in a unique run folder.
    """

    raw_dir = Path(raw_dir or DEFAULT_RAW_DIR)

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw input directory not found: {raw_dir}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Existing K4 model not found: {MODEL_PATH}"
        )

    if not NORMALIZATION_PATH.exists():
        raise FileNotFoundError(
            f"Saved normalization parameters not found: "
            f"{NORMALIZATION_PATH}"
        )

    run_id, run_dir = create_run_directory()

    print("\n" + "=" * 65)
    print("SENTINEL-2 ENVIRONMENTAL MONITORING PIPELINE")
    print("=" * 65)

    print(f"Run ID: {run_id}")
    print(f"Input directory: {raw_dir}")
    print(f"Output directory: {run_dir}")

    # -----------------------------------------------------
    # RUN DIRECTORIES
    # -----------------------------------------------------

    processed_dir = run_dir / "processed"

    reports_dir = run_dir / "reports"

    predictions_dir = run_dir / "predictions"

    aligned_dir = processed_dir / "aligned"

    masks_dir = processed_dir / "quality_masks"

    indices_dir = processed_dir / "indices"

    qc_indices_dir = (
        processed_dir / "quality_controlled_indices"
    )

    features_dir = processed_dir / "features"

    vegetation_dir = run_dir / "vegetation_analysis"

    water_dir = run_dir / "water_analysis"

    change_dir = run_dir / "change_detection"

    change_area_dir = run_dir / "change_area"

    habitat_dir = run_dir / "habitat_analysis"

    directories = [
        processed_dir,
        reports_dir,
        predictions_dir,
        aligned_dir,
        masks_dir,
        indices_dir,
        qc_indices_dir,
        features_dir,
        vegetation_dir,
        water_dir,
        change_dir,
        change_area_dir,
        habitat_dir,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    stage_results = {}

    # -----------------------------------------------------
    # 1. RAW INPUT VALIDATION
    # -----------------------------------------------------

    print("\n[1/11] RAW INPUT VALIDATION")

    validation_report = validate_dataset(
        input_dir=raw_dir
    )

    raw_validation_path = (
        reports_dir / "raw_input_validation.json"
    )

    save_report(
        validation_report,
        output_path=raw_validation_path,
    )

    stage_results["raw_validation"] = {
        "status": "COMPLETED",
        "report": str(raw_validation_path),
    }

    # -----------------------------------------------------
    # 2. BAND ALIGNMENT
    # -----------------------------------------------------

    print("\n[2/11] BAND ALIGNMENT")

    # Preserve the existing baseline alignment report.

    baseline_alignment_report = (
        PROJECT_ROOT
        / "outputs/dataset_validation/alignment_validation.json"
    )

    alignment_backup = None

    if baseline_alignment_report.exists():
        alignment_backup = baseline_alignment_report.read_bytes()

    try:

        run_alignment(
            raw_dir=raw_dir,
            output_dir=aligned_dir,
        )

    finally:

        if alignment_backup is not None:

            baseline_alignment_report.write_bytes(
                alignment_backup
            )

    aligned_scenes = discover_output_scenes(
        aligned_dir
    )

    stage_results["alignment"] = {
        "status": "COMPLETED",
        "scene_count": len(aligned_scenes),
    }

    # -----------------------------------------------------
    # 3. QUALITY MASK GENERATION
    # -----------------------------------------------------

    print("\n[3/11] QUALITY MASK GENERATION")

    mask_report = run_quality_mask_generation(
        scene_dirs=aligned_scenes,
        input_dir=aligned_dir,
        output_dir=masks_dir,
        report_dir=reports_dir,
    )

    verify_stage_report(
        mask_report,
        "Quality-mask generation",
    )

    mask_scenes = discover_output_scenes(
        masks_dir
    )

    if len(mask_scenes) != len(aligned_scenes):
        raise RuntimeError(
            "Quality-mask scene count does not match "
            "the aligned scene count."
        )

    stage_results["quality_masks"] = {
        "status": "COMPLETED",
        "scene_count": len(mask_scenes),
    }

    # -----------------------------------------------------
    # 4. SPECTRAL INDEX CALCULATION
    # -----------------------------------------------------

    print("\n[4/11] SPECTRAL INDEX CALCULATION")

    index_report = run_index_calculation(
        scene_dirs=aligned_scenes,
        input_dir=aligned_dir,
        output_dir=indices_dir,
        report_dir=reports_dir,
    )

    verify_stage_report(
        index_report,
        "Spectral-index calculation",
    )

    index_scenes = discover_output_scenes(
        indices_dir
    )

    if len(index_scenes) != len(aligned_scenes):
        raise RuntimeError(
            "Index scene count does not match "
            "the aligned scene count."
        )

    stage_results["spectral_indices"] = {
        "status": "COMPLETED",
        "scene_count": len(index_scenes),
    }

    # -----------------------------------------------------
    # 5. INDEX QUALITY CONTROL
    # -----------------------------------------------------

    print("\n[5/11] INDEX QUALITY CONTROL")

    qc_report = run_quality_control(
        scene_dirs=index_scenes,
        input_dir=indices_dir,
        mask_root=masks_dir,
        output_dir=qc_indices_dir,
        report_dir=reports_dir,
    )

    verify_stage_report(
        qc_report,
        "Index quality control",
    )

    qc_scenes = discover_output_scenes(
        qc_indices_dir
    )

    if len(qc_scenes) != len(index_scenes):
        raise RuntimeError(
            "Quality-controlled scene count does not "
            "match the index scene count."
        )

    stage_results["index_quality_control"] = {
        "status": "COMPLETED",
        "scene_count": len(qc_scenes),
    }

    # -----------------------------------------------------
    # 6. FEATURE PREPARATION
    # -----------------------------------------------------

    print("\n[6/11] FEATURE PREPARATION")

    feature_report = run_feature_preparation(
        scene_dirs=aligned_scenes,
        aligned_dir=aligned_dir,
        index_root=qc_indices_dir,
        mask_root=masks_dir,
        output_dir=features_dir,
        report_dir=reports_dir,
    )

    if feature_report.get("failed_scenes"):

        failed = feature_report["failed_scenes"]

        if isinstance(failed, list):
            failed_count = len(failed)
        else:
            failed_count = failed

        raise RuntimeError(
            "Feature preparation failed for "
            f"{failed_count} scenes. "
            f"See {feature_report.get('report_path')}"
        )

    feature_rasters = discover_feature_rasters(
        features_dir
    )

    if len(feature_rasters) != len(aligned_scenes):
        raise RuntimeError(
            "Feature raster count does not match "
            "the aligned scene count."
        )

    stage_results["feature_preparation"] = {
        "status": "COMPLETED",
        "scene_count": len(feature_rasters),
    }

    # -----------------------------------------------------
    # 7. K4 PREDICTION
    # -----------------------------------------------------

    print("\n[7/11] K4 CLASSIFICATION / PREDICTION")

    model = load_model(
        model_path=MODEL_PATH
    )

    normalization = load_normalization_parameters(
        report_path=NORMALIZATION_PATH
    )

    prediction_results = []

    for feature_raster in feature_rasters:

        scene_name = feature_raster.stem

        if scene_name.endswith("_features"):
            scene_name = scene_name[:-len("_features")]

        print(
            f"\nPredicting scene: {scene_name}"
        )

        result = predict_scene(
            model=model,
            normalization=normalization,
            input_path=feature_raster,
            output_dir=predictions_dir,
        )

        result["scene"] = scene_name

        prediction_results.append(result)

        if result.get("status") != "SUCCESS":
            raise RuntimeError(
                f"Prediction failed for {scene_name}."
            )

    if len(prediction_results) != len(feature_rasters):
        raise RuntimeError(
            "Prediction count does not match feature raster count."
        )

    prediction_report_path = (
        reports_dir / "prediction_report.json"
    )

    prediction_report = {
        "status": "COMPLETED",
        "model": "K4 MiniBatchKMeans",
        "model_retrained": False,
        "model_path": str(MODEL_PATH),
        "normalization_path": str(NORMALIZATION_PATH),
        "scene_count": len(prediction_results),
        "results": prediction_results,
    }

    write_json(
        prediction_report,
        prediction_report_path,
    )

    stage_results["prediction"] = {
        "status": "COMPLETED",
        "scene_count": len(prediction_results),
        "report": str(prediction_report_path),
    }

    # -----------------------------------------------------
    # 8. VEGETATION AND WATER ANALYSIS
    # -----------------------------------------------------

    print("\n[8/11] VEGETATION ANALYSIS")

    vegetation_result = run_vegetation_analysis(
        scene_dirs=qc_scenes,
        output_dir=vegetation_dir,
        mask_root=masks_dir,
    )

    vegetation_report = (
        vegetation_dir / "vegetation_analysis_report.json"
    )

    if not vegetation_report.exists():
        raise FileNotFoundError(
            "Vegetation analysis report was not generated."
        )

    vegetation_status = normalize_analysis_status(
        vegetation_result,
        "Vegetation analysis",
    )

    print(f"Vegetation stage status: {vegetation_status}")

    print("\nWATER ANALYSIS")

    water_result = run_water_analysis(
        scene_dirs=qc_scenes,
        output_dir=water_dir,
        mask_root=masks_dir,
    )

    water_report = (
        water_dir / "water_analysis_report.json"
    )

    if not water_report.exists():
        raise FileNotFoundError(
            "Water analysis report was not generated."
        )

    water_status = normalize_analysis_status(
        water_result,
        "Water analysis",
    )

    print(f"Water stage status: {water_status}")

    stage_results["vegetation"] = {
        "status": vegetation_status,
        "result": vegetation_result,
    }

    stage_results["water"] = {
        "status": water_status,
        "result": water_result,
    }

    # -----------------------------------------------------
    # 9. TEMPORAL CHANGE DETECTION
    # -----------------------------------------------------

    print("\n[9/11] TEMPORAL CHANGE DETECTION")

    if acquisition_dates is None:
        dates = load_acquisition_dates()
    else:
        if not isinstance(acquisition_dates, dict):
            raise TypeError(
                "acquisition_dates must be a dictionary."
            )

        dates = acquisition_dates

    change_result = run_change_detection(
        scene_dirs=qc_scenes,
        dates=dates,
        mask_root=masks_dir,
        output_dir=change_dir,
    )

    change_report = (
        change_dir / "change_detection_report.json"
    )

    if not change_report.exists():
        raise FileNotFoundError(
            "Change-detection report was not generated."
        )

    stage_results["change_detection"] = {
        "status": change_result["status"],
        "result": change_result,
    }

    # -----------------------------------------------------
    # 10. CHANGE AREA AND HABITAT ANALYSIS
    # -----------------------------------------------------

    print("\n[10/11] CHANGE AREA ANALYSIS")

    change_area_result = run_change_area_analysis(
        change_dir=change_dir / "rasters",
        input_report=change_report,
        output_dir=change_area_dir,
    )

    change_area_report = (
        change_area_dir / "change_area_report.json"
    )

    if not change_area_report.exists():
        raise FileNotFoundError(
            "Change-area report was not generated."
        )

    print("\nHABITAT ANALYSIS")

    habitat_result = run_habitat_analysis(
        scene_dirs=qc_scenes,
        dates=dates,
        mask_root=masks_dir,
        output_dir=habitat_dir,
    )

    habitat_report = (
        habitat_dir / "habitat_analysis_report.json"
    )

    if not habitat_report.exists():
        raise FileNotFoundError(
            "Habitat-analysis report was not generated."
        )

    stage_results["change_area"] = {
        "status": "COMPLETED",
        "result": change_area_result,
    }

    stage_results["habitat"] = {
        "status": habitat_result["status"],
        "result": habitat_result,
    }

    # -----------------------------------------------------
    # DETERMINE PIPELINE STATUS
    # -----------------------------------------------------

    stage_statuses = [
        stage.get("status")
        for stage in stage_results.values()
    ]

    if "FAILED" in stage_statuses:
        pipeline_status = "FAILED"

    elif "PARTIAL" in stage_statuses:
        pipeline_status = "PARTIAL"

    else:
        pipeline_status = "COMPLETED"

    # -----------------------------------------------------
    # 11. FINAL ENVIRONMENTAL REPORT
    # -----------------------------------------------------

    print("\n[11/11] FINAL ENVIRONMENTAL REPORT")

    report_paths = {
        "k4_validation": K4_VALIDATION_REPORT,
        "k4_characteristics": K4_CHARACTERISTICS_REPORT,
        "k4_spatial": K4_SPATIAL_REPORT,
        "k4_temporal": K4_TEMPORAL_REPORT,

        "k4_prediction": prediction_report_path,

        "vegetation": vegetation_report,
        "water": water_report,

        "change_detection": change_report,
        "change_area": change_area_report,

        "habitat": habitat_report,
    }

    pipeline_metadata = {
        "status": pipeline_status,
        "run_id": run_id,
        "input_directory": str(raw_dir),
        "output_directory": str(run_dir),
        "scene_count": len(aligned_scenes),
        "model_retrained": False,
        "acquisition_dates_loaded": len(dates),
        "execution_timestamp": datetime.now().isoformat(),
    }

    final_report = generate_report(
        report_paths=report_paths,
        pipeline_metadata=pipeline_metadata,
    )

    final_json = (
        reports_dir / "final_environmental_report.json"
    )

    final_text = (
        reports_dir / "final_environmental_report.txt"
    )

    write_json(
        final_report,
        final_json,
    )

    summary = generate_text_summary(
        final_report
    )

    final_text.write_text(
        summary,
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # PIPELINE EXECUTION SUMMARY
    # -----------------------------------------------------

    pipeline_summary = {
        "status": pipeline_status,
        "run_id": run_id,
        "scene_count": len(aligned_scenes),
        "prediction_count": len(prediction_results),
        "stages": stage_results,
        "final_json_report": str(final_json),
        "final_text_report": str(final_text),
        "output_directory": str(run_dir),
    }

    write_json(
        pipeline_summary,
        reports_dir / "pipeline_execution_summary.json",
    )

    print("\n" + "=" * 65)
    print(f"PIPELINE EXECUTION STATUS: {pipeline_status}")
    print("=" * 65)

    print(f"Run ID: {run_id}")
    print(f"Scenes processed: {len(aligned_scenes)}")
    print(f"Predictions generated: {len(prediction_results)}")
    print(f"Final JSON report: {final_json}")
    print(f"Final text report: {final_text}")
    print(f"Run directory: {run_dir}")

    return pipeline_summary


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    execute_pipeline()
