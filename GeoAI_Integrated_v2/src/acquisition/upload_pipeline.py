from pathlib import Path
from datetime import datetime

from src.acquisition.input_validator import validate_uploaded_scene
from src.pipeline import execute_pipeline


def validate_upload_batch(batch_dir):
    """
    Validate every uploaded scene in a batch.

    The batch directory must contain individual scene folders.
    Each scene folder must contain B02, B03, B04 and B08.
    """

    batch_dir = Path(batch_dir)

    result = {
        "status": "FAIL",
        "batch_directory": str(batch_dir),
        "scene_count": 0,
        "valid_scene_count": 0,
        "invalid_scene_count": 0,
        "scenes": [],
        "errors": [],
        "validated_at": datetime.now().isoformat(),
    }

    if not batch_dir.exists() or not batch_dir.is_dir():
        result["errors"].append(
            "Upload batch directory does not exist."
        )
        return result

    scene_dirs = sorted(
        path for path in batch_dir.iterdir()
        if path.is_dir()
    )

    if not scene_dirs:
        result["errors"].append(
            "No scene directories found in upload batch."
        )
        return result

    result["scene_count"] = len(scene_dirs)

    for scene_dir in scene_dirs:

        try:
            scene_result = validate_uploaded_scene(
                scene_dir,
                save_report=True,
            )

        except Exception as exc:
            scene_result = {
                "scene": scene_dir.name,
                "scene_directory": str(scene_dir),
                "status": "FAIL",
                "valid": False,
                "errors": [
                    f"Validation error: {type(exc).__name__}: {exc}"
                ],
            }

        result["scenes"].append(scene_result)

        if scene_result.get("valid", False):
            result["valid_scene_count"] += 1
        else:
            result["invalid_scene_count"] += 1

    if result["invalid_scene_count"] == 0:
        result["status"] = "PASS"

    result["validation_completed_at"] = (
        datetime.now().isoformat()
    )

    return result


def process_upload_batch(
    batch_dir,
    acquisition_dates=None,
):
    """
    Validate and process an uploaded Sentinel-2 batch.

    Processing starts only when every uploaded scene
    passes individual and spatial validation.

    Returns validation and pipeline execution results.
    """

    batch_dir = Path(batch_dir)

    result = {
        "status": "VALIDATING",
        "batch_directory": str(batch_dir),
        "validation": None,
        "pipeline": None,
        "error": None,
        "started_at": datetime.now().isoformat(),
    }

    # -----------------------------------------------------
    # 1. VALIDATE UPLOADED SCENES
    # -----------------------------------------------------

    validation_result = validate_upload_batch(
        batch_dir
    )

    result["validation"] = validation_result

    if validation_result["status"] != "PASS":

        result["status"] = "VALIDATION_FAILED"

        result["error"] = (
            "Pipeline was not started because one or more "
            "uploaded scenes failed validation."
        )

        result["completed_at"] = datetime.now().isoformat()

        return result

    # -----------------------------------------------------
    # 2. EXECUTE EXISTING ENVIRONMENTAL PIPELINE
    # -----------------------------------------------------

    try:

        pipeline_result = execute_pipeline(
            raw_dir=batch_dir,
            acquisition_dates=acquisition_dates,
        )

        result["pipeline"] = pipeline_result

        pipeline_status = pipeline_result.get(
            "status",
            "UNKNOWN",
        )

        if pipeline_status == "COMPLETED":
            result["status"] = "COMPLETED"

        elif pipeline_status == "PARTIAL":
            result["status"] = "PARTIAL"

        else:
            result["status"] = "FAILED"

    except Exception as exc:

        result["status"] = "FAILED"

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    result["completed_at"] = datetime.now().isoformat()

    return result