
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[2]

UPLOAD_ROOT = PROJECT_ROOT / "data" / "uploads"

REQUIRED_BANDS = ("B02", "B03", "B04", "B08")

SUPPORTED_EXTENSIONS = {".tif", ".tiff"}


def create_upload_batch(batch_name=None):
    """
    Create an isolated directory for one upload session.
    Multiple scenes can be stored inside this batch.
    """

    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    batch_id = f"batch_{timestamp}_{uuid4().hex[:8]}"

    safe_name = ""

    if batch_name:
        safe_name = "".join(
            character
            if character.isalnum() or character in ("-", "_")
            else "_"
            for character in batch_name
        ).strip("_")

    directory_name = (
        f"{safe_name}_{batch_id}"
        if safe_name
        else batch_id
    )

    batch_directory = UPLOAD_ROOT / directory_name

    batch_directory.mkdir(
        parents=False,
        exist_ok=False
    )

    return {
        "status": "CREATED",
        "batch_id": directory_name,
        "batch_directory": str(batch_directory),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }


def create_upload_scene(
    band_files,
    scene_name=None,
    batch_dir=None
):
    """
    Store four Sentinel-2 GeoTIFF files in a scene directory.

    Pass the same batch_dir when uploading multiple scenes
    that should be processed together.

    If batch_dir is omitted, a new batch is created.
    """

    if not isinstance(band_files, dict):
        raise TypeError("band_files must be a dictionary.")

    supplied_bands = set(band_files.keys())
    required_bands = set(REQUIRED_BANDS)

    missing = required_bands - supplied_bands
    unexpected = supplied_bands - required_bands

    if missing:
        raise ValueError(
            f"Missing required bands: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unsupported band names: {sorted(unexpected)}"
        )

    source_files = {}

    # Validate all source files before copying.
    for band in REQUIRED_BANDS:

        source = Path(band_files[band]).resolve()

        if not source.exists() or not source.is_file():
            raise FileNotFoundError(
                f"Source file not found for {band}: {source}"
            )

        if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension for {band}: "
                f"{source.suffix}"
            )

        if source.stat().st_size == 0:
            raise ValueError(
                f"Empty upload file for {band}."
            )

        source_files[band] = source

    # Create or validate the batch directory.
    if batch_dir is None:

        batch_info = create_upload_batch()
        batch_directory = Path(
            batch_info["batch_directory"]
        ).resolve()

    else:

        batch_directory = Path(batch_dir).resolve()
        upload_root = UPLOAD_ROOT.resolve()

        try:
            relative_path = batch_directory.relative_to(
                upload_root
            )
        except ValueError:
            raise ValueError(
                "Batch directory must be inside data/uploads."
            )

        if len(relative_path.parts) != 1:
            raise ValueError(
                "Batch directory must be a direct child "
                "of data/uploads."
            )

        if not batch_directory.is_dir():
            raise FileNotFoundError(
                f"Batch directory not found: {batch_directory}"
            )

    # Generate a unique scene identifier.
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    upload_id = f"upload_{timestamp}_{uuid4().hex[:8]}"

    safe_name = ""

    if scene_name:
        safe_name = "".join(
            character
            if character.isalnum() or character in ("-", "_")
            else "_"
            for character in scene_name
        ).strip("_")

    scene_directory_name = (
        f"{safe_name}_{upload_id}"
        if safe_name
        else upload_id
    )

    scene_directory = (
        batch_directory / scene_directory_name
    )

    scene_directory.mkdir(
        parents=False,
        exist_ok=False
    )

    stored_files = {}

    try:

        for band in REQUIRED_BANDS:

            destination = scene_directory / f"{band}.tif"

            shutil.copy2(
                source_files[band],
                destination
            )

            stored_files[band] = str(destination)

        return {
            "status": "STORED",
            "upload_id": upload_id,
            "scene_key": scene_directory.name,
            "batch_directory": str(batch_directory),
            "scene_directory": str(scene_directory),
            "uploaded_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "band_count": len(stored_files),
            "bands": stored_files,
        }

    except Exception:

        shutil.rmtree(
            scene_directory,
            ignore_errors=True
        )

        raise
