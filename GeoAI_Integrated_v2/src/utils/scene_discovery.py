from pathlib import Path
import re


SUPPORTED_EXTENSIONS = {".tif", ".tiff"}

REQUIRED_BANDS = ("B02", "B03", "B04", "B08")


def get_band_name(file_path):
    """
    Extract a Sentinel-2 band identifier from a filename.
    """

    match = re.search(
        r"(?<![A-Z0-9])B\d{2}(?!\d)",
        file_path.stem.upper()
    )

    return match.group(0) if match else None


def discover_scenes(raw_dir):
    """
    Discover scene directories and their Sentinel-2 bands.

    Returns:
        {
            scene_directory: {
                "B02": Path(...),
                "B03": Path(...),
                ...
            }
        }
    """

    raw_dir = Path(raw_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {raw_dir}"
        )

    if not raw_dir.is_dir():
        raise NotADirectoryError(
            f"Dataset path is not a directory: {raw_dir}"
        )

    scenes = {}

    raster_files = sorted(
        path for path in raw_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in raster_files:

        band = get_band_name(file_path)

        if band is None:
            continue

        scene_dir = file_path.parent

        if band in scenes.setdefault(scene_dir, {}):
            raise ValueError(
                f"Duplicate {band} files found in {scene_dir}"
            )

        scenes[scene_dir][band] = file_path

    return dict(sorted(
        scenes.items(),
        key=lambda item: str(item[0]).lower()
    ))


def validate_required_bands(band_files):
    """
    Check whether all required Sentinel-2 bands are available.
    """

    missing = [
        band for band in REQUIRED_BANDS
        if band not in band_files
    ]

    return {
        "valid": len(missing) == 0,
        "missing_bands": missing,
        "available_bands": sorted(band_files.keys())
    }