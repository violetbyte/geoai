
from pathlib import Path
from collections import Counter
import math
import re
import json
import traceback

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds, Window


# ---------------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
REPORT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"

SUPPORTED_EXTENSIONS = {".tif", ".tiff"}
REQUIRED_BANDS = ("B02", "B03", "B04", "B08")


# ---------------------------------------------------------
# BAND DISCOVERY
# ---------------------------------------------------------

def get_band_name(file_path):
    """Extract a Sentinel band identifier from a filename."""

    match = re.search(
        r"(?<![A-Z0-9])B\d{2}(?!\d)",
        Path(file_path).stem.upper()
    )

    return match.group(0) if match else None


def discover_scenes(raw_dir=None):
    """Discover scene folders and group their raster files."""

    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {raw_dir}"
        )

    scenes = {}

    raster_files = sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in raster_files:

        band_name = get_band_name(file_path)

        if band_name is None:
            continue

        scene_folder = file_path.parent

        scenes.setdefault(scene_folder, {})

        if band_name in scenes[scene_folder]:
            raise ValueError(
                f"Duplicate {band_name} files found in "
                f"{scene_folder}"
            )

        scenes[scene_folder][band_name] = file_path

    return scenes


def validate_required_bands(band_files):
    """Check that all required Sentinel bands are available."""

    available = set(band_files.keys())

    missing = [
        band
        for band in REQUIRED_BANDS
        if band not in available
    ]

    if missing:
        raise ValueError(
            f"Missing required bands: {missing}. "
            f"Available bands: {sorted(available)}"
        )


# ---------------------------------------------------------
# SPATIAL METADATA
# ---------------------------------------------------------

def get_raster_metadata(file_path):

    with rasterio.open(file_path) as src:

        if src.crs is None:
            raise ValueError(
                f"Missing CRS information: {file_path}"
            )

        if src.width <= 0 or src.height <= 0:
            raise ValueError(
                f"Invalid raster dimensions: {file_path}"
            )

        return {
            "crs": src.crs,
            "transform": src.transform,
            "bounds": src.bounds,
            "width": src.width,
            "height": src.height,
            "resolution": src.res,
            "pixel_count": src.width * src.height
        }


def get_bounds_in_reference_crs(metadata, reference_crs):

    source_crs = metadata["crs"]
    bounds = metadata["bounds"]

    if source_crs == reference_crs:
        return (
            bounds.left,
            bounds.bottom,
            bounds.right,
            bounds.top
        )

    return transform_bounds(
        source_crs,
        reference_crs,
        bounds.left,
        bounds.bottom,
        bounds.right,
        bounds.top,
        densify_pts=21
    )


def find_common_bounds(metadata_collection, reference_crs):

    transformed_bounds = []

    for metadata in metadata_collection.values():

        bounds = get_bounds_in_reference_crs(
            metadata,
            reference_crs
        )

        transformed_bounds.append(bounds)

    left = max(bounds[0] for bounds in transformed_bounds)
    bottom = max(bounds[1] for bounds in transformed_bounds)
    right = min(bounds[2] for bounds in transformed_bounds)
    top = min(bounds[3] for bounds in transformed_bounds)

    if left >= right or bottom >= top:
        raise ValueError(
            "The discovered bands do not have a common "
            "geographic intersection."
        )

    return left, bottom, right, top


# ---------------------------------------------------------
# AUTOMATIC REFERENCE GRID SELECTION
# ---------------------------------------------------------

def get_grid_signature(metadata):

    transform = metadata["transform"]

    return (
        metadata["crs"].to_string(),
        round(transform.a, 9),
        round(transform.b, 9),
        round(transform.c, 9),
        round(transform.d, 9),
        round(transform.e, 9),
        round(transform.f, 9),
        metadata["width"],
        metadata["height"]
    )


def select_reference_band(metadata_collection):
    """Select the most frequently shared raster grid."""

    signatures = {
        band: get_grid_signature(metadata)
        for band, metadata in metadata_collection.items()
    }

    signature_counts = Counter(signatures.values())

    return max(
        metadata_collection,
        key=lambda band: (
            signature_counts[signatures[band]],
            metadata_collection[band]["pixel_count"],
            band
        )
    )


# ---------------------------------------------------------
# OUTPUT GRID
# ---------------------------------------------------------

def create_output_grid(reference_metadata, common_bounds):

    reference_transform = reference_metadata["transform"]

    window = from_bounds(
        *common_bounds,
        transform=reference_transform
    )

    col_start = math.ceil(window.col_off - 1e-9)
    row_start = math.ceil(window.row_off - 1e-9)

    col_end = math.floor(
        window.col_off + window.width + 1e-9
    )

    row_end = math.floor(
        window.row_off + window.height + 1e-9
    )

    col_start = max(0, col_start)
    row_start = max(0, row_start)

    col_end = min(reference_metadata["width"], col_end)
    row_end = min(reference_metadata["height"], row_end)

    width = col_end - col_start
    height = row_end - row_start

    if width <= 0 or height <= 0:
        raise ValueError(
            "The common intersection is too small "
            "to produce an output raster."
        )

    output_window = Window(
        col_start,
        row_start,
        width,
        height
    )

    output_transform = (
        reference_transform
        * rasterio.Affine.translation(
            output_window.col_off,
            output_window.row_off
        )
    )

    return output_transform, width, height


# ---------------------------------------------------------
# BAND ALIGNMENT
# ---------------------------------------------------------

def align_single_band(
    source_path,
    output_path,
    output_crs,
    output_transform,
    output_width,
    output_height
):

    with rasterio.open(source_path) as src:

        masked_data = src.read(1, masked=True)

        source_data = np.asarray(
            masked_data.filled(np.nan),
            dtype=np.float32
        )

        source_data[~np.isfinite(source_data)] = np.nan

        destination = np.full(
            (output_height, output_width),
            np.nan,
            dtype=np.float32
        )

        reproject(
            source=source_data,
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=output_transform,
            dst_crs=output_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
            init_dest_nodata=True
        )

        output_metadata = {
            "driver": "GTiff",
            "height": output_height,
            "width": output_width,
            "count": 1,
            "dtype": "float32",
            "crs": output_crs,
            "transform": output_transform,
            "nodata": np.nan,
            "compress": "deflate",
            "predictor": 3
        }

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with rasterio.open(
            output_path,
            "w",
            **output_metadata
        ) as dst:

            dst.write(destination, 1)

            dst.set_band_description(
                1,
                get_band_name(source_path)
            )

    valid_pixels = int(np.isfinite(destination).sum())

    return {
        "valid_pixels": valid_pixels,
        "total_pixels": output_width * output_height
    }


# ---------------------------------------------------------
# PROCESS ONE SCENE
# ---------------------------------------------------------

def process_scene(
    scene_folder,
    band_files,
    output_root=None
):
    """Align all discovered bands from one scene."""

    scene_folder = Path(scene_folder)
    output_root = Path(output_root) if output_root else OUTPUT_DIR

    print("\n" + "=" * 60)
    print(f"Processing scene: {scene_folder.name}")
    print("=" * 60)

    if not band_files:
        raise ValueError("No valid band files discovered.")

    validate_required_bands(band_files)

    metadata_collection = {}

    for band_name, file_path in sorted(band_files.items()):

        metadata = get_raster_metadata(file_path)
        metadata_collection[band_name] = metadata

        print(
            f"{band_name}: "
            f"{metadata['width']} x {metadata['height']} | "
            f"CRS: {metadata['crs']}"
        )

    reference_band = select_reference_band(
        metadata_collection
    )

    reference_metadata = metadata_collection[reference_band]
    reference_crs = reference_metadata["crs"]

    print(f"\nSelected reference band: {reference_band}")

    common_bounds = find_common_bounds(
        metadata_collection,
        reference_crs
    )

    print(f"Common bounds: {common_bounds}")

    (
        output_transform,
        output_width,
        output_height
    ) = create_output_grid(
        reference_metadata,
        common_bounds
    )

    print(
        f"Output dimensions: "
        f"{output_width} x {output_height}"
    )

    scene_output_dir = output_root / scene_folder.name
    scene_output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    output_files = {}

    for band_name, source_path in sorted(band_files.items()):

        output_path = scene_output_dir / f"{band_name}.tif"

        print(f"\nAligning {band_name}...")

        result = align_single_band(
            source_path=source_path,
            output_path=output_path,
            output_crs=reference_crs,
            output_transform=output_transform,
            output_width=output_width,
            output_height=output_height
        )

        results[band_name] = result
        output_files[band_name] = str(output_path)

        print(f"Saved: {output_path}")
        print(
            f"Valid pixels: "
            f"{result['valid_pixels']} / "
            f"{result['total_pixels']}"
        )

    print("\nScene processing completed.")

    return {
        "status": "SUCCESS",
        "scene": scene_folder.name,
        "reference_band": reference_band,
        "crs": reference_crs.to_string(),
        "width": output_width,
        "height": output_height,
        "output_directory": str(scene_output_dir),
        "output_files": output_files,
        "bands": results
    }


# ---------------------------------------------------------
# REUSABLE BATCH PROCESSING FUNCTION
# ---------------------------------------------------------

def run_alignment(
    raw_dir=None,
    output_dir=None,
    scene_dirs=None
):
    """Align supplied scenes or automatically discovered scenes."""

    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR

    if scene_dirs is None:

        scenes = discover_scenes(raw_dir)

    else:

        scenes = {}

        for scene_folder in sorted(Path(path) for path in scene_dirs):

            discovered = discover_scenes(scene_folder)

            for folder, bands in discovered.items():
                scenes[folder] = bands

    if not scenes:
        raise ValueError(
            "No scene folders containing recognized "
            "band TIFF files were found."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    successful = {}
    failed = {}

    for scene_folder, band_files in sorted(
        scenes.items(),
        key=lambda item: str(item[0])
    ):

        try:

            successful[scene_folder.name] = process_scene(
                scene_folder,
                band_files,
                output_root=output_dir
            )

        except Exception as error:

            failed[scene_folder.name] = str(error)

            print(
                f"\nERROR processing "
                f"{scene_folder.name}: {error}"
            )

            traceback.print_exc()

    report = {
        "total_scenes": len(scenes),
        "successful_scenes": len(successful),
        "failed_scenes": len(failed),
        "results": successful,
        "failures": failed
    }

    return report


# ---------------------------------------------------------
# STANDALONE EXECUTION
# ---------------------------------------------------------

def main():

    print("Sentinel-2 Band Alignment")
    print("=" * 60)

    print(f"Raw directory: {RAW_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    report = run_alignment()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "alignment_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("ALIGNMENT SUMMARY")
    print("=" * 60)

    print(f"Total discovered: {report['total_scenes']}")
    print(f"Successful: {report['successful_scenes']}")
    print(f"Failed: {report['failed_scenes']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
