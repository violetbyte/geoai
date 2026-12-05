
from pathlib import Path
from datetime import datetime, date
from itertools import combinations
import csv
import json

import numpy as np
import rasterio


# ---------------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "quality_controlled_indices"
)

MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "quality_masks"
)

DATE_FILE = PROJECT_ROOT / "configs" / "scene_dates.json"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "change_detection"
RASTER_DIR = OUTPUT_DIR / "rasters"

REPORT_JSON = OUTPUT_DIR / "change_detection_report.json"
REPORT_CSV = OUTPUT_DIR / "change_detection_summary.csv"

NDVI_CHANGE_THRESHOLD = 0.15
NDWI_CHANGE_THRESHOLD = 0.15

RASTER_EXTENSIONS = (".tif", ".tiff")


# ---------------------------------------------------------
# DATE HANDLING
# ---------------------------------------------------------

def normalize_dates(dates):
    """
    Convert supplied date values into datetime objects.

    Accepted values:
    - datetime
    - date
    - YYYY-MM-DD strings
    """

    normalized = {}

    for scene, value in dates.items():

        if isinstance(value, datetime):
            normalized[scene] = value

        elif isinstance(value, date):
            normalized[scene] = datetime.combine(
                value,
                datetime.min.time()
            )

        elif isinstance(value, str):
            normalized[scene] = datetime.strptime(
                value.strip(),
                "%Y-%m-%d"
            )

        else:
            raise ValueError(
                f"Unsupported date format for {scene}: {value}"
            )

    return normalized


def load_dates(date_file=None):
    """Load scene acquisition dates from the JSON configuration."""

    date_file = Path(date_file) if date_file else DATE_FILE

    if not date_file.exists():
        raise FileNotFoundError(
            f"Scene date configuration not found: {date_file}"
        )

    with open(date_file, "r", encoding="utf-8") as file:
        dates = json.load(file)

    if not isinstance(dates, dict):
        raise ValueError(
            "Scene date configuration must contain a JSON object."
        )

    return normalize_dates(dates)


# ---------------------------------------------------------
# SCENE DISCOVERY AND MAPPING
# ---------------------------------------------------------

def discover_scenes(index_dir=None):
    """
    Discover scene directories containing NDVI and NDWI rasters.

    The common quality mask is checked later during scene validation
    so missing masks are reported as scene rejection failures.
    """

    index_dir = Path(index_dir) if index_dir else INDEX_DIR

    if not index_dir.exists():
        raise FileNotFoundError(
            f"Index directory does not exist: {index_dir}"
        )

    scene_dirs = []

    for folder in sorted(index_dir.iterdir()):

        if not folder.is_dir():
            continue

        ndvi_path = folder / "NDVI.tif"
        ndwi_path = folder / "NDWI.tif"

        if ndvi_path.exists() or ndwi_path.exists():
            scene_dirs.append(folder)

    return scene_dirs


def build_scene_mapping(
    scene_dirs,
    mask_root=None
):
    """Build the raster paths required for each scene."""

    mask_root = Path(mask_root) if mask_root else MASK_DIR

    scenes = {}

    for scene_dir in scene_dirs:

        scene_dir = Path(scene_dir)
        scene = scene_dir.name

        scenes[scene] = {
            "ndvi": scene_dir / "NDVI.tif",
            "ndwi": scene_dir / "NDWI.tif",
            "mask": (
                mask_root
                / scene
                / "common_valid_mask.tif"
            )
        }

    return scenes


# ---------------------------------------------------------
# GRID VALIDATION
# ---------------------------------------------------------

def get_grid_signature(raster_path):
    """Return the spatial grid signature of a raster."""

    raster_path = Path(raster_path)

    with rasterio.open(raster_path) as src:

        if src.crs is None:
            raise ValueError(
                f"Raster has no CRS: {raster_path}"
            )

        return (
            src.width,
            src.height,
            src.crs.to_string(),
            tuple(src.transform)
        )


def validate_scene_grids(scene_name, scene_paths):
    """
    Verify that NDVI, NDWI and common mask share the same grid.
    """

    required = ("ndvi", "ndwi", "mask")

    for key in required:

        path = Path(scene_paths[key])

        if not path.exists():
            raise FileNotFoundError(
                f"{scene_name}: missing {key} raster: {path}"
            )

    signatures = {}

    for key in required:
        signatures[key] = get_grid_signature(
            scene_paths[key]
        )

    reference = signatures["ndvi"]

    for key in ("ndwi", "mask"):

        if signatures[key] != reference:
            raise ValueError(
                f"{scene_name}: {key.upper()} grid does not "
                "match the NDVI grid."
            )

    return reference


# ---------------------------------------------------------
# RASTER READING
# ---------------------------------------------------------

def read_raster(raster_path):
    """
    Read a raster using its existing nodata and mask information.

    Returns:
        values: float32 array
        valid: Boolean array identifying valid pixels
        profile: Raster profile
    """

    raster_path = Path(raster_path)

    with rasterio.open(raster_path) as src:

        data = src.read(1, masked=True)

        values = np.asarray(
            data.filled(np.nan),
            dtype=np.float32
        )

        valid = (
            ~np.ma.getmaskarray(data)
            & np.isfinite(values)
        )

        profile = src.profile.copy()

    return values, valid, profile


def read_common_mask(mask_path):
    """
    Read common valid-pixel mask with explicit nodata handling.

    Mask convention:
        1 = valid
        0 = invalid / nodata
    """

    mask_path = Path(mask_path)

    with rasterio.open(mask_path) as src:

        data = src.read(1, masked=True)

        values = np.asarray(
            data.filled(0)
        )

        valid = (
            ~np.ma.getmaskarray(data)
            & (values > 0)
        )

    return valid


# ---------------------------------------------------------
# SINGLE-PAIR CHANGE ANALYSIS
# ---------------------------------------------------------

def analyse_pair(
    earlier,
    later,
    scenes,
    dates,
    raster_dir
):
    """
    Analyse changes between two chronologically ordered scenes.

    Generates:
        NDVI_change.tif
        NDWI_change.tif

    Positive values indicate increases.
    Negative values indicate decreases.
    """

    earlier_paths = scenes[earlier]
    later_paths = scenes[later]

    # Validate internal grids before reading.
    earlier_grid = validate_scene_grids(
        earlier,
        earlier_paths
    )

    later_grid = validate_scene_grids(
        later,
        later_paths
    )

    if earlier_grid != later_grid:
        raise ValueError(
            "The two scenes do not share the same spatial grid."
        )

    # Read index rasters.
    ndvi_a, valid_ndvi_a, profile = read_raster(
        earlier_paths["ndvi"]
    )

    ndvi_b, valid_ndvi_b, _ = read_raster(
        later_paths["ndvi"]
    )

    ndwi_a, valid_ndwi_a, _ = read_raster(
        earlier_paths["ndwi"]
    )

    ndwi_b, valid_ndwi_b, _ = read_raster(
        later_paths["ndwi"]
    )

    # Read quality masks with nodata awareness.
    mask_a = read_common_mask(
        earlier_paths["mask"]
    )

    mask_b = read_common_mask(
        later_paths["mask"]
    )

    # Both scenes must have valid pixels in all required rasters.
    common_valid = (
        mask_a
        & mask_b
        & valid_ndvi_a
        & valid_ndvi_b
        & valid_ndwi_a
        & valid_ndwi_b
    )

    # Restrict index values to their physically valid range.
    common_valid &= (
        (ndvi_a >= -1.0)
        & (ndvi_a <= 1.0)
        & (ndvi_b >= -1.0)
        & (ndvi_b <= 1.0)
        & (ndwi_a >= -1.0)
        & (ndwi_a <= 1.0)
        & (ndwi_b >= -1.0)
        & (ndwi_b <= 1.0)
    )

    valid_count = int(
        np.count_nonzero(common_valid)
    )

    if valid_count == 0:
        raise ValueError(
            "No common valid pixels are available for this pair."
        )

    # Calculate index differences.
    ndvi_change = np.full(
        ndvi_a.shape,
        np.nan,
        dtype=np.float32
    )

    ndwi_change = np.full(
        ndwi_a.shape,
        np.nan,
        dtype=np.float32
    )

    ndvi_change[common_valid] = (
        ndvi_b[common_valid] - ndvi_a[common_valid]
    )

    ndwi_change[common_valid] = (
        ndwi_b[common_valid] - ndwi_a[common_valid]
    )

    # Candidate change categories.
    ndvi_increase = (
        common_valid
        & (ndvi_change >= NDVI_CHANGE_THRESHOLD)
    )

    ndvi_decrease = (
        common_valid
        & (ndvi_change <= -NDVI_CHANGE_THRESHOLD)
    )

    ndwi_increase = (
        common_valid
        & (ndwi_change >= NDWI_CHANGE_THRESHOLD)
    )

    ndwi_decrease = (
        common_valid
        & (ndwi_change <= -NDWI_CHANGE_THRESHOLD)
    )

    def percentage(mask):
        return (
            float(np.count_nonzero(mask))
            / valid_count
            * 100.0
        )

    # Output directory for this pair.
    pair_name = f"{earlier}_to_{later}"

    pair_dir = Path(raster_dir) / pair_name
    pair_dir.mkdir(parents=True, exist_ok=True)

    # Save change rasters.
    output_profile = profile.copy()

    output_profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=np.nan,
        compress="deflate"
    )

    for filename, array in (
        ("NDVI_change.tif", ndvi_change),
        ("NDWI_change.tif", ndwi_change)
    ):

        output_path = pair_dir / filename

        with rasterio.open(
            output_path,
            "w",
            **output_profile
        ) as dst:

            dst.write(array.astype(np.float32), 1)

    days_between = (
        dates[later] - dates[earlier]
    ).days

    return {
        "earlier_scene": earlier,
        "later_scene": later,
        "earlier_date": dates[earlier].strftime("%Y-%m-%d"),
        "later_date": dates[later].strftime("%Y-%m-%d"),
        "days_between": int(days_between),
        "valid_pixels": valid_count,
        "mean_ndvi_change": float(
            np.mean(ndvi_change[common_valid])
        ),
        "mean_ndwi_change": float(
            np.mean(ndwi_change[common_valid])
        ),
        "ndvi_increase_candidate_percent": percentage(
            ndvi_increase
        ),
        "ndvi_decrease_candidate_percent": percentage(
            ndvi_decrease
        ),
        "ndwi_increase_candidate_percent": percentage(
            ndwi_increase
        ),
        "ndwi_decrease_candidate_percent": percentage(
            ndwi_decrease
        ),
        "ndvi_change_raster": str(
            pair_dir / "NDVI_change.tif"
        ),
        "ndwi_change_raster": str(
            pair_dir / "NDWI_change.tif"
        )
    }


# ---------------------------------------------------------
# REPORT GENERATION
# ---------------------------------------------------------

CSV_FIELDS = [
    "earlier_scene",
    "later_scene",
    "earlier_date",
    "later_date",
    "days_between",
    "valid_pixels",
    "mean_ndvi_change",
    "mean_ndwi_change",
    "ndvi_increase_candidate_percent",
    "ndvi_decrease_candidate_percent",
    "ndwi_increase_candidate_percent",
    "ndwi_decrease_candidate_percent",
    "ndvi_change_raster",
    "ndwi_change_raster"
]


def write_reports(report, output_dir=None):
    """Write JSON and CSV change-detection reports."""

    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "change_detection_report.json"
    csv_path = output_dir / "change_detection_summary.csv"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()

        for result in report["results"]:
            writer.writerow(result)

    return json_path, csv_path


# ---------------------------------------------------------
# MAIN CHANGE-DETECTION PIPELINE
# ---------------------------------------------------------

def run_change_detection(
    scene_dirs=None,
    dates=None,
    mask_root=None,
    output_dir=None,
    scenes=None
):
    """
    Run chronological all-pairs change detection.

    Existing pipeline interface is preserved.

    Parameters:
        scene_dirs: Optional scene directory list.
        dates: Optional scene-to-date mapping.
        mask_root: Optional quality-mask root.
        output_dir: Optional output directory.
        scenes: Optional prebuilt scene mapping.

    Comparison policy:
        - Every unique pair is considered.
        - Pairs are ordered chronologically.
        - Different-grid pairs are excluded and reported.
        - Same-date pairs are excluded and reported.
        - Pairs with matching grids and distinct dates are attempted.
    """

    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR

    raster_dir = output_dir / "rasters"

    output_dir.mkdir(parents=True, exist_ok=True)
    raster_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # Load dates
    # -----------------------------------------------------

    if dates is None:
        dates = load_dates()

    else:
        dates = normalize_dates(dates)

    # -----------------------------------------------------
    # Discover or accept scene mapping
    # -----------------------------------------------------

    discovery_failures = {}

    if scenes is not None:

        scene_mapping = {
            name: {
                key: Path(value)
                for key, value in paths.items()
            }
            for name, paths in scenes.items()
        }

    else:

        if scene_dirs is None:

            try:
                scene_dirs = discover_scenes()

            except Exception as error:

                scene_dirs = []

                discovery_failures["scene_discovery"] = str(
                    error
                )

        scene_mapping = build_scene_mapping(
            scene_dirs,
            mask_root=mask_root
        )

    # -----------------------------------------------------
    # Identify scenes without acquisition dates
    # -----------------------------------------------------

    scenes_without_dates = sorted(
        scene
        for scene in scene_mapping
        if scene not in dates
    )

    dated_scenes = {
        scene: paths
        for scene, paths in scene_mapping.items()
        if scene in dates
    }

    # -----------------------------------------------------
    # Validate individual scenes
    # -----------------------------------------------------

    valid_scenes = {}
    scene_rejections = {}

    grid_signatures = {}

    for scene, paths in dated_scenes.items():

        try:

            signature = validate_scene_grids(
                scene,
                paths
            )

            valid_scenes[scene] = paths
            grid_signatures[scene] = signature

        except Exception as error:

            scene_rejections[scene] = str(error)

    # -----------------------------------------------------
    # Detect duplicate acquisition dates
    # -----------------------------------------------------

    date_groups = {}

    for scene in valid_scenes:

        acquisition_date = dates[scene].date().isoformat()

        date_groups.setdefault(
            acquisition_date,
            []
        ).append(scene)

    duplicate_dates = {
        acquisition_date: sorted(scene_names)
        for acquisition_date, scene_names in date_groups.items()
        if len(scene_names) > 1
    }

    # -----------------------------------------------------
    # Evaluate every possible pair
    # -----------------------------------------------------

    results = []
    failures = []
    excluded_pairs = []

    attempted_pairs = 0

    all_valid_scene_names = sorted(valid_scenes)

    total_possible_pairs = (
        len(all_valid_scene_names)
        * (len(all_valid_scene_names) - 1)
        // 2
    )

    for scene_a, scene_b in combinations(
        all_valid_scene_names,
        2
    ):

        date_a = dates[scene_a]
        date_b = dates[scene_b]

        # Same-date comparisons are not meaningful.
        if date_a == date_b:

            excluded_pairs.append({
                "scene_a": scene_a,
                "scene_b": scene_b,
                "reason": "DUPLICATE_ACQUISITION_DATE",
                "date": date_a.strftime("%Y-%m-%d")
            })

            continue

        # Different spatial grids cannot be compared directly.
        if (
            grid_signatures[scene_a]
            != grid_signatures[scene_b]
        ):

            excluded_pairs.append({
                "scene_a": scene_a,
                "scene_b": scene_b,
                "reason": "INCOMPATIBLE_SPATIAL_GRIDS"
            })

            continue

        # Chronological ordering.
        if date_a < date_b:
            earlier, later = scene_a, scene_b

        else:
            earlier, later = scene_b, scene_a

        attempted_pairs += 1

        try:

            result = analyse_pair(
                earlier=earlier,
                later=later,
                scenes=valid_scenes,
                dates=dates,
                raster_dir=raster_dir
            )

            results.append(result)

            print(
                f"{earlier} -> {later}: SUCCESS"
            )

        except Exception as error:

            failures.append({
                "earlier_scene": earlier,
                "later_scene": later,
                "error": str(error)
            })

            print(
                f"{earlier} -> {later}: FAILED - {error}"
            )

    # -----------------------------------------------------
    # Comparison accounting
    # -----------------------------------------------------

    successful_pairs = len(results)
    failed_pairs = len(failures)
    excluded_pair_count = len(excluded_pairs)

    # PASS requires complete scene and pair processing.
    has_scene_issues = bool(
        scenes_without_dates
        or scene_rejections
        or discovery_failures
    )

    has_pair_issues = bool(
        failures
        or excluded_pairs
    )

    if (
        successful_pairs > 0
        and not has_scene_issues
        and not has_pair_issues
    ):

        status = "PASS"

    elif (
        successful_pairs > 0
        or failed_pairs > 0
        or excluded_pair_count > 0
        or has_scene_issues
    ):

        status = "PARTIAL"

    else:

        status = "SKIPPED"

    # -----------------------------------------------------
    # Final report
    # -----------------------------------------------------

    report = {
        "status": status,

        "summary": {
            "total_discovered_scenes": len(scene_mapping),
            "scenes_with_dates": len(dated_scenes),
            "scenes_without_dates": len(scenes_without_dates),
            "valid_scenes": len(valid_scenes),
            "rejected_scenes": len(scene_rejections),
            "duplicate_acquisition_dates": len(duplicate_dates)
        },

        "comparison_accounting": {
            "total_possible_pairs": total_possible_pairs,
            "attempted_pairs": attempted_pairs,
            "successful_pairs": successful_pairs,
            "failed_pairs": failed_pairs,
            "excluded_pairs": excluded_pair_count
        },

        "thresholds": {
            "NDVI": NDVI_CHANGE_THRESHOLD,
            "NDWI": NDWI_CHANGE_THRESHOLD
        },

        "comparison_method": (
            "Chronological all-pairs comparison. "
            "Only scenes sharing an identical spatial grid "
            "and having distinct acquisition dates are compared."
        ),

        "interpretation_note": (
            "NDVI and NDWI differences are candidate indicators "
            "of vegetation and water-related changes. They do not "
            "independently establish the cause of observed changes. "
            "The quality masks exclude invalid pixels but do not "
            "perform cloud, shadow or haze detection."
        ),

        "scenes_without_dates": scenes_without_dates,

        "scene_rejections": scene_rejections,

        "discovery_failures": discovery_failures,

        "duplicate_dates": duplicate_dates,

        "excluded_pairs": excluded_pairs,

        "failures": failures,

        "results": results
    }

    json_path, csv_path = write_reports(
        report,
        output_dir=output_dir
    )

    report["report_paths"] = {
        "json": str(json_path),
        "csv": str(csv_path)
    }

    # Rewrite JSON to include report paths.
    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    # -----------------------------------------------------
    # Console summary
    # -----------------------------------------------------

    print("\nCHANGE DETECTION COMPLETED")
    print(f"Status: {status}")

    print(
        f"Discovered scenes: {len(scene_mapping)}"
    )

    print(
        f"Valid scenes: {len(valid_scenes)}"
    )

    print(
        f"Scenes without dates: {len(scenes_without_dates)}"
    )

    print(
        f"Rejected scenes: {len(scene_rejections)}"
    )

    print(
        f"Duplicate dates: {len(duplicate_dates)}"
    )

    print(
        f"Possible pairs: {total_possible_pairs}"
    )

    print(
        f"Attempted pairs: {attempted_pairs}"
    )

    print(
        f"Successful pairs: {successful_pairs}"
    )

    print(
        f"Failed pairs: {failed_pairs}"
    )

    print(
        f"Excluded pairs: {excluded_pair_count}"
    )

    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")

    return report


# ---------------------------------------------------------
# STANDALONE EXECUTION
# ---------------------------------------------------------

def main():
    run_change_detection()


if __name__ == "__main__":
    main()
