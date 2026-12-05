
from pathlib import Path
from itertools import combinations
from datetime import datetime, date
import json
import csv

import numpy as np
import rasterio
from scipy.ndimage import label

from src.analysis.area_calculations import (
    row_pixel_areas as crs_row_pixel_areas,
    validate_area_grid,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "quality_controlled_indices"
)

MASK_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "quality_masks"
)

DATE_FILE = PROJECT_ROOT / "configs" / "scene_dates.json"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "habitat_analysis"

VEGETATION_THRESHOLD = 0.2

CONNECTIVITY = np.ones(
    (3, 3),
    dtype=np.uint8
)


# ---------------------------------------------------------
# DATE HANDLING
# ---------------------------------------------------------

def load_dates(date_file=None):

    if date_file is None:
        date_file = DATE_FILE

    with open(date_file, "r", encoding="utf-8") as file:
        raw = json.load(file)

    return normalize_dates(raw)


def normalize_dates(dates):

    normalized = {}

    for scene, value in dates.items():

        if isinstance(value, datetime):
            normalized[scene] = value.date()

        elif isinstance(value, date):
            normalized[scene] = value

        elif isinstance(value, str):
            normalized[scene] = datetime.strptime(
                value, "%Y-%m-%d"
            ).date()

        else:
            raise ValueError(
                f"Unsupported date for {scene}: {value}"
            )

    return normalized


# ---------------------------------------------------------
# SCENE DISCOVERY
# ---------------------------------------------------------

def discover_scenes(index_dir=None, mask_dir=None):

    index_dir = Path(index_dir or INDEX_DIR)
    mask_dir = Path(mask_dir or MASK_DIR)

    if not index_dir.exists():
        raise FileNotFoundError(
            f"Index directory not found: {index_dir}"
        )

    scenes = {}

    for folder in sorted(index_dir.iterdir()):

        if not folder.is_dir():
            continue

        ndvi = folder / "NDVI.tif"

        mask = (
            mask_dir
            / folder.name
            / "common_valid_mask.tif"
        )

        if ndvi.exists() and mask.exists():

            scenes[folder.name] = {
                "ndvi": ndvi,
                "mask": mask
            }

    return scenes


def build_scene_mapping(scene_dirs, mask_root):

    mask_root = Path(mask_root)

    scenes = {}

    for folder in scene_dirs:

        folder = Path(folder)

        scenes[folder.name] = {
            "ndvi": folder / "NDVI.tif",
            "mask": (
                mask_root
                / folder.name
                / "common_valid_mask.tif"
            )
        }

    return scenes


# ---------------------------------------------------------
# RASTER READING AND GRID VALIDATION
# ---------------------------------------------------------

def read_raster(path, masked=True):

    with rasterio.open(path) as src:

        if masked:

            data = src.read(1, masked=True)

            array = np.asarray(
                data.filled(np.nan),
                dtype=np.float32
            )

        else:

            array = src.read(1).astype(np.float32)

        return array, src.profile.copy()


def grid_signature(path):

    with rasterio.open(path) as src:

        return (
            src.width,
            src.height,
            src.crs,
            src.transform
        )


def validate_scene_grids(scene, paths):

    for name, path in paths.items():

        if not Path(path).exists():
            raise FileNotFoundError(
                f"{scene}: missing {name} raster: {path}"
            )

    reference = grid_signature(paths["ndvi"])

    for name, path in paths.items():

        if grid_signature(path) != reference:
            raise ValueError(
                f"{scene}: {name} grid does not match NDVI."
            )

    with rasterio.open(paths["ndvi"]) as src:

        if src.crs is None:
            raise ValueError(
                f"{scene}: missing CRS."
            )

        validate_area_grid(
            src.transform,
            src.width,
            src.height,
            src.crs,
        )


def read_valid_scene(scene, paths):

    validate_scene_grids(scene, paths)

    ndvi, profile = read_raster(
        paths["ndvi"]
    )

    mask, _ = read_raster(
        paths["mask"],
        masked=False
    )

    valid = (
        (mask > 0)
        & np.isfinite(ndvi)
        & (ndvi >= -1)
        & (ndvi <= 1)
    )

    if not np.any(valid):
        raise ValueError(
            f"{scene}: no valid NDVI pixels."
        )

    return ndvi, valid, profile


# ---------------------------------------------------------
# CRS-AWARE PIXEL AREA
# ---------------------------------------------------------

def row_pixel_areas(transform, height, crs=None, width=1):

    return crs_row_pixel_areas(
        transform,
        height,
        crs,
        width,
    )


# ---------------------------------------------------------
# HABITAT PATCH METRICS
# ---------------------------------------------------------

def calculate_patch_metrics(ndvi, valid, transform, crs=None):

    vegetation = (
        valid
        & np.isfinite(ndvi)
        & (ndvi >= VEGETATION_THRESHOLD)
    )

    labels, patch_count = label(
        vegetation,
        structure=CONNECTIVITY
    )

    row_areas = row_pixel_areas(
        transform,
        vegetation.shape[0],
        crs,
        width=vegetation.shape[1],
    )

    pixel_weights = np.broadcast_to(
        row_areas[:, None],
        vegetation.shape
    ).ravel()

    patch_areas = np.bincount(
        labels.ravel(),
        weights=pixel_weights,
        minlength=patch_count + 1
    )[1:]

    valid_area = float(
        np.sum(row_areas[:, None] * valid)
    )

    vegetation_area = float(
        np.sum(patch_areas)
    )

    if patch_count:

        largest_patch = float(
            np.max(patch_areas)
        )

        mean_patch = float(
            np.mean(patch_areas)
        )

    else:

        largest_patch = 0.0
        mean_patch = 0.0

    patch_density = (
        patch_count / (valid_area / 1000.0)
        if valid_area > 0
        else 0.0
    )

    return {
        "valid_area_ha": round(valid_area, 4),

        "vegetation_candidate_area_ha": round(
            vegetation_area, 4
        ),

        "vegetation_coverage_percent": round(
            vegetation_area / valid_area * 100, 3
        ) if valid_area else 0.0,

        "patch_count": int(patch_count),

        "largest_patch_area_ha": round(
            largest_patch, 4
        ),

        "mean_patch_area_ha": round(
            mean_patch, 4
        ),

        "patch_density_per_1000_ha": round(
            patch_density, 4
        )
    }


# ---------------------------------------------------------
# SINGLE-SCENE ANALYSIS
# ---------------------------------------------------------

def analyse_scene(scene, scenes, dates=None):

    ndvi, valid, profile = read_valid_scene(
        scene,
        scenes[scene]
    )

    metrics = calculate_patch_metrics(
        ndvi,
        valid,
        profile["transform"],
        profile["crs"],
    )

    result = {
        "scene": scene,
        "habitat_metrics": metrics
    }

    if dates is not None and scene in dates:
        result["date"] = str(dates[scene])

    return result


# ---------------------------------------------------------
# TEMPORAL ANALYSIS
# ---------------------------------------------------------

def analyse_pair(earlier, later, scenes, dates):

    ndvi_a, valid_a, profile_a = read_valid_scene(
        earlier,
        scenes[earlier]
    )

    ndvi_b, valid_b, _ = read_valid_scene(
        later,
        scenes[later]
    )

    if grid_signature(
        scenes[earlier]["ndvi"]
    ) != grid_signature(
        scenes[later]["ndvi"]
    ):
        raise ValueError(
            "Temporal scene grids do not match."
        )

    valid = valid_a & valid_b

    if not np.any(valid):
        raise ValueError(
            "No common valid pixels."
        )

    earlier_metrics = calculate_patch_metrics(
        ndvi_a,
        valid,
        profile_a["transform"],
        profile_a["crs"],
    )

    later_metrics = calculate_patch_metrics(
        ndvi_b,
        valid,
        profile_a["transform"],
        profile_a["crs"],
    )

    return {
        "earlier_scene": earlier,
        "earlier_date": str(dates[earlier]),
        "later_scene": later,
        "later_date": str(dates[later]),

        "days_between": (
            dates[later] - dates[earlier]
        ).days,

        "earlier": earlier_metrics,
        "later": later_metrics,

        "change": {

            "vegetation_area_change_ha": round(
                later_metrics["vegetation_candidate_area_ha"]
                - earlier_metrics["vegetation_candidate_area_ha"],
                4
            ),

            "patch_count_change": (
                later_metrics["patch_count"]
                - earlier_metrics["patch_count"]
            ),

            "largest_patch_change_ha": round(
                later_metrics["largest_patch_area_ha"]
                - earlier_metrics["largest_patch_area_ha"],
                4
            ),

            "mean_patch_area_change_ha": round(
                later_metrics["mean_patch_area_ha"]
                - earlier_metrics["mean_patch_area_ha"],
                4
            ),

            "patch_density_change_per_1000_ha": round(
                later_metrics["patch_density_per_1000_ha"]
                - earlier_metrics["patch_density_per_1000_ha"],
                4
            )
        }
    }


# ---------------------------------------------------------
# CSV OUTPUT
# ---------------------------------------------------------

METRIC_NAMES = [
    "valid_area_ha",
    "vegetation_candidate_area_ha",
    "vegetation_coverage_percent",
    "patch_count",
    "largest_patch_area_ha",
    "mean_patch_area_ha",
    "patch_density_per_1000_ha"
]


def save_single_scene_csv(results, output_dir):

    path = (
        output_dir
        / "habitat_single_scene_summary.csv"
    )

    fieldnames = [
        "scene",
        "date"
    ] + METRIC_NAMES

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            row = {
                "scene": result["scene"],
                "date": result.get("date", "")
            }

            row.update(
                result["habitat_metrics"]
            )

            writer.writerow(row)

    return path


def save_temporal_csv(results, output_dir):

    path = (
        output_dir
        / "habitat_analysis_summary.csv"
    )

    fieldnames = [
        "earlier_scene",
        "later_scene",
        "earlier_date",
        "later_date",
        "days_between"
    ]

    for period in ("earlier", "later"):

        fieldnames.extend(
            f"{period}_{name}"
            for name in METRIC_NAMES
        )

    fieldnames.extend([
        "vegetation_area_change_ha",
        "patch_count_change",
        "largest_patch_change_ha",
        "mean_patch_area_change_ha",
        "patch_density_change_per_1000_ha"
    ])

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            row = {
                "earlier_scene": result["earlier_scene"],
                "later_scene": result["later_scene"],
                "earlier_date": result["earlier_date"],
                "later_date": result["later_date"],
                "days_between": result["days_between"]
            }

            for period in ("earlier", "later"):

                for key, value in result[period].items():
                    row[f"{period}_{key}"] = value

            row.update(result["change"])

            writer.writerow(row)

    return path


# ---------------------------------------------------------
# MAIN ANALYSIS WORKFLOW
# ---------------------------------------------------------

def run_habitat_analysis(
    scene_dirs=None,
    dates=None,
    mask_root=None,
    output_dir=None,
    scenes=None
):

    """
    Run single-scene and temporal habitat-indicator analysis.

    Accepts either:
      - scene_dirs + dates + mask_root
      - an existing scenes mapping + dates

    Single-scene metrics do not require acquisition dates.
    Temporal comparisons require dates and matching grids.
    """

    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dates is None:
        dates = load_dates()

    dates = normalize_dates(dates)

    if scenes is None:

        if scene_dirs is None:
            raise ValueError(
                "Provide scene_dirs or a scenes mapping."
            )

        if mask_root is None:
            raise ValueError(
                "mask_root is required with scene_dirs."
            )

        scenes = build_scene_mapping(
            scene_dirs,
            mask_root
        )

    eligible = sorted(
        scene for scene in scenes
        if scene in dates
    )

    missing_dates = sorted(
        scene for scene in scenes
        if scene not in dates
    )

    single_scene_results = []
    scene_failures = []

    valid_scenes = []

    # Single-scene analysis for every discovered scene.
    for scene in sorted(scenes):

        try:

            result = analyse_scene(
                scene,
                scenes,
                dates
            )

            single_scene_results.append(result)
            valid_scenes.append(scene)

            print(
                f"Single-scene habitat analysis completed: {scene}"
            )

        except Exception as error:

            scene_failures.append({
                "scene": scene,
                "error": str(error)
            })

            print(
                f"Single-scene analysis failed: {scene}: {error}"
            )

    # Group dated scenes by exact grid signature.
    grid_groups = {}
    rejected_scenes = {}

    for scene in eligible:

        if scene not in valid_scenes:
            rejected_scenes[scene] = (
                "Single-scene habitat validation failed."
            )
            continue

        try:

            signature = grid_signature(
                scenes[scene]["ndvi"]
            )

            grid_groups.setdefault(
                signature, []
            ).append(scene)

        except Exception as error:

            rejected_scenes[scene] = str(error)

    # Temporal comparisons.
    results = []
    failures = []

    for group in grid_groups.values():

        for first, second in combinations(group, 2):

            earlier, later = sorted(
                [first, second],
                key=lambda scene: dates[scene]
            )

            if dates[earlier] == dates[later]:
                continue

            try:

                result = analyse_pair(
                    earlier,
                    later,
                    scenes,
                    dates
                )

                results.append(result)

                print(
                    f"Temporal habitat analysis completed: "
                    f"{earlier} -> {later}"
                )

            except Exception as error:

                failures.append({
                    "pair": [earlier, later],
                    "error": str(error)
                })

                print(
                    f"Temporal analysis failed: "
                    f"{earlier} -> {later}: {error}"
                )

    # Reports.
    report = {

        "total_scenes_discovered": len(scenes),

        "scenes_with_dates": len(eligible),

        "scenes_without_dates": missing_dates,

        "single_scene_analyses_completed": len(
            single_scene_results
        ),

        "single_scene_results": single_scene_results,

        "single_scene_failures": scene_failures,

        "scenes_rejected_for_temporal_analysis": (
            rejected_scenes
        ),

        "pairs_processed": len(results),

        "vegetation_threshold": VEGETATION_THRESHOLD,

        "connectivity": 8,

        "patch_definition": (
            "Connected vegetation candidate pixels "
            "using 8-neighbour connectivity."
        ),

        "interpretation_note": (
            "Patch metrics are vegetation-structure proxies. "
            "They do not independently establish ecological "
            "habitat quality, species presence, or fragmentation. "
            "Vegetation candidates are identified using the "
            "provisional NDVI threshold."
        ),

        "area_calculation": (
            "CRS-aware pixel areas: geodesic ellipsoidal geometry "
            "for geographic CRS; affine determinant with CRS "
            "linear-unit conversion for projected CRS."
        ),

        "results": results,

        "failures": failures
    }

    json_path = (
        output_dir / "habitat_analysis_report.json"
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

    single_csv_path = save_single_scene_csv(
        single_scene_results,
        output_dir
    )

    temporal_csv_path = save_temporal_csv(
        results,
        output_dir
    )

    has_results = bool(
        single_scene_results or results
    )

    has_failures = bool(
        scene_failures or failures
    )

    status = (
        "PASS" if has_results and not has_failures
        else "PARTIAL" if has_results or has_failures
        else "SKIPPED"
    )

    return {

        "status": status,

        "report": str(json_path),

        "single_scene_summary": str(
            single_csv_path
        ),

        "temporal_summary": str(
            temporal_csv_path
        ),

        "single_scene_results": single_scene_results,

        "results": results,

        "scene_failures": scene_failures,

        "failures": failures,

        "scenes_without_dates": missing_dates,

        "scenes_rejected": rejected_scenes
    }


# ---------------------------------------------------------
# STANDALONE EXECUTION
# ---------------------------------------------------------

def main():

    scenes = discover_scenes()
    dates = load_dates()

    report = run_habitat_analysis(
        scenes=scenes,
        dates=dates,
        output_dir=OUTPUT_DIR
    )

    print("\nHABITAT ANALYSIS COMPLETED")

    print(
        f"Single-scene analyses: "
        f"{len(report['single_scene_results'])}"
    )

    print(
        f"Temporal pairs processed: "
        f"{len(report['results'])}"
    )

    print(
        f"Scene failures: "
        f"{len(report['scene_failures'])}"
    )

    print(
        f"Pair failures: "
        f"{len(report['failures'])}"
    )

    print(f"Status: {report['status']}")

    print(f"JSON report: {report['report']}")

    print(
        f"Single-scene CSV: "
        f"{report['single_scene_summary']}"
    )

    print(
        f"Temporal CSV: "
        f"{report['temporal_summary']}"
    )


if __name__ == "__main__":
    main()
