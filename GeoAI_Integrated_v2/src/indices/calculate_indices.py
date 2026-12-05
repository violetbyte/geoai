
from pathlib import Path
import json

import numpy as np
import rasterio


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "indices"
REPORT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"

SUPPORTED_EXTENSIONS = {".tif", ".tiff"}

EPSILON = 1e-8


# ---------------------------------------------------------
# BAND DISCOVERY
# ---------------------------------------------------------

def find_band_file(scene_folder, band_name):

    scene_folder = Path(scene_folder)

    matches = [
        path for path in scene_folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and path.stem.upper() == band_name.upper()
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {band_name} raster "
            f"in {scene_folder}; found {len(matches)}"
        )

    return matches[0]


# ---------------------------------------------------------
# READ BAND
# ---------------------------------------------------------

def read_band(file_path):

    with rasterio.open(file_path) as src:

        data = src.read(1, masked=True)

        values = np.asarray(
            data.filled(np.nan),
            dtype=np.float32
        )

        metadata = src.profile.copy()

        grid = {
            "width": src.width,
            "height": src.height,
            "crs": src.crs,
            "transform": src.transform
        }

    return values, metadata, grid


# ---------------------------------------------------------
# CHECK GRID ALIGNMENT
# ---------------------------------------------------------

def check_grids(grids):

    if not grids:
        raise ValueError("No raster grids provided.")

    reference = grids[0]

    for candidate in grids[1:]:

        if (
            candidate["width"] != reference["width"]
            or candidate["height"] != reference["height"]
            or candidate["crs"] != reference["crs"]
            or not candidate["transform"].almost_equals(
                reference["transform"]
            )
        ):
            raise ValueError(
                "Input bands do not share the same spatial grid."
            )


# ---------------------------------------------------------
# CALCULATE SPECTRAL INDEX
# ---------------------------------------------------------

def calculate_normalized_difference(
    first_band,
    second_band
):

    if first_band.shape != second_band.shape:
        raise ValueError("Input bands have different dimensions.")

    valid = (
        np.isfinite(first_band)
        & np.isfinite(second_band)
    )

    denominator = first_band + second_band

    valid &= np.abs(denominator) > EPSILON

    result = np.full(
        first_band.shape,
        np.nan,
        dtype=np.float32
    )

    np.divide(
        first_band - second_band,
        denominator,
        out=result,
        where=valid
    )

    valid &= np.isfinite(result)

    result[~valid] = np.nan

    return result, valid


# ---------------------------------------------------------
# SAVE INDEX
# ---------------------------------------------------------

def save_index(
    index_name,
    values,
    valid_mask,
    reference_metadata,
    output_path
):

    profile = reference_metadata.copy()

    profile.update({
        "driver": "GTiff",
        "count": 1,
        "dtype": "float32",
        "nodata": np.nan,
        "compress": "deflate",
        "predictor": 3
    })

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as dst:

        dst.write(values.astype(np.float32), 1)

        dst.write_mask(
            valid_mask.astype(np.uint8) * 255
        )

        dst.set_band_description(1, index_name)


# ---------------------------------------------------------
# INDEX STATISTICS
# ---------------------------------------------------------

def calculate_statistics(values, valid_mask):

    valid_values = values[valid_mask]

    if valid_values.size == 0:
        raise ValueError(
            "No valid index pixels were produced."
        )

    return {
        "valid_pixels": int(valid_values.size),
        "minimum": float(np.min(valid_values)),
        "maximum": float(np.max(valid_values)),
        "mean": float(np.mean(valid_values)),
        "median": float(np.median(valid_values)),
        "standard_deviation": float(np.std(valid_values)),
        "percentile_2": float(
            np.percentile(valid_values, 2)
        ),
        "percentile_98": float(
            np.percentile(valid_values, 98)
        ),
        "outside_expected_range": int(
            np.count_nonzero(
                (valid_values < -1.0001)
                | (valid_values > 1.0001)
            )
        )
    }


# ---------------------------------------------------------
# PROCESS ONE SCENE
# ---------------------------------------------------------

def process_scene(scene_folder, output_root=None):

    scene_folder = Path(scene_folder)

    if output_root is None:
        output_root = OUTPUT_DIR

    output_root = Path(output_root)

    print("\n" + "=" * 55)
    print(f"Processing: {scene_folder.name}")
    print("=" * 55)

    required_bands = {
        "B03": find_band_file(scene_folder, "B03"),
        "B04": find_band_file(scene_folder, "B04"),
        "B08": find_band_file(scene_folder, "B08")
    }

    band_data = {}
    band_metadata = {}
    grids = []

    for band_name, file_path in required_bands.items():

        values, metadata, grid = read_band(file_path)

        band_data[band_name] = values
        band_metadata[band_name] = metadata

        grids.append(grid)

    check_grids(grids)

    reference_metadata = band_metadata["B08"]

    # NDVI = (B08 - B04) / (B08 + B04)
    ndvi, ndvi_valid = calculate_normalized_difference(
        band_data["B08"],
        band_data["B04"]
    )

    # NDWI = (B03 - B08) / (B03 + B08)
    ndwi, ndwi_valid = calculate_normalized_difference(
        band_data["B03"],
        band_data["B08"]
    )

    scene_output = output_root / scene_folder.name

    ndvi_path = scene_output / "NDVI.tif"
    ndwi_path = scene_output / "NDWI.tif"

    save_index(
        "NDVI",
        ndvi,
        ndvi_valid,
        reference_metadata,
        ndvi_path
    )

    save_index(
        "NDWI",
        ndwi,
        ndwi_valid,
        reference_metadata,
        ndwi_path
    )

    results = {
        "NDVI": calculate_statistics(
            ndvi,
            ndvi_valid
        ),
        "NDWI": calculate_statistics(
            ndwi,
            ndwi_valid
        )
    }

    print("\nNDVI:")
    print(results["NDVI"])

    print("\nNDWI:")
    print(results["NDWI"])

    print(f"\nSaved: {ndvi_path}")
    print(f"Saved: {ndwi_path}")

    return {
        "scene": scene_folder.name,
        "status": "SUCCESS",
        "output_directory": str(scene_output),
        "indices": results
    }


# ---------------------------------------------------------
# PROCESS MULTIPLE SCENES
# ---------------------------------------------------------

def run_index_calculation(
    scene_dirs=None,
    input_dir=None,
    output_dir=None,
    report_dir=None
):

    input_dir = Path(input_dir or INPUT_DIR)
    output_dir = Path(output_dir or OUTPUT_DIR)
    report_dir = Path(report_dir or REPORT_DIR)

    if scene_dirs is None:

        if not input_dir.exists():
            raise FileNotFoundError(
                f"Aligned input directory not found: {input_dir}"
            )

        scene_dirs = sorted(
            folder for folder in input_dir.iterdir()
            if folder.is_dir()
        )

    else:
        scene_dirs = sorted(
            (Path(folder) for folder in scene_dirs),
            key=lambda path: path.name
        )

    if not scene_dirs:
        raise RuntimeError("No scenes available for index calculation.")

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    failures = {}

    print("\nSPECTRAL INDEX CALCULATION")
    print("=" * 55)
    print(f"Discovered scenes: {len(scene_dirs)}")

    for scene_folder in scene_dirs:

        try:
            results[scene_folder.name] = process_scene(
                scene_folder,
                output_root=output_dir
            )

        except Exception as error:

            failures[scene_folder.name] = str(error)

            print(
                f"\nFAILED: {scene_folder.name}: {error}"
            )

    final_report = {
        "total_scenes": len(scene_dirs),
        "successful_scenes": len(results),
        "failed_scenes": len(failures),
        "results": results,
        "failures": failures
    }

    report_path = report_dir / "spectral_indices_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_report,
            file,
            indent=4
        )

    print("\nINDEX CALCULATION SUMMARY")
    print("=" * 55)

    print(f"Total scenes: {len(scene_dirs)}")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failures)}")
    print(f"Report: {report_path}")

    return final_report


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    run_index_calculation()


if __name__ == "__main__":
    main()
