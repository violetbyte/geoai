
import json
import re
from pathlib import Path

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALIGNED_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"
INDICES_DIR = PROJECT_ROOT / "data" / "processed" / "indices"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dataset_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "suspicious_pixel_report.json"

BANDS = ["B02", "B03", "B04", "B08"]

EPSILON = 1e-6
INDEX_TOLERANCE = 1e-6
MAX_SAMPLES = 20


def find_raster(folder, identifier):

    pattern = re.compile(
        rf"(?<![A-Z0-9]){re.escape(identifier)}(?![A-Z0-9])",
        re.IGNORECASE
    )

    matches = [
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".tif", ".tiff"}
        and pattern.search(path.stem)
    ]

    if len(matches) > 1:
        raise ValueError(
            f"Multiple {identifier} files found in {folder}"
        )

    return matches[0] if matches else None


def read_raster(path):

    with rasterio.open(path) as src:

        masked = src.read(1, masked=True)

        data = masked.astype(np.float64).filled(np.nan)

        valid = (
            np.isfinite(data)
            & ~np.ma.getmaskarray(masked)
        )

        metadata = {
            "transform": src.transform,
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "nodata": (
                float(src.nodata)
                if src.nodata is not None
                else None
            ),
        }

    return data, valid, metadata


def get_samples(mask, transform, crs):

    positions = np.argwhere(mask)[:MAX_SAMPLES]

    samples = []

    for row, col in positions:

        x, y = rasterio.transform.xy(
            transform,
            int(row),
            int(col)
        )

        samples.append({
            "row": int(row),
            "column": int(col),
            "x": float(x),
            "y": float(y),
            "crs": crs,
        })

    return samples


def inspect_scene(scene_dir):

    scene_name = scene_dir.name
    aligned_dir = ALIGNED_DIR / scene_name

    if not aligned_dir.exists():
        raise FileNotFoundError(
            f"Aligned folder missing: {aligned_dir}"
        )

    band_data = {}
    band_valid = {}
    band_metadata = {}

    for band in BANDS:

        path = find_raster(aligned_dir, band)

        if path is None:
            raise FileNotFoundError(
                f"{band} missing from {scene_name}"
            )

        data, valid, metadata = read_raster(path)

        band_data[band] = data
        band_valid[band] = valid
        band_metadata[band] = metadata

    reference = band_metadata["B08"]

    for band in BANDS:

        metadata = band_metadata[band]

        same_grid = (
            metadata["width"] == reference["width"]
            and metadata["height"] == reference["height"]
            and metadata["crs"] == reference["crs"]
            and np.allclose(
                tuple(metadata["transform"]),
                tuple(reference["transform"]),
                rtol=0,
                atol=1e-9
            )
        )

        if not same_grid:
            raise ValueError(
                f"{band} does not match the B08 grid."
            )

    b08 = band_data["B08"]
    b08_valid = band_valid["B08"]

    b08_zero = (
        b08_valid
        & (np.abs(b08) <= EPSILON)
    )

    band_statistics = {}

    for band in BANDS:

        data = band_data[band]
        valid = band_valid[band]
        values = data[valid]

        band_statistics[band] = {
            "valid_pixels": int(values.size),
            "zero_or_near_zero_pixels": int(
                np.count_nonzero(
                    valid & (np.abs(data) <= EPSILON)
                )
            ),
            "negative_pixels": int(
                np.count_nonzero(valid & (data < 0))
            ),
            "above_one_pixels": int(
                np.count_nonzero(valid & (data > 1.0))
            ),
            "minimum": (
                float(np.min(values))
                if values.size else None
            ),
            "maximum": (
                float(np.max(values))
                if values.size else None
            ),
        }

    index_results = {}

    for index_name in ["NDVI", "NDWI"]:

        index_path = find_raster(
            scene_dir,
            index_name
        )

        if index_path is None:
            raise FileNotFoundError(
                f"{index_name} missing in {scene_name}"
            )

        index_data, index_valid, index_meta = read_raster(
            index_path
        )

        if (
            index_meta["width"] != reference["width"]
            or index_meta["height"] != reference["height"]
            or index_meta["crs"] != reference["crs"]
            or not np.allclose(
                tuple(index_meta["transform"]),
                tuple(reference["transform"]),
                rtol=0,
                atol=1e-9
            )
        ):
            raise ValueError(
                f"{index_name} grid does not match source bands."
            )

        if index_name == "NDVI":
            exact_mask = (
                index_valid
                & np.isclose(
                    index_data,
                    -1.0,
                    atol=INDEX_TOLERANCE,
                    rtol=0
                )
            )
        else:
            exact_mask = (
                index_valid
                & np.isclose(
                    index_data,
                    1.0,
                    atol=INDEX_TOLERANCE,
                    rtol=0
                )
            )

        index_results[index_name] = {
            "exact_extreme_pixels": int(
                np.count_nonzero(exact_mask)
            ),
            "overlap_with_B08_zero_pixels": int(
                np.count_nonzero(exact_mask & b08_zero)
            ),
            "extreme_pixel_samples": get_samples(
                exact_mask,
                reference["transform"],
                reference["crs"]
            ),
        }

    return {
        "band_statistics": band_statistics,
        "B08_zero_pixel_count": int(
            np.count_nonzero(b08_zero)
        ),
        "B08_zero_pixel_samples": get_samples(
            b08_zero,
            reference["transform"],
            reference["crs"]
        ),
        "index_extreme_pixels": index_results,
    }


def main():

    scenes = sorted(
        folder for folder in INDICES_DIR.iterdir()
        if folder.is_dir()
    )

    report = {
        "total_scenes": len(scenes),
        "successful_scenes": 0,
        "failed_scenes": 0,
        "results": {},
        "failures": {},
    }

    for scene_dir in scenes:

        scene_name = scene_dir.name

        print(f"\nInspecting {scene_name}")

        try:

            result = inspect_scene(scene_dir)

            report["results"][scene_name] = result
            report["successful_scenes"] += 1

            print(
                "  B08 zero pixels:",
                result["B08_zero_pixel_count"]
            )

            for index_name, index_result in (
                result["index_extreme_pixels"].items()
            ):

                print(
                    f"  {index_name} exact extremes:",
                    index_result["exact_extreme_pixels"]
                )

                print(
                    "    Overlap with B08 zero pixels:",
                    index_result[
                        "overlap_with_B08_zero_pixels"
                    ]
                )

        except Exception as error:

            report["failed_scenes"] += 1
            report["failures"][scene_name] = str(error)

            print("  FAILED:", error)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 45)
    print("SUSPICIOUS PIXEL INSPECTION COMPLETED")
    print("=" * 45)

    print("Total scenes:", report["total_scenes"])
    print("Successful scenes:", report["successful_scenes"])
    print("Failed scenes:", report["failed_scenes"])
    print("Report:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
