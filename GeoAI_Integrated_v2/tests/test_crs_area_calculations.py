import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rasterio
from pyproj import CRS, Geod
from rasterio.transform import Affine

from src.analysis.area_calculations import (
    pixel_area_hectares,
    row_pixel_areas,
)
from src.analysis.calculate_change_areas import (
    analyse_pair as analyse_change_pair,
    calculate_area,
    run_change_area_analysis,
)
from src.analysis.habitat_analysis import run_habitat_analysis


def write_raster(path, array, crs, transform, nodata=None):

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=array.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as destination:
        destination.write(array, 1)


def expected_geographic_pixel_area(transform, row, crs):

    ellipsoid = crs.ellipsoid
    geod = Geod(
        a=ellipsoid.semi_major_metre,
        b=ellipsoid.semi_minor_metre,
    )
    corners = [
        transform @ (0, row),
        transform @ (1, row),
        transform @ (1, row + 1),
        transform @ (0, row + 1),
    ]
    area, _ = geod.polygon_area_perimeter(
        [point[0] for point in corners],
        [point[1] for point in corners],
    )
    return abs(area) / 10000.0


class CRSAreaCalculationTests(unittest.TestCase):

    def test_epsg_4326_area_is_geodesic_and_varies_by_row(self):
        crs = CRS.from_epsg(4326)
        transform = Affine(0.01, 0, -80, 0, -0.01, 2)

        areas = row_pixel_areas(
            transform,
            2,
            crs,
            width=2,
        )

        self.assertAlmostEqual(
            areas[0],
            expected_geographic_pixel_area(transform, 0, crs),
            places=8,
        )
        self.assertAlmostEqual(
            areas[1],
            expected_geographic_pixel_area(transform, 1, crs),
            places=8,
        )
        self.assertNotAlmostEqual(areas[0], areas[1], places=5)
        self.assertGreater(areas[0], 1.0)

    def test_geographic_area_uses_the_crs_ellipsoid(self):
        crs = CRS.from_proj4(
            "+proj=longlat +R=6371000 +no_defs +type=crs"
        )
        transform = Affine(0.1, 0, 0, 0, -0.1, 1)

        area = pixel_area_hectares(transform, 0, crs)
        expected = expected_geographic_pixel_area(
            transform,
            0,
            crs,
        )
        wgs84_expected = expected_geographic_pixel_area(
            transform,
            0,
            CRS.from_epsg(4326),
        )

        self.assertAlmostEqual(area, expected, places=7)
        self.assertNotAlmostEqual(area, wgs84_expected, places=2)

    def test_utm_projected_pixel_area_is_converted_to_hectares(self):
        areas = row_pixel_areas(
            Affine(30, 0, 500000, 0, -30, 3000000),
            2,
            CRS.from_epsg(32645),
            width=3,
        )

        np.testing.assert_allclose(areas, [0.09, 0.09])

    def test_non_metre_projected_units_are_converted(self):
        crs = CRS.from_epsg(2263)
        transform = Affine(100, 0, 0, 0, -100, 0)
        expected = (
            100 * 100
            * crs.axis_info[0].unit_conversion_factor
            * crs.axis_info[1].unit_conversion_factor
            / 10000
        )

        self.assertAlmostEqual(
            pixel_area_hectares(transform, 0, crs),
            expected,
            places=10,
        )

    def test_rotated_projected_grid_uses_affine_determinant(self):
        transform = Affine(30, 5, 500000, 2, -20, 3000000)

        area = pixel_area_hectares(
            transform,
            0,
            CRS.from_epsg(32645),
        )

        self.assertAlmostEqual(area, 0.061)

    def test_missing_crs_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "CRS is missing"):
            calculate_area(
                np.ones((1, 1), dtype=bool),
                Affine(1, 0, 0, 0, -1, 1),
            )

    def test_invalid_crs_and_linear_unit_metadata_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid raster CRS"):
            row_pixel_areas(
                Affine(1, 0, 0, 0, -1, 1),
                1,
                "not-a-valid-crs",
            )

        axes = [
            SimpleNamespace(
                direction="east",
                unit_name="unsupported unit",
                unit_conversion_factor=None,
            ),
            SimpleNamespace(
                direction="north",
                unit_name="unsupported unit",
                unit_conversion_factor=None,
            ),
        ]
        unsupported_crs = SimpleNamespace(
            is_geographic=False,
            is_projected=True,
            axis_info=axes,
        )

        with patch(
            "src.analysis.area_calculations.CRS.from_user_input",
            return_value=unsupported_crs,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Unsupported CRS linear unit",
            ):
                row_pixel_areas(
                    Affine(1, 0, 0, 0, -1, 1),
                    1,
                    "unsupported-unit-crs",
                )

        axes[0].unit_conversion_factor = 1.0
        axes[1].unit_conversion_factor = 0.3048

        with patch(
            "src.analysis.area_calculations.CRS.from_user_input",
            return_value=unsupported_crs,
        ):
            with self.assertRaisesRegex(ValueError, "inconsistent linear units"):
                row_pixel_areas(
                    Affine(1, 0, 0, 0, -1, 1),
                    1,
                    "inconsistent-unit-crs",
                )

    def test_rotated_geographic_grid_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Rotated or skewed"):
            row_pixel_areas(
                Affine(0.01, 0.001, -80, 0, -0.01, 2),
                2,
                CRS.from_epsg(4326),
                width=2,
            )

    def test_habitat_metrics_use_projected_area_and_keep_8_connectivity(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            scene = "projected_scene"
            transform = Affine(30, 0, 500000, 0, -30, 3000000)
            ndvi_path = root / "NDVI.tif"
            mask_path = root / "mask.tif"
            write_raster(
                ndvi_path,
                np.array([[0.3, 0.1], [0.1, 0.3]], dtype=np.float32),
                CRS.from_epsg(32645),
                transform,
                nodata=-9999.0,
            )
            write_raster(
                mask_path,
                np.ones((2, 2), dtype=np.uint8),
                CRS.from_epsg(32645),
                transform,
            )

            result = run_habitat_analysis(
                scenes={
                    scene: {
                        "ndvi": ndvi_path,
                        "mask": mask_path,
                    }
                },
                dates={},
                output_dir=root / "reports",
            )

            metrics = result["single_scene_results"][0][
                "habitat_metrics"
            ]
            self.assertEqual(metrics["valid_area_ha"], 0.36)
            self.assertEqual(
                metrics["vegetation_candidate_area_ha"],
                0.18,
            )
            self.assertEqual(metrics["vegetation_coverage_percent"], 50.0)
            self.assertEqual(metrics["patch_count"], 1)
            self.assertEqual(metrics["largest_patch_area_ha"], 0.18)
            self.assertEqual(metrics["mean_patch_area_ha"], 0.18)
            self.assertEqual(metrics["patch_density_per_1000_ha"], 2777.7778)

            with open(result["report"], "r", encoding="utf-8") as file:
                report = json.load(file)
            self.assertIn("CRS-aware pixel areas", report["area_calculation"])

    def test_habitat_metrics_use_row_wise_geographic_area(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            scene = "geographic_scene"
            crs = CRS.from_epsg(4326)
            transform = Affine(0.01, 0, -80, 0, -0.01, 40)
            ndvi_path = root / "NDVI.tif"
            mask_path = root / "mask.tif"
            write_raster(
                ndvi_path,
                np.array([[0.3, 0.1], [0.1, 0.3]], dtype=np.float32),
                crs,
                transform,
                nodata=-9999.0,
            )
            write_raster(
                mask_path,
                np.ones((2, 2), dtype=np.uint8),
                crs,
                transform,
            )

            result = run_habitat_analysis(
                scenes={
                    scene: {
                        "ndvi": ndvi_path,
                        "mask": mask_path,
                    }
                },
                dates={},
                output_dir=root / "reports",
            )

            metrics = result["single_scene_results"][0][
                "habitat_metrics"
            ]
            row_areas = [
                expected_geographic_pixel_area(transform, row, crs)
                for row in range(2)
            ]

            self.assertAlmostEqual(
                metrics["valid_area_ha"],
                round(2 * sum(row_areas), 4),
            )
            self.assertAlmostEqual(
                metrics["vegetation_candidate_area_ha"],
                round(sum(row_areas), 4),
            )
            self.assertEqual(metrics["patch_count"], 1)
            self.assertNotAlmostEqual(
                row_areas[0],
                row_areas[1],
                places=5,
            )

    def test_temporal_habitat_area_change_for_matching_utm_scenes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            crs = CRS.from_epsg(32645)
            transform = Affine(30, 0, 500000, 0, -30, 3000000)
            scenes = {}

            scene_values = {
                "scene_earlier": np.array(
                    [[0.3, 0.1], [0.1, 0.3]],
                    dtype=np.float32,
                ),
                "scene_later": np.array(
                    [[0.3, 0.3], [0.1, 0.3]],
                    dtype=np.float32,
                ),
            }

            for scene, values in scene_values.items():
                scene_dir = root / scene
                scene_dir.mkdir()
                ndvi_path = scene_dir / "NDVI.tif"
                mask_path = scene_dir / "mask.tif"

                write_raster(
                    ndvi_path,
                    values,
                    crs,
                    transform,
                    nodata=-9999.0,
                )
                write_raster(
                    mask_path,
                    np.ones((2, 2), dtype=np.uint8),
                    crs,
                    transform,
                )
                scenes[scene] = {
                    "ndvi": ndvi_path,
                    "mask": mask_path,
                }

            result = run_habitat_analysis(
                scenes=scenes,
                dates={
                    "scene_earlier": "2026-01-01",
                    "scene_later": "2026-01-11",
                },
                output_dir=root / "reports",
            )

            self.assertEqual(result["status"], "PASS")
            self.assertEqual(len(result["results"]), 1)
            self.assertEqual(result["failures"], [])
            self.assertEqual(result["scene_failures"], [])

            temporal = result["results"][0]
            self.assertEqual(temporal["earlier_scene"], "scene_earlier")
            self.assertEqual(temporal["later_scene"], "scene_later")
            self.assertEqual(temporal["days_between"], 10)
            self.assertEqual(
                temporal["earlier"]["vegetation_candidate_area_ha"],
                0.18,
            )
            self.assertEqual(
                temporal["later"]["vegetation_candidate_area_ha"],
                0.27,
            )
            self.assertEqual(
                temporal["change"]["vegetation_area_change_ha"],
                0.09,
            )

            earlier_metrics = temporal["earlier"]
            later_metrics = temporal["later"]
            self.assertEqual(earlier_metrics["valid_area_ha"], 0.36)
            self.assertEqual(later_metrics["valid_area_ha"], 0.36)
            self.assertEqual(
                earlier_metrics["vegetation_coverage_percent"],
                50.0,
            )
            self.assertEqual(
                later_metrics["vegetation_coverage_percent"],
                75.0,
            )
            self.assertEqual(earlier_metrics["patch_count"], 1)
            self.assertEqual(later_metrics["patch_count"], 1)
            self.assertEqual(
                earlier_metrics["largest_patch_area_ha"],
                0.18,
            )
            self.assertEqual(
                later_metrics["largest_patch_area_ha"],
                0.27,
            )
            self.assertEqual(
                earlier_metrics["mean_patch_area_ha"],
                0.18,
            )
            self.assertEqual(
                later_metrics["mean_patch_area_ha"],
                0.27,
            )

    def test_change_area_projected_thresholds_and_nodata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pair_dir = root / "scene_a_to_scene_b"
            pair_dir.mkdir()
            crs = CRS.from_epsg(32645)
            transform = Affine(30, 0, 500000, 0, -30, 3000000)
            ndvi = np.array(
                [[-0.5, 0.5], [-0.8, -9999.0]],
                dtype=np.float32,
            )
            ndwi = np.array(
                [[-0.3, 0.3], [0.0, -9999.0]],
                dtype=np.float32,
            )
            write_raster(
                pair_dir / "NDVI_change.tif",
                ndvi,
                crs,
                transform,
                nodata=-9999.0,
            )
            write_raster(
                pair_dir / "NDWI_change.tif",
                ndwi,
                crs,
                transform,
                nodata=-9999.0,
            )

            with contextlib.redirect_stdout(io.StringIO()):
                report = run_change_area_analysis(
                    pair_dirs=[pair_dir],
                    output_dir=root / "reports",
                    thresholds={"NDVI": 0.5, "NDWI": 0.3},
                )

            result = report["results"][0]
            self.assertEqual(result["valid_comparison_area_ha"], 0.27)
            self.assertEqual(result["vegetation_decrease_area_ha"], 0.18)
            self.assertEqual(result["vegetation_increase_area_ha"], 0.09)
            self.assertEqual(result["water_index_decrease_area_ha"], 0.09)
            self.assertEqual(result["water_index_increase_area_ha"], 0.09)
            self.assertIn("CRS-aware", report["calculation_method"])
            self.assertEqual(report["failure_count"], 0)

    def test_change_area_geographic_calculation_is_row_wise_geodesic(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pair_dir = root / "geographic_pair"
            pair_dir.mkdir()
            crs = CRS.from_epsg(4326)
            transform = Affine(0.01, 0, -80, 0, -0.01, 40)
            ndvi = np.array(
                [[-0.5, 0.5], [-0.8, -9999.0]],
                dtype=np.float32,
            )
            ndwi = np.array(
                [[-0.3, 0.3], [0.0, -9999.0]],
                dtype=np.float32,
            )
            write_raster(
                pair_dir / "NDVI_change.tif",
                ndvi,
                crs,
                transform,
                nodata=-9999.0,
            )
            write_raster(
                pair_dir / "NDWI_change.tif",
                ndwi,
                crs,
                transform,
                nodata=-9999.0,
            )

            result = analyse_change_pair(
                pair_dir,
                {"NDVI": 0.5, "NDWI": 0.3},
            )
            row_areas = [
                expected_geographic_pixel_area(transform, row, crs)
                for row in range(2)
            ]

            self.assertAlmostEqual(
                result["valid_comparison_area_ha"],
                round(2 * row_areas[0] + row_areas[1], 4),
            )
            self.assertAlmostEqual(
                result["vegetation_decrease_area_ha"],
                round(row_areas[0] + row_areas[1], 4),
            )
            self.assertAlmostEqual(
                result["vegetation_increase_area_ha"],
                round(row_areas[0], 4),
            )
            self.assertFalse(
                math.isclose(row_areas[0], row_areas[1])
            )


if __name__ == "__main__":
    unittest.main()
