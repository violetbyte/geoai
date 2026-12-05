
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.analysis.change_detection import (
    read_common_mask,
    run_change_detection,
)


class ChangeDetectionTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.scene_root = self.root / "scenes"
        self.mask_root = self.root / "masks"
        self.output_root = self.root / "outputs"

        self.scene_root.mkdir()
        self.mask_root.mkdir()

        self.transform = from_origin(
            500000,
            2200000,
            10,
            10
        )

        self.crs = "EPSG:32645"

        self.valid_indices = np.array(
            [
                [0.2, 0.3],
                [0.4, 0.5]
            ],
            dtype=np.float32
        )

        self.valid_mask = np.array(
            [
                [1, 1],
                [1, 1]
            ],
            dtype=np.uint8
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    # -----------------------------------------------------
    # TEST RASTER CREATION
    # -----------------------------------------------------

    def write_raster(
        self,
        path,
        data,
        dtype,
        nodata,
        transform=None,
        crs=None
    ):

        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        profile = {
            "driver": "GTiff",
            "height": data.shape[0],
            "width": data.shape[1],
            "count": 1,
            "dtype": dtype,
            "crs": crs or self.crs,
            "transform": transform or self.transform,
            "nodata": nodata,
        }

        with rasterio.open(
            path,
            "w",
            **profile
        ) as dst:
            dst.write(data.astype(dtype), 1)

        return path

    def create_scene(
        self,
        scene,
        mask=None,
        transform=None
    ):
        """Create a test scene with NDVI, NDWI and quality mask."""

        scene_dir = self.scene_root / scene
        mask_dir = self.mask_root / scene

        scene_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        mask_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        ndvi = self.valid_indices.copy()
        ndwi = self.valid_indices.copy() * 0.5

        self.write_raster(
            scene_dir / "NDVI.tif",
            ndvi,
            "float32",
            np.nan,
            transform
        )

        self.write_raster(
            scene_dir / "NDWI.tif",
            ndwi,
            "float32",
            np.nan,
            transform
        )

        if mask is None:
            mask = self.valid_mask.copy()

        self.write_raster(
            mask_dir / "common_valid_mask.tif",
            mask,
            "uint8",
            0,
            transform
        )

        return {
            "ndvi": scene_dir / "NDVI.tif",
            "ndwi": scene_dir / "NDWI.tif",
            "mask": mask_dir / "common_valid_mask.tif"
        }

    # -----------------------------------------------------
    # MASK HANDLING
    # -----------------------------------------------------

    def test_common_mask_respects_nodata(self):

        mask_path = self.root / "test_mask.tif"

        mask = np.array(
            [
                [1, 0],
                [1, 0]
            ],
            dtype=np.uint8
        )

        self.write_raster(
            mask_path,
            mask,
            "uint8",
            0
        )

        valid = read_common_mask(mask_path)

        expected = np.array(
            [
                [True, False],
                [True, False]
            ]
        )

        np.testing.assert_array_equal(
            valid,
            expected
        )

    # -----------------------------------------------------
    # ALL-PAIRS COMPARISON
    # -----------------------------------------------------

    def test_all_unique_pairs_are_attempted(self):

        scenes = {
            "scene_a": self.create_scene("scene_a"),
            "scene_b": self.create_scene("scene_b"),
            "scene_c": self.create_scene("scene_c"),
        }

        dates = {
            "scene_a": "2025-10-22",
            "scene_b": "2025-11-10",
            "scene_c": "2025-11-15",
        }

        report = run_change_detection(
            scenes=scenes,
            dates=dates,
            output_dir=self.output_root
        )

        accounting = report["comparison_accounting"]

        self.assertEqual(
            accounting["total_possible_pairs"],
            3
        )

        self.assertEqual(
            accounting["attempted_pairs"],
            3
        )

        self.assertEqual(
            accounting["successful_pairs"],
            3
        )

        self.assertEqual(
            accounting["failed_pairs"],
            0
        )

        self.assertEqual(
            accounting["excluded_pairs"],
            0
        )

        self.assertEqual(
            report["status"],
            "PASS"
        )

    # -----------------------------------------------------
    # MISSING ACQUISITION DATE
    # -----------------------------------------------------

    def test_scene_without_date_is_reported(self):

        scenes = {
            "scene_a": self.create_scene("scene_a"),
            "scene_b": self.create_scene("scene_b"),
        }

        dates = {
            "scene_a": "2025-10-22",
        }

        report = run_change_detection(
            scenes=scenes,
            dates=dates,
            output_dir=self.output_root
        )

        self.assertEqual(
            report["scenes_without_dates"],
            ["scene_b"]
        )

        self.assertEqual(
            report["summary"]["scenes_without_dates"],
            1
        )

        self.assertEqual(
            report["status"],
            "PARTIAL"
        )

        self.assertEqual(
            report["comparison_accounting"]["attempted_pairs"],
            0
        )

    # -----------------------------------------------------
    # DUPLICATE ACQUISITION DATES
    # -----------------------------------------------------

    def test_duplicate_dates_are_excluded(self):

        scenes = {
            "scene_a": self.create_scene("scene_a"),
            "scene_b": self.create_scene("scene_b"),
        }

        dates = {
            "scene_a": "2025-10-22",
            "scene_b": "2025-10-22",
        }

        report = run_change_detection(
            scenes=scenes,
            dates=dates,
            output_dir=self.output_root
        )

        self.assertEqual(
            len(report["duplicate_dates"]),
            1
        )

        self.assertEqual(
            report["comparison_accounting"]["attempted_pairs"],
            0
        )

        self.assertEqual(
            report["comparison_accounting"]["excluded_pairs"],
            1
        )

        self.assertEqual(
            report["excluded_pairs"][0]["reason"],
            "DUPLICATE_ACQUISITION_DATE"
        )

        self.assertEqual(
            report["status"],
            "PARTIAL"
        )

    # -----------------------------------------------------
    # INCOMPATIBLE SPATIAL GRIDS
    # -----------------------------------------------------

    def test_incompatible_grids_are_reported(self):

        scenes = {
            "scene_a": self.create_scene("scene_a"),

            "scene_b": self.create_scene(
                "scene_b",
                transform=from_origin(
                    500100,
                    2200000,
                    10,
                    10
                )
            ),
        }

        dates = {
            "scene_a": "2025-10-22",
            "scene_b": "2025-11-10",
        }

        report = run_change_detection(
            scenes=scenes,
            dates=dates,
            output_dir=self.output_root
        )

        self.assertEqual(
            report["comparison_accounting"]["total_possible_pairs"],
            1
        )

        self.assertEqual(
            report["comparison_accounting"]["attempted_pairs"],
            0
        )

        self.assertEqual(
            report["comparison_accounting"]["excluded_pairs"],
            1
        )

        self.assertEqual(
            report["excluded_pairs"][0]["reason"],
            "INCOMPATIBLE_SPATIAL_GRIDS"
        )

        self.assertEqual(
            report["status"],
            "PARTIAL"
        )

    # -----------------------------------------------------
    # PAIR FAILURE HANDLING
    # -----------------------------------------------------

    def test_pair_with_no_common_valid_pixels_is_failed(self):

        invalid_mask = np.zeros(
            (2, 2),
            dtype=np.uint8
        )

        scenes = {
            "scene_a": self.create_scene("scene_a"),
            "scene_b": self.create_scene(
                "scene_b",
                mask=invalid_mask
            ),
        }

        dates = {
            "scene_a": "2025-10-22",
            "scene_b": "2025-11-10",
        }

        report = run_change_detection(
            scenes=scenes,
            dates=dates,
            output_dir=self.output_root
        )

        accounting = report["comparison_accounting"]

        self.assertEqual(
            accounting["attempted_pairs"],
            1
        )

        self.assertEqual(
            accounting["successful_pairs"],
            0
        )

        self.assertEqual(
            accounting["failed_pairs"],
            1
        )

        self.assertEqual(
            report["status"],
            "PARTIAL"
        )

        self.assertIn(
            "No common valid pixels",
            report["failures"][0]["error"]
        )

    # -----------------------------------------------------
    # REPORT GENERATION
    # -----------------------------------------------------

    def test_reports_are_generated(self):

        scenes = {
            "scene_a": self.create_scene("scene_a"),
            "scene_b": self.create_scene("scene_b"),
        }

        dates = {
            "scene_a": "2025-10-22",
            "scene_b": "2025-11-10",
        }

        report = run_change_detection(
            scenes=scenes,
            dates=dates,
            output_dir=self.output_root
        )

        json_path = (
            self.output_root
            / "change_detection_report.json"
        )

        csv_path = (
            self.output_root
            / "change_detection_summary.csv"
        )

        self.assertTrue(json_path.exists())
        self.assertTrue(csv_path.exists())

        self.assertEqual(
            report["status"],
            "PASS"
        )

    # -----------------------------------------------------
    # PIPELINE INTEGRATION
    # -----------------------------------------------------

    def test_pipeline_style_invocation(self):
        """
        Verify the same argument pattern used by src/pipeline.py.

        The pipeline supplies:
        - scene_dirs
        - dates
        - mask_root
        - output_dir
        """

        self.create_scene("scene_a")
        self.create_scene("scene_b")

        scene_dirs = [
            self.scene_root / "scene_a",
            self.scene_root / "scene_b",
        ]

        dates = {
            "scene_a": "2025-10-22",
            "scene_b": "2025-11-10",
        }

        report = run_change_detection(
            scene_dirs=scene_dirs,
            dates=dates,
            mask_root=self.mask_root,
            output_dir=self.output_root,
        )

        self.assertEqual(
            report["status"],
            "PASS"
        )

        accounting = report["comparison_accounting"]

        self.assertEqual(
            accounting["total_possible_pairs"],
            1
        )

        self.assertEqual(
            accounting["attempted_pairs"],
            1
        )

        self.assertEqual(
            accounting["successful_pairs"],
            1
        )

        self.assertEqual(
            accounting["failed_pairs"],
            0
        )

        self.assertTrue(
            (
                self.output_root
                / "change_detection_report.json"
            ).exists()
        )

        self.assertTrue(
            (
                self.output_root
                / "change_detection_summary.csv"
            ).exists()
        )


if __name__ == "__main__":
    unittest.main()
