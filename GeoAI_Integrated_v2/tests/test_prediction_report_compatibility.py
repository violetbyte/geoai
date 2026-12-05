import unittest

from src.reporting.generate_final_report import (
    build_prediction_section,
    build_scene_summaries,
    generate_text_summary,
)


class PredictionReportCompatibilityTests(unittest.TestCase):

    def build_pipeline_report(self, statuses):
        return {
            "status": "COMPLETED",
            "scene_count": len(statuses),
            "results": [
                {
                    "scene": f"scene_{index:03d}",
                    "input": f"scene_{index:03d}_features.tif",
                    "output": f"scene_{index:03d}_K4_prediction.tif",
                    "status": status,
                    "valid_pixels": 10,
                    "invalid_pixels": 0,
                    "cluster_pixel_counts": {"1": 10},
                }
                for index, status in enumerate(statuses, start=1)
            ],
        }

    def test_pipeline_success_is_reported_as_pass(self):
        report = self.build_pipeline_report(["SUCCESS"])

        prediction = build_prediction_section(report)

        self.assertEqual(prediction["status"], "PASS")
        self.assertEqual(prediction["scenes_successful"], 1)
        self.assertEqual(prediction["scenes_unknown"], 0)
        self.assertEqual(prediction["scene_results"]["scene_001"]["status"], "SUCCESS")

    def test_pipeline_failure_is_reported_as_fail(self):
        report = self.build_pipeline_report(["FAILED"])

        prediction = build_prediction_section(report)

        self.assertEqual(prediction["status"], "FAIL")
        self.assertEqual(prediction["scenes_failed"], 1)
        self.assertEqual(prediction["scenes_unknown"], 0)
        self.assertEqual(prediction["scene_results"]["scene_001"]["status"], "FAILED")

    def test_all_failed_scenes_are_reported_as_fail(self):
        report = self.build_pipeline_report(
            ["FAILED", "FAILED", "FAILED"]
        )

        prediction = build_prediction_section(report)

        self.assertEqual(prediction["status"], "FAIL")
        self.assertEqual(prediction["scenes_successful"], 0)
        self.assertEqual(prediction["scenes_failed"], 3)
        self.assertEqual(prediction["scenes_unknown"], 0)

    def test_empty_results_with_completed_top_level_status_are_unknown(self):
        for top_level_status in ("COMPLETED", "SUCCESS", "PASS"):
            with self.subTest(status=top_level_status):
                report = self.build_pipeline_report([])
                report["status"] = top_level_status
                report["overall_status"] = top_level_status
                report["scenes_successful"] = 20
                report["scenes_failed"] = 0
                report["scenes_unknown"] = 0

                prediction = build_prediction_section(report)

                self.assertEqual(prediction["status"], "UNKNOWN")
                self.assertEqual(prediction["scenes_successful"], 0)
                self.assertEqual(prediction["scenes_unknown"], 0)
                self.assertEqual(prediction["scene_results"], {})

    def test_scene_results_override_top_level_prediction_counts(self):
        report = self.build_pipeline_report(["SUCCESS", "FAILED"])
        report["status"] = "FAIL"
        report["scene_count"] = 20
        report["scenes_successful"] = 20
        report["scenes_failed"] = 0
        report["scenes_unknown"] = 20

        prediction = build_prediction_section(report)

        self.assertEqual(prediction["status"], "PARTIAL")
        self.assertEqual(prediction["scenes_discovered"], 2)
        self.assertEqual(prediction["scenes_successful"], 1)
        self.assertEqual(prediction["scenes_failed"], 1)
        self.assertEqual(prediction["scenes_unknown"], 0)

    def test_top_level_counts_are_used_when_scene_results_are_unavailable(self):
        report = {
            "status": "COMPLETED",
            "scenes_successful": 0,
            "scenes_failed": 2,
            "scenes_unknown": 0,
        }

        prediction = build_prediction_section(report)

        self.assertEqual(prediction["status"], "FAIL")
        self.assertEqual(prediction["scenes_failed"], 2)

    def test_text_summary_includes_unknown_prediction_count(self):
        report = {
            "report_title": "Environmental report",
            "generated_at": "2026-12-05T00:00:00",
            "pipeline": {},
            "classification": {"model": {}},
            "prediction": {
                "status": "PARTIAL",
                "scenes_successful": 1,
                "scenes_failed": 0,
                "scenes_unknown": 2,
            },
            "scene_summaries": {},
            "temporal_analysis": {"pairs": {}},
            "source_report_status": {},
            "environmental_limitations": [],
            "overall_interpretation": "",
        }

        summary = generate_text_summary(report)

        self.assertIn("Prediction scenes unknown: 2", summary)

    def test_missing_and_unknown_scene_statuses_are_not_successful(self):
        report = self.build_pipeline_report(
            ["SUCCESS", "UNRECOGNIZED", "MISSING"]
        )
        report["results"][2].pop("status")

        prediction = build_prediction_section(report)

        self.assertEqual(prediction["status"], "PARTIAL")
        self.assertEqual(prediction["scenes_successful"], 1)
        self.assertEqual(prediction["scenes_failed"], 0)
        self.assertEqual(prediction["scenes_unknown"], 2)
        self.assertIsNone(
            prediction["scene_results"]["scene_003"]["status"]
        )

    def test_mixed_pipeline_outcomes_are_reported_as_partial(self):
        report = self.build_pipeline_report(["SUCCESS", "FAILED"])

        prediction = build_prediction_section(report)
        scene_summaries = build_scene_summaries(
            {"k4_prediction": report}
        )

        self.assertEqual(prediction["status"], "PARTIAL")
        self.assertEqual(prediction["scenes_successful"], 1)
        self.assertEqual(prediction["scenes_failed"], 1)
        self.assertEqual(prediction["scenes_unknown"], 0)
        self.assertEqual(
            scene_summaries["scene_001"]["prediction"]["status"],
            "SUCCESS",
        )
        self.assertEqual(
            scene_summaries["scene_002"]["prediction"]["status"],
            "FAILED",
        )

    def test_standalone_report_format_remains_supported(self):
        report = {
            "overall_status": "PARTIAL",
            "scenes_successful": 1,
            "scenes_failed": 1,
            "scenes": [
                {
                    "input": "scene_001_features.tif",
                    "status": "SUCCESS",
                },
                {
                    "input": "scene_002_features.tif",
                    "status": "FAILED",
                },
            ],
        }

        prediction = build_prediction_section(report)

        self.assertEqual(prediction["status"], "PARTIAL")
        self.assertEqual(prediction["scenes_successful"], 1)
        self.assertEqual(prediction["scenes_failed"], 1)
        self.assertEqual(prediction["scenes_unknown"], 0)
        self.assertEqual(
            set(prediction["scene_results"]),
            {"scene_001", "scene_002"},
        )


if __name__ == "__main__":
    unittest.main()
