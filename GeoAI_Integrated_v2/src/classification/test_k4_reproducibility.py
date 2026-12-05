
from pathlib import Path
import json

import joblib
import numpy as np
import rasterio

from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "normalized_features"
)

REFERENCE_MODEL_PATH = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4"
    / "k4_kmeans_model.joblib"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "classification"
    / "experiments" / "k4"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "k4_reproducibility_report.json"
)

CLUSTER_COUNT = 4

TRAIN_SAMPLES_PER_SCENE = 10000
TEST_SAMPLES_PER_SCENE = 5000

RANDOM_SEEDS = [7, 21, 84, 123, 2026]

EVALUATION_SEED = 999


def load_scene_samples(path, rng):

    with rasterio.open(path) as src:

        features = src.read().astype(np.float32)

        valid_mask = (
            (src.dataset_mask() > 0)
            & np.all(np.isfinite(features), axis=0)
        )

        valid_indices = np.flatnonzero(
            valid_mask.ravel()
        )

        if len(valid_indices) == 0:
            raise ValueError(
                f"No valid pixels found: {path.name}"
            )

        training_count = min(
            TRAIN_SAMPLES_PER_SCENE,
            len(valid_indices)
        )

        testing_count = min(
            TEST_SAMPLES_PER_SCENE,
            len(valid_indices)
        )

        required_count = min(
            len(valid_indices),
            training_count + testing_count
        )

        selected = rng.choice(
            valid_indices,
            size=required_count,
            replace=False
        )

        train_indices = selected[:training_count]
        test_indices = selected[training_count:]

        flattened = features.reshape(
            features.shape[0], -1
        ).T

        train_data = flattened[train_indices]
        test_data = flattened[test_indices]

        if len(test_data) == 0:
            raise ValueError(
                f"Insufficient valid pixels for evaluation: "
                f"{path.name}"
            )

        return train_data, test_data


def align_cluster_labels(reference, candidate):

    confusion = np.zeros(
        (CLUSTER_COUNT, CLUSTER_COUNT),
        dtype=np.int64
    )

    np.add.at(
        confusion,
        (reference, candidate),
        1
    )

    rows, columns = linear_sum_assignment(
        -confusion
    )

    mapping = {
        int(candidate_id): int(reference_id)
        for reference_id, candidate_id
        in zip(rows, columns)
    }

    aligned = np.array(
        [mapping[int(value)] for value in candidate],
        dtype=np.int64
    )

    return aligned, mapping, confusion


def main():

    if not REFERENCE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Reference model not found: "
            f"{REFERENCE_MODEL_PATH}"
        )

    reference_model = joblib.load(
        REFERENCE_MODEL_PATH
    )

    if not hasattr(reference_model, "predict"):
        raise TypeError(
            "Saved reference model does not support predict()."
        )

    if not hasattr(reference_model, "cluster_centers_"):
        raise TypeError(
            "Expected a fitted K-Means model."
        )

    if reference_model.n_clusters != CLUSTER_COUNT:
        raise ValueError(
            "Reference model does not have four clusters."
        )

    feature_files = sorted(
        INPUT_DIR.glob("*_features.tif")
    )

    if not feature_files:
        raise FileNotFoundError(
            f"No normalized feature rasters found in {INPUT_DIR}"
        )

    evaluation_rng = np.random.default_rng(
        EVALUATION_SEED
    )

    scene_samples = {}
    training_samples = []

    for path in feature_files:

        scene_name = path.stem.replace(
            "_features", ""
        )

        try:

            train_data, test_data = load_scene_samples(
                path,
                evaluation_rng
            )

            training_samples.append(train_data)

            scene_samples[scene_name] = test_data

            print(
                f"Loaded {scene_name}: "
                f"training={len(train_data)}, "
                f"evaluation={len(test_data)}"
            )

        except Exception as error:

            print(
                f"Skipped {scene_name}: {error}"
            )

    if not training_samples or not scene_samples:
        raise RuntimeError(
            "No usable scene samples were collected."
        )

    combined_training = np.concatenate(
        training_samples,
        axis=0
    )

    reference_predictions = {}
    evaluation_data = []
    evaluation_scene_names = []

    for scene_name, data in scene_samples.items():

        predictions = reference_model.predict(data)

        reference_predictions[scene_name] = predictions

        evaluation_data.append(data)

        evaluation_scene_names.extend(
            [scene_name] * len(data)
        )

    all_reference = np.concatenate(
        list(reference_predictions.values())
    )

    all_evaluation = np.concatenate(
        evaluation_data,
        axis=0
    )

    results = {}

    for seed in RANDOM_SEEDS:

        print(f"\nTesting random seed: {seed}")

        try:

            model = clone(reference_model)

            model.set_params(
                random_state=seed
            )

            model.fit(combined_training)

            candidate_predictions = model.predict(
                all_evaluation
            )

            aligned, mapping, confusion = (
                align_cluster_labels(
                    all_reference,
                    candidate_predictions
                )
            )

            overall_agreement = float(
                np.mean(
                    all_reference == aligned
                ) * 100
            )

            overall_ari = float(
                adjusted_rand_score(
                    all_reference,
                    candidate_predictions
                )
            )

            per_scene = {}

            offset = 0

            for scene_name, reference in (
                reference_predictions.items()
            ):

                count = len(reference)

                candidate = candidate_predictions[
                    offset:offset + count
                ]

                aligned_scene = aligned[
                    offset:offset + count
                ]

                per_scene[scene_name] = {
                    "agreement_percentage": round(
                        float(
                            np.mean(
                                reference == aligned_scene
                            ) * 100
                        ),
                        4
                    ),
                    "adjusted_rand_index": round(
                        float(
                            adjusted_rand_score(
                                reference, candidate
                            )
                        ),
                        6
                    )
                }

                offset += count

            results[str(seed)] = {
                "status": "success",
                "overall_agreement_percentage": round(
                    overall_agreement, 4
                ),
                "overall_adjusted_rand_index": round(
                    overall_ari, 6
                ),
                "candidate_to_reference_mapping": {
                    str(key): value
                    for key, value in mapping.items()
                },
                "confusion_matrix": confusion.tolist(),
                "per_scene": per_scene
            }

            print(
                f"Agreement: {overall_agreement:.4f}%"
            )

            print(
                f"Adjusted Rand Index: {overall_ari:.6f}"
            )

        except Exception as error:

            results[str(seed)] = {
                "status": "failed",
                "error": str(error)
            }

            print(f"Failed: {error}")

    successful = [
        result
        for result in results.values()
        if result["status"] == "success"
    ]

    agreements = [
        result["overall_agreement_percentage"]
        for result in successful
    ]

    report = {
        "cluster_count": CLUSTER_COUNT,
        "reference_model": str(
            REFERENCE_MODEL_PATH
        ),
        "training_samples": int(
            len(combined_training)
        ),
        "evaluation_samples": int(
            len(all_evaluation)
        ),
        "random_seeds": RANDOM_SEEDS,
        "successful_experiments": len(successful),
        "failed_experiments": (
            len(results) - len(successful)
        ),
        "mean_agreement_percentage": (
            round(float(np.mean(agreements)), 4)
            if agreements else None
        ),
        "minimum_agreement_percentage": (
            round(float(np.min(agreements)), 4)
            if agreements else None
        ),
        "maximum_agreement_percentage": (
            round(float(np.max(agreements)), 4)
            if agreements else None
        ),
        "results": results,
        "limitations": [
            "Agreement is measured against the existing K=4 model",
            "Cluster identities are matched before calculating agreement",
            "Evaluation uses sampled pixels, not every pixel",
            "Reproducibility does not establish land-cover accuracy",
            "The reference model is not modified"
        ]
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nK=4 REPRODUCIBILITY EXPERIMENT COMPLETED")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(results) - len(successful)}")
    print(
        "Mean agreement:",
        report["mean_agreement_percentage"]
    )
    print(f"Report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
