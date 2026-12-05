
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
    OUTPUT_DIR / "k4_tolerance_experiment.json"
)

TOLERANCE_VALUES = [
    0.0,
    0.0001,
    0.001,
    0.01
]

SEEDS = [
    11, 29, 57, 101, 202,
    303, 404, 505, 606, 707
]

N_CLUSTERS = 4
N_INIT = 20
BATCH_SIZE = 4096
MAX_ITER = 100
MAX_NO_IMPROVEMENT = 10
REASSIGNMENT_RATIO = 0.01

TRAIN_SAMPLES_PER_SCENE = 10000
TEST_SAMPLES_PER_SCENE = 5000

SAMPLE_SEED = 999


def load_samples(path, rng):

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
            raise ValueError("No valid pixels")

        train_count = min(
            TRAIN_SAMPLES_PER_SCENE,
            len(valid_indices)
        )

        test_count = min(
            TEST_SAMPLES_PER_SCENE,
            len(valid_indices) - train_count
        )

        selected = rng.choice(
            valid_indices,
            size=train_count + test_count,
            replace=False
        )

        train_indices = selected[:train_count]
        test_indices = selected[train_count:]

        flattened = features.reshape(
            features.shape[0], -1
        ).T

        return (
            flattened[train_indices],
            flattened[test_indices]
        )


def align_predictions(reference, candidate):

    confusion = np.zeros(
        (N_CLUSTERS, N_CLUSTERS),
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

    return np.array([
        mapping[int(value)]
        for value in candidate
    ])


def summarize(runs):

    successful = [
        result for result in runs.values()
        if result["status"] == "success"
    ]

    if not successful:
        return {"successful_runs": 0}

    agreements = [
        result["agreement_percentage"]
        for result in successful
    ]

    aris = [
        result["adjusted_rand_index"]
        for result in successful
    ]

    inertias = [
        result["inertia"]
        for result in successful
    ]

    iterations = [
        result["iterations"]
        for result in successful
    ]

    return {
        "successful_runs": len(successful),
        "mean_agreement": round(
            float(np.mean(agreements)), 4
        ),
        "minimum_agreement": round(
            float(np.min(agreements)), 4
        ),
        "maximum_agreement": round(
            float(np.max(agreements)), 4
        ),
        "mean_ari": round(
            float(np.mean(aris)), 6
        ),
        "mean_inertia": round(
            float(np.mean(inertias)), 4
        ),
        "mean_iterations": round(
            float(np.mean(iterations)), 2
        )
    }


def main():

    reference_model = joblib.load(
        REFERENCE_MODEL_PATH
    )

    if reference_model.n_clusters != N_CLUSTERS:
        raise ValueError("Reference model must have K=4")

    feature_files = sorted(
        INPUT_DIR.glob("*_features.tif")
    )

    if not feature_files:
        raise FileNotFoundError(
            f"No feature files found in {INPUT_DIR}"
        )

    rng = np.random.default_rng(SAMPLE_SEED)

    training_samples = []
    evaluation_samples = []

    print("LOADING FIXED DATASET SAMPLES")
    print("-" * 55)

    for path in feature_files:

        train, test = load_samples(path, rng)

        if len(test) == 0:
            raise ValueError(
                f"Insufficient evaluation samples: {path.name}"
            )

        training_samples.append(train)
        evaluation_samples.append(test)

        print(
            f"{path.stem}: "
            f"training={len(train)}, "
            f"evaluation={len(test)}"
        )

    training_data = np.concatenate(
        training_samples, axis=0
    )

    evaluation_data = np.concatenate(
        evaluation_samples, axis=0
    )

    reference_predictions = reference_model.predict(
        evaluation_data
    )

    results = {}
    summaries = {}

    print("\nTOLERANCE EXPERIMENT")
    print("=" * 65)

    for tolerance in TOLERANCE_VALUES:

        tolerance_key = str(tolerance)

        results[tolerance_key] = {}

        print(f"\nTOLERANCE: {tolerance}")
        print("-" * 55)

        for seed in SEEDS:

            print(f"\nSeed: {seed}")

            try:

                model = clone(reference_model)

                model.set_params(
                    init="k-means++",
                    n_init=N_INIT,
                    batch_size=BATCH_SIZE,
                    max_iter=MAX_ITER,
                    max_no_improvement=MAX_NO_IMPROVEMENT,
                    reassignment_ratio=REASSIGNMENT_RATIO,
                    tol=tolerance,
                    random_state=seed
                )

                model.fit(training_data)

                candidate = model.predict(
                    evaluation_data
                )

                aligned = align_predictions(
                    reference_predictions,
                    candidate
                )

                agreement = float(
                    np.mean(
                        reference_predictions == aligned
                    ) * 100
                )

                ari = float(
                    adjusted_rand_score(
                        reference_predictions,
                        candidate
                    )
                )

                counts = np.bincount(
                    candidate,
                    minlength=N_CLUSTERS
                )

                results[tolerance_key][str(seed)] = {
                    "status": "success",
                    "agreement_percentage": round(
                        agreement, 4
                    ),
                    "adjusted_rand_index": round(
                        ari, 6
                    ),
                    "inertia": float(model.inertia_),
                    "iterations": int(model.n_iter_),
                    "cluster_counts": counts.tolist()
                }

                print(f"Agreement: {agreement:.4f}%")
                print(f"ARI: {ari:.6f}")
                print(f"Inertia: {model.inertia_:.4f}")
                print(f"Iterations: {model.n_iter_}")
                print(f"Cluster counts: {counts.tolist()}")

            except Exception as error:

                results[tolerance_key][str(seed)] = {
                    "status": "failed",
                    "error": str(error)
                }

                print(f"FAILED: {error}")

        summaries[tolerance_key] = summarize(
            results[tolerance_key]
        )

    report = {
        "n_clusters": N_CLUSTERS,
        "tolerance_values": TOLERANCE_VALUES,
        "seeds": SEEDS,
        "n_init": N_INIT,
        "batch_size": BATCH_SIZE,
        "max_iter": MAX_ITER,
        "max_no_improvement": MAX_NO_IMPROVEMENT,
        "reassignment_ratio": REASSIGNMENT_RATIO,
        "training_samples": len(training_data),
        "evaluation_samples": len(evaluation_data),
        "summary": summaries,
        "results": results,
        "limitations": [
            "Agreement is measured against the existing reference model",
            "ARI measures partition similarity, not environmental accuracy",
            "All experiments use identical fixed training and evaluation samples",
            "Tolerance can affect stopping behavior",
            "The reference model remains unchanged"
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

        json.dump(report, file, indent=4)

    print("\nTOLERANCE EXPERIMENT COMPLETED")
    print("=" * 65)

    for tolerance, values in summaries.items():

        print(f"\nTolerance: {tolerance}")

        for key, value in values.items():
            print(f"{key}: {value}")

    print(f"\nReport: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
