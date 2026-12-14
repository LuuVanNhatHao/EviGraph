"""Strict paired evaluation. Seed variability and instance uncertainty stay separate."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

SEEDS = (13, 44, 123, 256, 2024)


def validate_predictions(rows, *, classes, expected_ids=None):
    if classes not in (2, 3) or not rows:
        raise ValueError("Need nonempty predictions for a declared 2/3-class task")
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)) or (expected_ids is not None and set(ids) != set(expected_ids)):
        raise ValueError("Missing/duplicate/unexpected prediction IDs")
    for row in rows:
        p = np.asarray(row["probabilities"], dtype=float)
        if (
            p.shape != (classes,)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or not np.isclose(p.sum(), 1, atol=1e-6)
        ):
            raise ValueError("Invalid task probabilities")
        if row["label_id"] not in range(classes) or row["predicted_label_id"] != int(np.argmax(p)):
            raise ValueError("Invalid label or prediction is not probability argmax")
    return sorted(rows, key=lambda r: r["sample_id"])


def classification_metrics(rows, classes):
    rows = validate_predictions(rows, classes=classes)
    y, pred = ([r[k] for r in rows] for k in ("label_id", "predicted_label_id"))
    report = classification_report(
        y, pred, labels=list(range(classes)), output_dict=True, zero_division=0
    )
    return {
        "n": len(rows),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(
            f1_score(y, pred, labels=list(range(classes)), average="macro", zero_division=0)
        ),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(classes))).tolist(),
        "class_counts": {str(c): y.count(c) for c in range(classes)},
    }


def seed_summary(values, *, expected=SEEDS):
    normalized = {int(k): float(v) for k, v in values.items()}
    if set(normalized) != set(expected) or not np.isfinite(list(normalized.values())).all():
        raise ValueError("Every declared seed must succeed; failed/missing seeds cannot be dropped")
    array = np.array([normalized[s] for s in expected])
    return {
        "per_seed": normalized,
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)),
        "n_seeds": len(array),
    }


def paired_seed_difference(a, b):
    seed_summary(a)
    seed_summary(b)
    delta = {s: float(a.get(s, a.get(str(s)))) - float(b.get(s, b.get(str(s)))) for s in SEEDS}
    summary = seed_summary(delta)
    # Student t_0.975,df=4; fixed five-seed protocol. This is seed uncertainty.
    half = 2.7764451051977987 * summary["sample_std"] / np.sqrt(5)
    return {
        **summary,
        "mean_t95_ci": [summary["mean"] - half, summary["mean"] + half],
        "estimand": "mean paired seed effect",
    }


def factorial(cells):
    if set(cells) != {"11", "10", "01", "00"}:
        raise ValueError("Need all four factorial cells")
    arrays = {k: {int(s): float(v) for s, v in values.items()} for k, values in cells.items()}
    for values in arrays.values():
        seed_summary(values)
    formulas = {
        "weighting_at_pooling_on": lambda a, b, c, d: a - c,
        "pooling_at_weighting_on": lambda a, b, c, d: a - b,
        "interaction": lambda a, b, c, d: a - b - c + d,
        "weighting_marginal": lambda a, b, c, d: ((a - c) + (b - d)) / 2,
        "pooling_marginal": lambda a, b, c, d: ((a - b) + (c - d)) / 2,
    }
    output = {}
    for name, fn in formulas.items():
        summary = seed_summary(
            {s: fn(*(arrays[k][s] for k in ("11", "10", "01", "00"))) for s in SEEDS}
        )
        half = 2.7764451051977987 * summary["sample_std"] / np.sqrt(5)
        summary["mean_t95_ci"] = [summary["mean"] - half, summary["mean"] + half]
        output[name] = summary
    return output


def paired_bootstrap(a, b, *, classes, repetitions=2000, seed=13, groups=None):
    """Conditional instance CI of average-seed Macro-F1(A)-Macro-F1(B).

    One common instance/group resample is reused across models AND all seeds.
    Seeds are fixed, never flattened into independent copies of test instances.
    """
    if set(map(int, a)) != set(SEEDS) or set(map(int, b)) != set(SEEDS) or repetitions < 2:
        raise ValueError("Need paired five-seed predictions and >=2 resamples")
    get = lambda mapping, s: mapping[s] if s in mapping else mapping[str(s)]  # noqa: E731
    left = [validate_predictions(get(a, s), classes=classes) for s in SEEDS]
    ids = [r["sample_id"] for r in left[0]]
    right = [validate_predictions(get(b, s), classes=classes, expected_ids=ids) for s in SEEDS]
    for rows in left + right:
        if [r["sample_id"] for r in rows] != ids or [r["label_id"] for r in rows] != [
            r["label_id"] for r in left[0]
        ]:
            raise ValueError("Pairing/ground-truth mismatch")
    if groups is not None and (set(groups) != set(ids) or any(not v for v in groups.values())):
        raise ValueError("Group assignments must cover every paired instance")
    units = (
        [[i] for i in range(len(ids))]
        if groups is None
        else [
            [i for i, sid in enumerate(ids) if groups[sid] == g]
            for g in sorted(set(groups.values()))
        ]
    )
    rng = np.random.default_rng(seed)

    def effect(indices):
        differences = []
        for lrows, rrows in zip(left, right):
            y = [lrows[i]["label_id"] for i in indices]
            left_pred = [lrows[i]["predicted_label_id"] for i in indices]
            right_pred = [rrows[i]["predicted_label_id"] for i in indices]
            differences.append(
                f1_score(
                    y, left_pred, labels=list(range(classes)), average="macro", zero_division=0
                )
                - f1_score(
                    y, right_pred, labels=list(range(classes)), average="macro", zero_division=0
                )
            )
        return float(np.mean(differences))

    draws = [
        effect([i for u in rng.integers(len(units), size=len(units)) for i in units[u]])
        for _ in range(repetitions)
    ]
    return {
        "estimate": effect(list(range(len(ids)))),
        "percentile95_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "n_instances": len(ids),
        "n_resampling_units": len(units),
        "n_seeds": 5,
        "repetitions": repetitions,
        "seed": seed,
        "estimand": "average fixed-seed Macro-F1 difference; conditional instance/group uncertainty",
        "limitation": "not joint seed-and-instance uncertainty; percentile intervals; few groups limit reliability",
    }


def mean_bootstrap(values, *, seed=13, repetitions=2000):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return {"status": "UNAVAILABLE", "n": 0}
    rng = np.random.default_rng(seed)
    estimates = [
        values[rng.integers(len(values), size=len(values))].mean() for _ in range(repetitions)
    ]
    return {
        "mean": float(values.mean()),
        "percentile95_ci": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "n": len(values),
        "seed": seed,
    }


def wilson_score_interval(proportion, n, *, z=1.96):
    """Wilson score bounds with the manuscript's z=1.96 and original-instance N.

    A fractional rate is accepted for permutation-averaged Flip@3. The caller
    must disclose that this is a score-formula approximation, not a binomial
    count interval, and retain the instance-bootstrap sensitivity estimate.
    """
    import math

    if type(n) is not int or n < 0:
        raise ValueError("Wilson N must be a nonnegative integer counting original instances")
    if not n:
        return {"status": "UNAVAILABLE", "n": 0, "method": "wilson_score", "z": z}
    if not math.isfinite(float(proportion)) or not 0 <= proportion <= 1:
        raise ValueError("Wilson proportion must be finite and lie in [0,1]")
    if not math.isfinite(float(z)) or z <= 0:
        raise ValueError("Wilson z must be finite and positive")
    p = float(proportion)
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return {
        "status": "COMPUTED",
        "method": "wilson_score",
        "z": float(z),
        "n": n,
        "mean": p,
        "effective_successes": p * n,
        "ci95": [max(0.0, center - radius), min(1.0, center + radius)],
    }
