"""Full-system deletion from a frozen evidence set; no retrieval callback exists."""

from __future__ import annotations

import copy
import math
import random

import numpy as np

from protograph_fc.config import evidence_budget
from protograph_fc.science.artifacts import fingerprint
from .statistics import SEEDS, mean_bootstrap, seed_summary
from .statistics import wilson_score_interval


def evidence_id(hit):
    value = hit.get("atom_id")
    if not value:
        raise ValueError("Attribution requires explicit stable evidence atom_id")
    return str(value)


def clean_sample(sample):
    # Clear source evidence so deletion uses only the retained retrieval hits.

    return sample.model_copy(update={"evidence": []}, deep=True)


def _probabilities(output):
    p = np.asarray(output["probabilities"], dtype=float)
    if (
        p.ndim != 1
        or len(p) not in (2, 3)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.isclose(p.sum(), 1)
    ):
        raise ValueError("Invalid full-system probabilities")
    return p


def deletion_sample(sample, hits, predict, *, seed=13, random_permutations=10, top_k=None):
    """predict(sample, retained_hits) must rebuild both graph and verifier inputs.

    LOO is initial marginal influence, never a dynamically recomputed ranking.
    All rankings are fixed from the original set, ties resolve by stable atom ID.
    """
    if random_permutations < 1:
        raise ValueError("Need >=1 random permutations")
    frozen = copy.deepcopy(hits)
    ids = [evidence_id(h) for h in frozen]
    limit = evidence_budget() if top_k is None else evidence_budget({"retrieval": {"top_k": top_k}})
    if len(ids) != len(set(ids)) or len(ids) > limit:
        raise ValueError("Attribution set must be unique and respect the resolved evidence K")
    snapshot = fingerprint(frozen)
    sample = clean_sample(sample)
    original = predict(sample, copy.deepcopy(frozen))
    p = _probabilities(original)
    cls, n = int(np.argmax(p)), len(ids)
    header = {
        "sample_id": sample.sample_id,
        "original_predicted_class": cls,
        "original_probabilities": p.tolist(),
        "original_evidence_ids": ids,
        "original_evidence_fingerprint": snapshot,
        "seed": seed,
        "intervention": "full_system_rebuild_without_retrieval_or_replacement",
        "evidence_count": n,
        "top_k": limit,
    }
    if not n:
        return {**header, "status": "UNAVAILABLE_EMPTY_EVIDENCE", "rankings": {}, "metrics": None}
    beta_ids, beta = original["evidence_ids"], original["beta"]
    if len(beta_ids) != len(beta) or len(set(beta_ids)) != n or set(beta_ids) != set(ids):
        raise ValueError("Beta must align exactly with the original retained evidence IDs")
    if not all(math.isfinite(float(v)) and float(v) >= 0 for v in beta) or not np.isclose(
        sum(beta), 1
    ):
        raise ValueError("Invalid actual pooling weights")
    beta = dict(zip(beta_ids, beta))
    by_id = dict(zip(ids, frozen))
    cache = {tuple(sorted(ids)): p}

    def evaluate(retained):
        key = tuple(sorted(retained))
        if key not in cache:
            # Rebuild graph and verifier inputs from the retained evidence records.

            out = predict(
                clean_sample(sample),
                copy.deepcopy([h for h in frozen if evidence_id(h) in retained]),
            )
            cache[key] = _probabilities(out)
            if cache[key].shape != p.shape:
                raise ValueError("Class space changed under deletion")
        return cache[key]

    influence = {sid: float(p[cls] - evaluate(set(ids) - {sid})[cls]) for sid in ids}
    orders = {
        "retrieval": [
            sorted(
                ids,
                key=lambda sid: (
                    -float(by_id[sid].get("score_fused", by_id[sid].get("score", 0)) or 0),
                    sid,
                ),
            )
        ],
        "beta": [sorted(ids, key=lambda sid: (-float(beta[sid]), sid))],
        "loo_initial": [sorted(ids, key=lambda sid: (-influence[sid], sid))],
        "random": [],
    }
    for permutation in range(random_permutations):
        order = sorted(ids)
        rng = random.Random(
            int(
                fingerprint(
                    {"seed": seed, "sample_id": sample.sample_id, "permutation": permutation}
                )[:16],
                16,
            )
        )
        rng.shuffle(order)
        orders["random"].append(order)
    rankings = {}
    for strategy, permutations in orders.items():
        curves, metrics = [], []
        for order in permutations:
            trajectory = [evaluate(set(ids) - set(order[:r])) for r in range(n + 1)]
            curve = [float(row[cls]) for row in trajectory]
            # Uniform spacing in removed fraction; trapz integral over [0,1].
            auc = float(sum((curve[r] + curve[r + 1]) / (2 * n) for r in range(n)))
            r3 = min(3, n)
            metrics.append(
                {
                    "top1_drop": float(curve[0] - curve[1]),
                    "top3_drop": float(curve[0] - curve[r3]),
                    "flip3": float(int(np.argmax(trajectory[r3])) != cls),
                    "normalized_deletion_auc": auc,
                }
            )
            curves.append(
                {
                    "order": order,
                    "removed_fractions": [r / n for r in range(n + 1)],
                    "original_class_probabilities": curve,
                    "probabilities": [row.tolist() for row in trajectory],
                }
            )
        rankings[strategy] = {
            "curves": curves,
            "permutation_metrics": metrics,
            "metrics": {key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]},
        }
    assert fingerprint(frozen) == snapshot
    return {
        **header,
        "status": "COMPLETED",
        "beta_by_id": beta,
        "initial_loo_influence": influence,
        "rankings": rankings,
        "fewer_than_three": "delete min(3,n); disclose n",
        "unique_system_evaluations": len(cache),
    }


def summarize_deletion(rows, *, bootstrap_seed=13, repetitions=2000):
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Random permutations cannot become independent sample rows")
    valid = [r for r in rows if r["status"] == "COMPLETED"]
    for row in valid:
        validate_deletion_curves(row)
    unexpected = [r for r in rows if r["status"] not in {"COMPLETED", "UNAVAILABLE_EMPTY_EVIDENCE"}]
    return {
        "status": "FAILED_INCOMPLETE" if unexpected else "COMPLETED",
        "n_original_instances": len(rows),
        "n_nonempty_instances": len(valid),
        "n_empty_evidence": len(rows) - len(valid) - len(unexpected),
        "failed_ids": [r["sample_id"] for r in unexpected],
        "coverage": len(valid) / max(1, len(rows)),
        "strategies": {
            strategy: {
                key: mean_bootstrap(
                    [r["rankings"][strategy]["metrics"][key] for r in valid],
                    seed=bootstrap_seed,
                    repetitions=repetitions,
                )
                for key in ("top1_drop", "top3_drop", "flip3", "normalized_deletion_auc")
            }
            for strategy in ("random", "retrieval", "beta", "loo_initial")
        },
        "uncertainty": "resample original instances after averaging their random permutations; conditional on trained seed",
    }


def deletion_confidence_intervals(rows):
    """Appendix D Flip@3 intervals; permutations never inflate the claim count."""
    valid = [r for r in rows if r["status"] == "COMPLETED"]
    for row in valid:
        validate_deletion_curves(row)
    result = {}
    for strategy in ("random", "retrieval", "beta", "loo_initial"):
        values = [r["rankings"][strategy]["metrics"]["flip3"] for r in valid]
        interval = wilson_score_interval(float(np.mean(values)) if values else 0.0, len(values))
        interval.update(
            counting_unit="original_claim",
            averaging="within_claim_random_permutations"
            if strategy == "random"
            else "one_binary_outcome_per_claim",
            binary_observations=all(v in {0.0, 1.0} for v in values),
            interpretation="score-formula approximation for averaged random flip rates"
            if strategy == "random"
            else "binomial score interval conditional on the selected checkpoint",
        )
        if strategy == "random" and valid:
            counts = {len(r["rankings"][strategy]["permutation_metrics"]) for r in valid}
            if len(counts) != 1:
                raise ValueError("Random-order claims must use the same number of permutations")
            interval["permutations_per_claim"] = counts.pop()
            interval["per_permutation_intervals"] = [
                wilson_score_interval(
                    float(
                        np.mean(
                            [
                                r["rankings"][strategy]["permutation_metrics"][i]["flip3"]
                                for r in valid
                            ]
                        )
                    ),
                    len(valid),
                )
                for i in range(interval["permutations_per_claim"])
            ]
        result[strategy] = interval
    return result


def validate_deletion_curves(row):
    ids, n, cls = (
        row["original_evidence_ids"],
        row["evidence_count"],
        row["original_predicted_class"],
    )
    if n != len(ids) or not n or len(set(ids)) != n:
        raise ValueError("Invalid original deletion evidence set")
    if set(row["rankings"]) != {"random", "retrieval", "beta", "loo_initial"}:
        raise ValueError("Incomplete deletion rankings")
    for strategy in row["rankings"].values():
        recomputed = []
        for curve in strategy["curves"]:
            values = np.asarray(curve["probabilities"])
            if (
                len(curve["order"]) != n
                or set(curve["order"]) != set(ids)
                or values.shape != (n + 1, len(row["original_probabilities"]))
                or not np.isfinite(values).all()
                or (values < 0).any()
                or not np.allclose(values.sum(1), 1)
                or not np.allclose(values[0], row["original_probabilities"])
            ):
                raise ValueError("Missing/incompatible deletion trajectory")
            p = values[:, cls]
            if not np.allclose(p, curve["original_class_probabilities"]) or not np.allclose(
                curve["removed_fractions"], np.arange(n + 1) / n
            ):
                raise ValueError("Deletion curve axes/class mismatch")
            recomputed.append(
                {
                    "top1_drop": float(p[0] - p[1]),
                    "top3_drop": float(p[0] - p[min(3, n)]),
                    "flip3": float(int(np.argmax(values[min(3, n)])) != cls),
                    "normalized_deletion_auc": float(
                        sum((p[i] + p[i + 1]) / (2 * n) for i in range(n))
                    ),
                }
            )
        if not recomputed or len(recomputed) != len(strategy["permutation_metrics"]):
            raise ValueError("Missing random permutation results")
        for expected, stored in zip(recomputed, strategy["permutation_metrics"]):
            if any(not np.isclose(expected[k], stored[k], atol=1e-10) for k in expected):
                raise ValueError("Deletion metrics do not match primary curves")
        if any(
            not np.isclose(np.mean([r[k] for r in recomputed]), strategy["metrics"][k], atol=1e-10)
            for k in recomputed[0]
        ):
            raise ValueError("Random permutations were aggregated incorrectly")


def multiseed_deletion(rows_by_seed, *, repetitions=2000):
    normalized = {int(k): v for k, v in rows_by_seed.items()}
    if set(normalized) != set(SEEDS):
        raise ValueError("Five deletion seeds required; missing runs cannot be removed")
    maps = {s: {r["sample_id"]: r for r in rows} for s, rows in normalized.items()}
    ids = set(maps[13])
    for seed, rows in normalized.items():
        if len(maps[seed]) != len(rows) or set(maps[seed]) != ids:
            raise ValueError("Seed/instance attribution pairing mismatch")
        if summarize_deletion(rows, repetitions=2)["status"] != "COMPLETED":
            raise ValueError("Failed deletion instances cannot be silently excluded")
    valid = sorted(sid for sid in ids if all(maps[s][sid]["status"] == "COMPLETED" for s in SEEDS))
    if any(len({maps[s][sid]["status"] for s in SEEDS}) > 1 for sid in ids):
        raise ValueError("Evidence availability differs across matched seeds")
    output = {}
    for strategy in ("random", "retrieval", "beta", "loo_initial"):
        output[strategy] = {}
        for metric in ("top1_drop", "top3_drop", "flip3", "normalized_deletion_auc"):
            values = {
                s: [maps[s][sid]["rankings"][strategy]["metrics"][metric] for sid in valid]
                for s in SEEDS
            }
            output[strategy][metric] = {
                "seed_variability": seed_summary({s: float(np.mean(v)) for s, v in values.items()})
                if valid
                else None,
                "conditional_instance_uncertainty": mean_bootstrap(
                    [float(np.mean([values[s][i] for s in SEEDS])) for i in range(len(valid))],
                    repetitions=repetitions,
                ),
            }
    return {
        "n_original_instances": len(ids),
        "n_nonempty_instances": len(valid),
        "n_seeds": 5,
        "strategies": output,
        "estimand": "mean fixed-seed deletion metric; instance bootstrap keeps five models paired",
    }
