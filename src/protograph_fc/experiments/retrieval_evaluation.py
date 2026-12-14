"""Blinded human annotation and channel-specific retrieval diagnostics."""

from __future__ import annotations

import collections
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from protograph_fc.config import evidence_budget
from protograph_fc.science.artifacts import fingerprint
from .attribution import evidence_id

FIELDS = {
    "semantic_relevance": [False, True],
    "verification_utility": [False, True],
    "stance": ["supporting", "refuting", "insufficient"],
    "near_duplicate": [False, True],
}
CHANNELS = ("bm25", "bge_m3", "clip", "hybrid")


def stratified_sample(samples, *, size=200, seed=13):
    if size < 1 or len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("Invalid annotation sample request")
    strata = collections.defaultdict(list)
    for sample in samples:
        strata[(sample.language, sample.label_id)].append(sample)
    rng = random.Random(seed)
    for key in sorted(strata):
        strata[key].sort(key=lambda s: s.sample_id)
        rng.shuffle(strata[key])
    selected = []
    while len(selected) < min(size, len(samples)):
        for key in sorted(strata):
            if strata[key] and len(selected) < min(size, len(samples)):
                selected.append(strata[key].pop())
    return selected


def blinded_annotation(samples, retrieval_by_channel, *, size=200, seed=13, k=None):
    k = evidence_budget() if k is None else evidence_budget({"retrieval": {"top_k": k}})
    selected = stratified_sample(samples, size=size, seed=seed)
    private, items = [], {}
    for sample in selected:
        for channel in CHANNELS:
            if channel == "clip" and not sample.claim_image_paths:
                continue
            for rank, hit in enumerate(
                retrieval_by_channel.get(channel, {}).get(sample.sample_id, [])[:k], 1
            ):
                aid = fingerprint(
                    {"seed": seed, "claim": sample.sample_id, "evidence": evidence_id(hit)}
                )[:24]
                private.append(
                    {
                        "annotation_id": aid,
                        "sample_id": sample.sample_id,
                        "atom_id": evidence_id(hit),
                        "channel": channel,
                        "rank": rank,
                        "language": sample.language,
                        "label_id": sample.label_id,
                    }
                )
                items[aid] = {
                    "annotation_id": aid,
                    "claim": sample.claim_text,
                    "evidence_text": hit.get("text", ""),
                    "evidence_image": hit.get("image_path") or hit.get("image_url"),
                    "claim_images": sample.claim_image_paths,
                    **{field: None for field in FIELDS},
                    "annotator_id": None,
                    "human_annotation": None,
                    "notes": "",
                }
    rows = sorted(
        items.values(), key=lambda r: fingerprint({"order": r["annotation_id"], "seed": seed})
    )
    eligible = {
        channel: [
            s.sample_id
            for s in selected
            if channel != "clip" or any(Path(p).is_file() for p in s.claim_image_paths)
        ]
        for channel in CHANNELS
    }
    return {
        "public_items": rows,
        "private_key": private,
        "selected_sample_ids": [s.sample_id for s in selected],
        "top_k": k,
        "eligible_claims_by_channel": eligible,
        "sampling": {
            "seed": seed,
            "requested_claims": size,
            "actual_claims": len(selected),
            "strategy": "balanced round-robin language x gold-class strata; equal-stratum sampling, not population-unweighted estimate",
        },
        "status": "PENDING_HUMAN_ANNOTATION",
        "fields": FIELDS,
    }


def _annotation_map(rows):
    result = {}
    for row in rows:
        key = row["annotation_id"]
        if key in result or row.get("human_annotation") is not True or not row.get("annotator_id"):
            raise ValueError("Need unique, explicitly human, identified annotations")
        for field, allowed in FIELDS.items():
            if row.get(field) not in allowed or row.get(field) is None:
                raise ValueError("Uncompleted/invalid annotation field: " + field)
        result[key] = row
    return result


def agreement(first, second):
    a, b = _annotation_map(first), _annotation_map(second)
    if set(a) != set(b) or not a:
        raise ValueError("Independent annotation sheets must cover the same nonempty items")
    if any(a[key]["annotator_id"] == b[key]["annotator_id"] for key in a):
        raise ValueError("Independent annotators must differ")
    result, disagreements = {}, []
    for field in FIELDS:
        left, right = ([str(side[key][field]) for key in sorted(a)] for side in (a, b))
        kappa = float(cohen_kappa_score(left, right)) if len(set(left + right)) > 1 else None
        result[field] = {
            "agreement": float(np.mean(np.array(left) == np.array(right))),
            "cohen_kappa": kappa,
            "kappa_status": "UNDEFINED_CONSTANT_CATEGORY" if kappa is None else "COMPUTED",
        }
    for key in sorted(a):
        if any(a[key][field] != b[key][field] for field in FIELDS):
            disagreements.append(
                {
                    "annotation_id": key,
                    "first": a[key],
                    "second": b[key],
                    "adjudicator_id": None,
                    "resolution": None,
                }
            )
    return {"n_items": len(a), "fields": result, "adjudication_queue": disagreements}


def retrieval_metrics(
    private_key, annotations, *, selected_sample_ids, k=None, eligible_claims_by_channel=None
):
    k = evidence_budget() if k is None else evidence_budget({"retrieval": {"top_k": k}})
    if not annotations:
        return {"status": "PENDING_HUMAN_ANNOTATION", "top_k": k, "metrics": None}
    labels = _annotation_map(annotations)
    expected = {r["annotation_id"] for r in private_key}
    if set(labels) != expected:
        return {
            "status": "PENDING_INCOMPLETE_ANNOTATION",
            "annotated": len(set(labels) & expected),
            "required": len(expected),
            "top_k": k,
            "metrics": None,
        }
    channels = {}
    for channel in CHANNELS:
        rows = [r for r in private_key if r["channel"] == channel and r["rank"] <= k]
        if channel == "clip" and eligible_claims_by_channel is None:
            channels[channel] = {
                "status": "PENDING_IMAGE_ELIGIBILITY",
                f"precision_at_{k}": None,
                f"evidence_coverage_at_{k}": None,
                "verification_useful_rate": None,
                "irrelevant_rate": None,
                "near_duplicate_rate": None,
            }
            continue
        claims = (
            sorted(eligible_claims_by_channel[channel])
            if eligible_claims_by_channel
            else sorted(selected_sample_ids)
        )
        by_claim = {
            sid: [labels[r["annotation_id"]] for r in rows if r["sample_id"] == sid]
            for sid in claims
        }
        count = sum(len(v) for v in by_claim.values())
        useful, relevant, irrelevant, duplicate = (
            sum(
                bool(r[field]) if positive else not bool(r[field])
                for values in by_claim.values()
                for r in values
            )
            for field, positive in [
                ("verification_utility", True),
                ("semantic_relevance", True),
                ("semantic_relevance", False),
                ("near_duplicate", True),
            ]
        )
        channels[channel] = {
            "eligible_claims_with_results": len(claims),
            "selected_claims": len(selected_sample_ids),
            "returned_evidence": count,
            f"precision_at_{k}": sum(
                sum(r["semantic_relevance"] for r in values) / k for values in by_claim.values()
            )
            / len(claims)
            if claims
            else None,
            f"evidence_coverage_at_{k}": sum(
                any(r["verification_utility"] for r in values) for values in by_claim.values()
            )
            / len(claims)
            if claims
            else None,
            "verification_useful_rate": useful / count if count else None,
            "semantic_relevance_rate_returned": relevant / count if count else None,
            "irrelevant_rate": irrelevant / count if count else None,
            "near_duplicate_rate": duplicate / count if count else None,
            "estimand": "equal-stratum annotation sample; precision penalizes unfilled K; coverage=at least one useful item, not corpus recall",
        }
    hybrid = [r for r in private_key if r["channel"] == "hybrid" and r["rank"] <= k]
    channel_unique = {}
    for channel in ("bm25", "bge_m3", "clip"):
        pairs = {
            (r["sample_id"], r["atom_id"])
            for r in private_key
            if r["channel"] == channel and r["rank"] <= k
        }
        channel_unique[channel] = {
            f"hybrid_items_also_in_channel_top{k}": sum(
                (r["sample_id"], r["atom_id"]) in pairs for r in hybrid
            ),
            "hybrid_items_total": len(hybrid),
        }
    return {
        "status": "COMPLETED_HUMAN_ANNOTATION",
        "top_k": k,
        "channels": channels,
        "channel_contribution_overlap": channel_unique,
        "downstream_classification": "reported separately; no classification scores inferred from relevance annotations",
    }


def retrieve_channels(retriever_factory, samples, *, k=None):
    """Reuse the physical train-only index, changing only diagnostic channel weights."""
    k = evidence_budget() if k is None else evidence_budget({"retrieval": {"top_k": k}})
    weights = {
        "bm25": {"sparse": 1.0, "dense": 0.0, "visual": 0.0},
        "bge_m3": {"sparse": 0.0, "dense": 1.0, "visual": 0.0},
        "clip": {"sparse": 0.0, "dense": 0.0, "visual": 1.0},
        "hybrid": {"sparse": 0.45, "dense": 0.55, "visual": 0.25},
    }
    output = {}
    for name in CHANNELS:
        retriever = retriever_factory()
        retriever.policy = {**retriever.policy, "weights": weights[name]}
        output[name] = {}
        for sample in samples:
            if name == "clip" and not any(Path(p).is_file() for p in sample.claim_image_paths):
                continue
            # Filter by the contributing channel before truncating to K.
            candidates = sum(retriever.policy.get("candidate_pools", {}).values()) or 1100
            hits = retriever.search_sample(sample, top_k=max(k, candidates))
            channel = {"bm25": "sparse", "bge_m3": "dense", "clip": "visual"}.get(name)
            hits = [h for h in hits if channel is None or channel in h.get("channels", {})]
            output[name][sample.sample_id] = hits[:k]
    return output
