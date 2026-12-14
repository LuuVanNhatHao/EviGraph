"""Filtered-test inference and disclosed supplementary integrity interventions."""

from __future__ import annotations

import collections
import copy
import random

from protograph_fc.science.artifacts import fingerprint
from protograph_fc.science.features import normalized_text
from protograph_fc.science.overlap import Components
from .statistics import classification_metrics


def filtered_subsets(
    samples, audit, *, threshold_provenance, event_definition=None, require_human_validation=False
):
    if not threshold_provenance or threshold_provenance.get("selection_partition") not in {
        "train",
        "val",
        "development",
        "predeclared_manuscript",
    }:
        raise ValueError("Overlap thresholds require recorded non-test provenance")
    by_id = {s.sample_id: s for s in samples}
    if len(by_id) != len(samples) or audit["samples"] != len(samples):
        raise ValueError("Audit/source sample identity mismatch")
    ids = sorted(by_id)
    position = {sid: i for i, sid in enumerate(ids)}
    signals = {
        "original": set(),
        "image_deduplicated": {"exact_image_sha256", "perceptual_image"},
        "semantic_deduplicated": {"exact_normalized_text", "semantic_near_duplicate"},
        "cross_lingual_deduplicated": {
            "provided_translation_group",
            "cross_lingual_semantic_candidate",
        },
        "event_disjoint": {"provided_event_id"},
        "shared_document_excluded": {"shared_fact_check_document"},
    }
    if require_human_validation:
        signals["semantic_deduplicated"] = {"validated_semantic_duplicate"}
        signals["cross_lingual_deduplicated"] = {"validated_cross_lingual_duplicate"}
        signals["event_disjoint"] = {"validated_event_identity"}
    combined_names = {"image_deduplicated", "semantic_deduplicated", "event_disjoint"}
    output, all_removed = {}, set()
    original = [s for s in samples if s.split == "test"]
    for name, criteria in signals.items():
        blocked = (
            name in {"semantic_deduplicated", "cross_lingual_deduplicated"}
            and audit.get("semantic_status") != "EXECUTED"
        )
        blocked = blocked or (
            not require_human_validation
            and name == "event_disjoint"
            and (
                not event_definition
                or not event_definition.get("justification")
                or any(
                    not s.metadata.get("scientific_contract", {}).get("event_id") for s in samples
                )
            )
        )
        if require_human_validation and name in {
            "semantic_deduplicated",
            "cross_lingual_deduplicated",
            "event_disjoint",
        }:
            kind = "event" if name == "event_disjoint" else "semantic"
            verified = (
                audit.get("equivalence_validation", {}).get(kind, {}).get("status") == "VERIFIED"
            )
            calibration = audit.get("threshold_validation", {})
            calibrated = (
                calibration.get("event_validation", {}).get("status") == "VERIFIED"
                if kind == "event"
                else (
                    calibration.get("registered_thresholds", {})
                    .get("cosine_threshold", {})
                    .get("status")
                    == "VERIFIED"
                    and (
                        len({s.language for s in samples}) < 2
                        or calibration.get("registered_thresholds", {})
                        .get("cross_lingual_cosine_threshold", {})
                        .get("status")
                        == "VERIFIED"
                    )
                )
            )
            blocked = blocked or not verified or not calibrated
        if blocked:
            output[name] = {
                "status": "BLOCKED",
                "reason": "Missing justified identities, complete human pair validation, development calibration or semantic vectors",
                "metrics": None,
            }
            continue
        components = Components(len(ids))
        for edge in audit["edges"]:
            if edge["left"] not in position or edge["right"] not in position:
                raise ValueError("Audit edge refers to an unknown sample")
            if edge["signal"] in criteria:
                components.union(position[edge["left"]], position[edge["right"]])
        seen = {
            components.find(position[s.sample_id]) for s in samples if s.split in {"train", "val"}
        }
        removed = (
            {s.sample_id for s in original if components.find(position[s.sample_id]) in seen}
            if criteria
            else set()
        )
        if name in combined_names:
            all_removed |= removed
        output[name] = subset_report(original, removed, criteria, threshold_provenance)
        output[name]["equivalence_validation_required"] = require_human_validation
        if name == "image_deduplicated":
            output[name]["missing_image_ids"] = audit.get("missing_image_ids", [])
            output[name]["image_coverage_status"] = (
                "PARTIAL" if audit.get("missing_image_ids") else "COMPLETE"
            )
    output["combined_overlap_excluded"] = subset_report(
        original,
        all_removed,
        set.union(*(signals[n] for n in combined_names)),
        threshold_provenance,
    )
    output["combined_overlap_excluded"]["combined_criteria"] = sorted(combined_names)
    if any(output[n]["status"] == "BLOCKED" for n in combined_names):
        output["combined_overlap_excluded"].update(
            status="BLOCKED",
            reason="All requested criteria must be available; partial union is diagnostic only",
        )
    return output


def subset_report(original, removed, criteria, provenance):
    retained = [s for s in original if s.sample_id not in removed]
    return {
        "status": "PENDING_INFERENCE",
        "criteria": sorted(criteria),
        "threshold_provenance": provenance,
        "removed_ids": sorted(removed),
        "retained_ids": sorted(s.sample_id for s in retained),
        "remaining_count": len(retained),
        "original_count": len(original),
        "coverage": len(retained) / max(1, len(original)),
        "languages": dict(collections.Counter(s.language for s in retained)),
        "classes": dict(collections.Counter(s.label_id for s in retained)),
        "independently_trained_disjoint": False,
    }


def evaluate_subsets(reports, predictions, *, classes):
    lookup = {r["sample_id"]: r for r in predictions}
    result = copy.deepcopy(reports)
    for name, report in result.items():
        if report["status"] == "BLOCKED":
            continue
        if not set(report["retained_ids"]).issubset(lookup):
            raise ValueError("Missing compatible original-test predictions")
        rows = [lookup[sid] for sid in report["retained_ids"]]
        report.update(
            status="COMPLETED" if rows else "UNAVAILABLE_EMPTY_SUBSET",
            metrics=classification_metrics(rows, classes) if rows else None,
            inference_reuse="exact subset of validated unchanged original predictions/checkpoint",
        )
    return result


def language_slices(samples, predictions, classes):
    lookup = {r["sample_id"]: r for r in predictions}
    result = {}
    for language in sorted({s.language for s in samples}):
        ids = [s.sample_id for s in samples if s.language == language]
        if not set(ids).issubset(lookup):
            raise ValueError("Missing slice predictions")
        result[language] = {
            "sample_ids": sorted(ids),
            "metrics": classification_metrics([lookup[sid] for sid in ids], classes),
            "identity": "slice of unified bilingual model; no aligned monolingual advantage claimed",
        }
    return result


def intervene(sample, hits, kind, *, seed=13, training_documents=None, event_definition=None):
    sample, hits = sample.model_copy(deep=True), copy.deepcopy(hits)
    if kind == "duplicate_filtered":
        seen, kept = {normalized_text(sample.claim_text)}, []
        for hit in hits:
            text = normalized_text(hit.get("text", ""))
            if text and text not in seen:
                kept.append(hit)
                seen.add(text)
        hits = kept
    elif kind == "same_event_excluded":
        event = sample.metadata.get("scientific_contract", {}).get("event_id")
        if not event or not event_definition or not event_definition.get("justification"):
            raise ValueError("BLOCKED: same-event exclusion needs justified event identity")
        if any(not h.get("event_id") for h in hits):
            raise ValueError("BLOCKED: evidence event coverage missing")
        hits = [h for h in hits if h["event_id"] != event]
    elif kind == "random_replacement":
        if training_documents is None:
            raise ValueError("Need bound physical training documents")
        eligible = [
            d
            for d in training_documents
            if sample.sample_id not in d.get("sample_ids", []) and d.get("split") == "train"
        ]
        if len(eligible) < len(hits):
            raise ValueError(
                "Insufficient eligible distinct training evidence; no replacement padding"
            )
        rng = random.Random(int(fingerprint({"seed": seed, "sample": sample.sample_id})[:16], 16))
        replacements = rng.sample(sorted(eligible, key=lambda d: d["atom_id"]), len(hits))
        hits = [
            {**h, "score_fused": old.get("score_fused", 0), "rank": i + 1}
            for i, (h, old) in enumerate(zip(replacements, hits))
        ]
    elif kind == "source_identity_masked":
        for hit in hits:
            for key in ("url", "source_id", "source_domain"):
                if hit.get(key):
                    token = fingerprint(str(hit[key]))[:16]
                    hit[key] = "https://masked.invalid/" + token
            # IDs remain distinct internally; all semantic publisher domains are
            # identical, preserving pathway counts without exposing publishers.
            hit.get("metadata", {}).pop("source_domain", None)
    elif kind == "identifier_permutation":
        sample.sample_id = "opaque_" + fingerprint(sample.sample_id)[:16]
        for i, hit in enumerate(hits):
            hit["atom_id"] = "opaque_atom_" + str(i)
            hit["corpus_id"] = "opaque_doc_" + str(i)
    elif kind not in {"metadata_only", "graph_masked_verifier"}:
        raise ValueError("Unknown supplementary integrity intervention")
    return sample, hits
