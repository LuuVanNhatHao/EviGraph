from __future__ import annotations

import collections
import copy
import random
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from .artifacts import (
    artifact_writer,
    atomic_json,
    file_fingerprint,
    fingerprint,
    namespace,
    write_jsonl,
)
from .datasets import publish_manifests, sample_contract, validate_manifests
from .features import normalized_text
from .protocol import ProtocolError


class Components:
    def __init__(self, count):
        self.parent = list(range(count))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


class HammingTree:
    """BK-tree for exact radius queries in the 64-bit perceptual-hash metric."""

    def __init__(self):
        self.root = None

    def add(self, value, index):
        node = self.root
        if node is None:
            self.root = [value, [index], {}]
            return
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [index], {}]
                return
            node = node[2][distance]

    def query(self, value, radius):
        pending = [self.root] if self.root is not None else []
        while pending:
            node = pending.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                for index in node[1]:
                    yield index, distance
            pending.extend(
                child
                for edge, child in node[2].items()
                if distance - radius <= edge <= distance + radius
            )


def perceptual_hash(path: str | Path) -> int:
    from PIL import Image

    with Image.open(path) as image:
        pixels = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64
        )
    # Explicit orthogonal DCT; numpy/Pillow only, so no optional imagehash/scipy install.
    positions = np.arange(32) + 0.5
    basis = np.cos(np.pi * np.arange(8)[:, None] * positions[None, :] / 32)
    basis[0] /= np.sqrt(2)
    low = (basis @ pixels @ basis.T).reshape(-1)
    bits = low > np.median(low[1:])
    bits[0] = False  # Ignore brightness/DC consistently.
    return sum(int(bit) << i for i, bit in enumerate(bits))


def document_key(url: str | None) -> str:
    value = urlsplit(str(url or ""))
    if value.scheme not in ("http", "https") or not value.hostname:
        return ""
    return urlunsplit(
        (value.scheme.lower(), value.hostname.lower(), value.path.rstrip("/"), value.query, "")
    )


def audit_overlap(
    samples, rules: dict, *, embeddings=None, embedding_provider=None
) -> tuple[list[dict], dict]:
    """Full threshold scan in bounded matrix blocks, not an approximate top-k proof."""
    samples = sorted(samples, key=lambda s: s.sample_id)
    groups = Components(len(samples))
    exact, image, documents, events, translations = {}, {}, {}, {}, {}
    signals = collections.Counter()
    tree = HammingTree()
    hash_cache, phash_cache = {}, {}
    missing_images, invalid_images = [], []
    edges = []
    observed_edges = set()

    def connect(a, b, signal, score=None):
        a, b = sorted((a, b))
        if a == b or (a, b, signal) in observed_edges:
            return
        observed_edges.add((a, b, signal))
        groups.union(a, b)
        signals[signal] += 1
        edges.append(
            {
                "left": samples[a].sample_id,
                "right": samples[b].sample_id,
                "signal": signal,
                "score": score,
            }
        )

    def exact_signal(table, key, i, signal):
        if not key:
            return
        previous = table.setdefault(key, set())
        for other in sorted(previous):
            connect(other, i, signal)
        previous.add(i)

    for i, sample in enumerate(samples):
        exact_signal(exact, normalized_text(sample.claim_text), i, "exact_normalized_text")
        contract = sample_contract(sample)
        exact_signal(
            documents,
            document_key(contract.get("fact_check_document")),
            i,
            "shared_fact_check_document",
        )
        exact_signal(events, contract.get("event_id"), i, "provided_event_id")
        exact_signal(
            translations, contract.get("translation_group_id"), i, "provided_translation_group"
        )
        if not sample.claim_image_paths:
            missing_images.append(sample.sample_id)
        for path in sample.claim_image_paths:
            if not Path(path).is_file():
                missing_images.append(sample.sample_id)
                continue
            checksum = (
                hash_cache.setdefault(path, file_fingerprint(path))
                if path not in hash_cache
                else hash_cache[path]
            )
            exact_signal(image, checksum, i, "exact_image_sha256")
            if rules.get("phash"):
                try:
                    if path not in phash_cache:
                        phash_cache[path] = perceptual_hash(path)
                    value = phash_cache[path]
                except (OSError, ValueError) as exc:
                    invalid_images.append({"sample_id": sample.sample_id, "error": str(exc)})
                    continue
                for other, distance in tree.query(
                    value, int(rules["phash"]["max_hamming_distance"])
                ):
                    if other != i:
                        connect(other, i, "perceptual_image", distance)
                tree.add(value, i)
    semantic_status = "UNVERIFIED"
    if embeddings is None and embedding_provider is not None:
        embeddings = embedding_provider([s.claim_text for s in samples])
    if embeddings is not None:
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(samples) or not np.isfinite(vectors).all():
            raise ProtocolError(
                "Semantic vectors must align exactly with the sorted sample-ID manifest"
            )
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        block = max(1, int(rules["semantic"]["block_size"]))
        minimum = min(
            rules["semantic"]["cosine_threshold"],
            rules["semantic"]["cross_lingual_cosine_threshold"],
        )
        for start in range(0, len(samples), block):
            scores = vectors[start : start + block] @ vectors.T
            for a, b in zip(*np.where(scores >= minimum)):
                a = start + int(a)
                b = int(b)
                if a >= b:
                    continue
                cross_lingual = samples[a].language != samples[b].language
                threshold = rules["semantic"][
                    "cross_lingual_cosine_threshold" if cross_lingual else "cosine_threshold"
                ]
                if float(scores[a - start, b]) >= threshold:
                    connect(
                        a,
                        b,
                        "cross_lingual_semantic_candidate"
                        if cross_lingual
                        else "semantic_near_duplicate",
                        float(scores[a - start, b]),
                    )
        semantic_status = "EXECUTED"
    members = collections.defaultdict(list)
    for i, sample in enumerate(samples):
        members[groups.find(i)].append(sample)
    result = []
    for items in members.values():
        ids = sorted(s.sample_id for s in items)
        result.append(
            {
                "group_id": fingerprint({"rules": fingerprint(rules), "members": ids}),
                "sample_ids": ids,
                "source_splits": dict(collections.Counter(s.split for s in items)),
                "labels": dict(collections.Counter(s.label_text for s in items)),
                "languages": dict(collections.Counter(s.language for s in items)),
            }
        )
    result.sort(key=lambda g: g["group_id"])
    report = {
        "rules_fingerprint": fingerprint(rules),
        "samples": len(samples),
        "groups": len(result),
        "cross_partition_groups": sum(len(g["source_splits"]) > 1 for g in result),
        "signals": dict(signals),
        "edges": edges,
        "semantic_status": semantic_status,
        "missing_image_ids": sorted(set(missing_images)),
        "invalid_images": invalid_images,
        "threshold_selection": rules["selection_basis"],
        "event_semantics": "operational_overlap_components; semantic similarity is not proof of identical events or translation",
    }
    report["cross_partition"] = cross_partition_overlap(
        samples, edges, semantic_executed=semantic_status == "EXECUTED"
    )
    for pair in report["cross_partition"].values():
        for signal in ("exact_image_sha256", "perceptual_image"):
            if missing_images or (signal == "perceptual_image" and invalid_images):
                pair["signals"][signal]["execution_status"] = "PARTIAL" if samples else "UNVERIFIED"
                pair["signals"][signal]["count_scope"] = (
                    "observed available images; lower bound when coverage is incomplete"
                )
    return result, report


def cross_partition_overlap(samples, edges, *, semantic_executed):
    """Report unique direct pairs and exposure ratios, not spanning-tree edges.

    Pair ratios use all possible left/right pairs; exposure ratios use the
    original partition sizes. Missing semantic execution is null, never zero.
    """
    signals = (
        "exact_normalized_text",
        "exact_image_sha256",
        "perceptual_image",
        "semantic_near_duplicate",
        "cross_lingual_semantic_candidate",
        "provided_event_id",
        "provided_translation_group",
        "shared_fact_check_document",
    )
    partitions = {s.sample_id: s.split for s in samples}
    counts = collections.Counter(partitions.values())
    output = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        rows = {}
        union = set()
        for signal in signals:
            available = bool(samples) and (
                semantic_executed
                or signal not in {"semantic_near_duplicate", "cross_lingual_semantic_candidate"}
            )
            field = {
                "provided_event_id": "event_id",
                "provided_translation_group": "translation_group_id",
                "shared_fact_check_document": "fact_check_document",
            }.get(signal)
            field_coverage = (
                sum(bool(sample_contract(s).get(field)) for s in samples) if field else len(samples)
            )
            if field:
                available = bool(field_coverage)
            pairs = set()
            for edge in edges:
                if edge["signal"] != signal:
                    continue
                a, b = edge["left"], edge["right"]
                if partitions[a] == right and partitions[b] == left:
                    a, b = b, a
                if partitions[a] == left and partitions[b] == right:
                    pairs.add((a, b))
            union.update(pairs)
            left_ids, right_ids = {a for a, _ in pairs}, {b for _, b in pairs}
            rows[signal] = {
                "pair_count": len(pairs) if available else None,
                "pair_ratio": len(pairs) / (counts[left] * counts[right])
                if available and counts[left] and counts[right]
                else None,
                "left_samples": len(left_ids) if available else None,
                "right_samples": len(right_ids) if available else None,
                "left_exposure_ratio": len(left_ids) / counts[left]
                if available and counts[left]
                else None,
                "right_exposure_ratio": len(right_ids) / counts[right]
                if available and counts[right]
                else None,
                "execution_status": "VERIFIED" if available else "UNVERIFIED",
                "metadata_coverage_samples": field_coverage if field else None,
            }
            if field and field_coverage and field_coverage != len(samples):
                rows[signal]["execution_status"] = "PARTIAL"
        output[left + "-" + right] = {
            "left_samples": counts[left],
            "right_samples": counts[right],
            "possible_pairs": counts[left] * counts[right],
            "signals": rows,
            "unique_observed_pairs": len(union),
            "observed_left_exposure_ratio": len({a for a, _ in union}) / counts[left]
            if counts[left]
            else None,
            "observed_right_exposure_ratio": len({b for _, b in union}) / counts[right]
            if counts[right]
            else None,
            "all_semantic_signals_executed": semantic_executed,
        }
    return output


def group_disjoint_splits(samples, groups: list[dict], rules: dict) -> tuple[dict, dict]:
    by_id = {s.sample_id: s for s in samples}
    covered = [sid for group in groups for sid in group["sample_ids"]]
    if len(covered) != len(set(covered)) or set(covered) != set(by_id):
        raise ProtocolError("Group assignment must cover each sample exactly once")
    strata = collections.defaultdict(list)
    for group in groups:
        majority = max(group["labels"], key=lambda k: (group["labels"][k], k))
        language = max(group["languages"], key=lambda k: (group["languages"][k], k))
        strata[(majority, language)].append(group)
    rng = random.Random(rules["grouping"]["seed"])
    assigned = {s: [] for s in ("train", "val", "test")}
    assignments = []
    ratios = rules["grouping"]["ratios"]
    if abs(sum(ratios.values()) - 1) > 1e-9 or min(ratios.values()) < 0:
        raise ProtocolError("Invalid group split ratios")
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda g: g["group_id"])
        rng.shuffle(items)
        first, second = (
            round(len(items) * ratios["train"]),
            round(len(items) * (ratios["train"] + ratios["val"])),
        )
        for index, group in enumerate(items):
            split = "train" if index < first else "val" if index < second else "test"
            assignments.append(
                {"group_id": group["group_id"], "split": split, "sample_ids": group["sample_ids"]}
            )
            for sid in group["sample_ids"]:
                sample = by_id[sid]
                metadata = copy.deepcopy(sample.metadata)
                metadata["scientific_contract"].update(
                    overlap_group_id=group["group_id"], processed_split=split
                )
                evidence = [atom.model_copy(update={"split": split}) for atom in sample.evidence]
                assigned[split].append(
                    sample.model_copy(
                        update={"split": split, "metadata": metadata, "evidence": evidence}
                    )
                )
    return assigned, {
        "assignments": sorted(assignments, key=lambda a: a["group_id"]),
        "seed": rules["grouping"]["seed"],
    }


def filtered_test(
    samples, groups, *, compatible_checkpoint: dict, protocol: dict
) -> tuple[list, dict]:
    # Filtered evaluation reuses fixed checkpoints; group-disjoint training is separate.
    if compatible_checkpoint.get("protocol_fingerprint") != protocol["fingerprint"]:
        raise ProtocolError(
            "Filtered-test evaluation requires a checkpoint from this source protocol"
        )
    by_id = {s.sample_id: s for s in samples}
    covered = [sid for group in groups for sid in group["sample_ids"]]
    if len(covered) != len(set(covered)) or set(covered) != set(by_id):
        raise ProtocolError("Overlap groups must cover every source sample exactly once")
    excluded = set()
    for group in groups:
        if any(by_id[sid].split in ("train", "val") for sid in group["sample_ids"]):
            excluded.update(sid for sid in group["sample_ids"] if by_id[sid].split == "test")
    original = [s for s in samples if s.split == "test"]
    retained = [s for s in original if s.sample_id not in excluded]
    return retained, {
        "evaluation_kind": "filtered_test_existing_checkpoint",
        "excluded_ids": sorted(excluded),
        "original_samples": len(original),
        "retained_samples": len(retained),
        "coverage": len(retained) / max(len(original), 1),
        "retained_labels": dict(collections.Counter(s.label_text for s in retained)),
        "independently_trained_disjoint": False,
    }


def publish_overlap(
    protocol,
    samples,
    rules,
    *,
    artifact_root,
    embeddings=None,
    embedding_provider=None,
    embedding_provenance=None,
    regroup=False,
):
    if (
        regroup
        and protocol["benchmark"] == "M4FC"
        and any(
            s.metadata["scientific_contract"].get("evaluation_setting") != "english_imbalanced"
            for s in samples
        )
    ):
        raise ProtocolError(
            "M4FC disjoint retraining must start from the original English imbalanced variant in every partition"
        )
    groups, report = audit_overlap(
        samples, rules, embeddings=embeddings, embedding_provider=embedding_provider
    )
    report["embedding_provenance"] = embedding_provenance or {
        "status": "NOT_PRETRAINED_MODEL_VERIFIED"
    }
    identity = fingerprint(
        {
            "protocol": protocol["fingerprint"],
            "rules": rules,
            "groups": groups,
            "embedding_provenance": report["embedding_provenance"],
        }
    )
    target = namespace(artifact_root, protocol, "overlap", identity)
    if target.exists():
        from .artifacts import validate_artifact

        validate_artifact(target, kind="overlap", identity=identity)
    else:
        with artifact_writer(
            target,
            kind="overlap",
            identity=identity,
            dependencies={"protocol": protocol["fingerprint"], "rules": fingerprint(rules)},
        ) as stage:
            write_jsonl(stage / "groups.jsonl", groups)
            atomic_json(stage / "audit_report.json", report)
            atomic_json(stage / "rules.json", rules)
    if regroup:
        if report["semantic_status"] != "EXECUTED":
            raise ProtocolError(
                "SERVER_REQUIRED: semantic components cannot be certified without embeddings"
            )
        new_protocol = copy.deepcopy(protocol)
        for key in (
            "fingerprint",
            "dataset_fingerprint",
            "manifest_fingerprints",
            "implementation_fingerprint",
            "scope",
        ):
            new_protocol.pop(key, None)
        prefix = (
            "canonical-v2"
            if protocol["protocol_id"].startswith("canonical-v2-")
            else "canonical-v1"
        )
        new_protocol.update(
            protocol_id=prefix + "-semantic_group_disjoint",
            evaluation_variant="semantic_group_disjoint",
            overlap_rules_fingerprint=fingerprint(rules),
            independent_training_required=True,
        )
        new_protocol["split_policy"].update(
            preserve_source_partitions=False, partition_assignment="versioned_overlap_components"
        )
        splits, assignment_report = group_disjoint_splits(samples, groups, rules)
        report.update(
            assignment_report,
            counts=validate_manifests(splits, new_protocol, require_groups=True),
            coverage_scope=protocol["scope"],
        )
        return target, publish_manifests(
            new_protocol,
            splits,
            report,
            artifact_root=artifact_root,
            source_fingerprints={"source_protocol": protocol["fingerprint"], "overlap": identity},
        )
    return target, None


def calibrate_semantic_threshold(pairs: list[dict], *, minimum_precision: float = 0.95) -> dict:
    if not pairs or any(p.get("partition") not in ("train", "val", "development") for p in pairs):
        raise ProtocolError(
            "Threshold calibration accepts independently labelled development pairs only; test data prohibited"
        )
    if any(p.get("annotation_task") != "same_event_or_duplicate" for p in pairs):
        raise ProtocolError("Downstream verdict performance cannot select overlap thresholds")
    candidates = sorted({float(p["cosine"]) for p in pairs})
    best = None
    for threshold in candidates:
        tp = sum(bool(p["same_group"]) and float(p["cosine"]) >= threshold for p in pairs)
        fp = sum(not p["same_group"] and float(p["cosine"]) >= threshold for p in pairs)
        fn = sum(bool(p["same_group"]) and float(p["cosine"]) < threshold for p in pairs)
        precision = tp / max(tp + fp, 1)
        score = (2 * tp / max(2 * tp + fp + fn, 1), threshold)
        if precision >= minimum_precision and (best is None or score > best[0]):
            best = (score, threshold, precision)
    if best is None:
        raise ProtocolError("Development evidence does not support the requested minimum precision")
    return {
        "threshold": best[1],
        "precision_on_development_pairs": best[2],
        "pairs_fingerprint": fingerprint(pairs),
        "selection_basis": "independent_development_same_event_or_duplicate_labels",
        "downstream_test_scores_used": False,
    }


def verify_overlap_thresholds(pairs, samples, vectors, rules):
    """Validate the registered cutoffs on independent human development labels.

    Calibration reports evaluate the configured thresholds without changing them.
    Threshold selection uses independent development labels, not test scores.
    """
    if not pairs or vectors is None:
        return {
            "status": "UNVERIFIED",
            "reason": "Independent development annotations and aligned BGE-M3 vectors are required.",
            "thresholds_changed": False,
        }
    by_id = {s.sample_id: (i, s) for i, s in enumerate(samples)}
    vectors = np.asarray(vectors, dtype=np.float32)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    measured = []
    for pair in pairs:
        if (
            pair.get("partition") not in {"train", "val", "development"}
            or pair.get("annotation_task") != "same_event_or_duplicate"
        ):
            raise ProtocolError(
                "Threshold validation accepts same-event/duplicate development annotations only; test data prohibited"
            )
        if not (
            pair.get("human_annotation") is True
            and pair.get("annotator_id")
            and pair.get("independent_development") is True
            and type(pair.get("same_group")) is bool
        ):
            raise ProtocolError(
                "Overlap validation requires independent human labels and annotator provenance"
            )
        if pair.get("left_id") not in by_id or pair.get("right_id") not in by_id:
            raise ProtocolError("Development pair IDs are absent from the audited sample manifest")
        a, left = by_id[pair["left_id"]]
        b, right = by_id[pair["right_id"]]
        if left.split == "test" or right.split == "test":
            raise ProtocolError("Test sample IDs cannot validate or calibrate overlap thresholds")
        measured.append(
            {
                **pair,
                "cosine": float(vectors[a] @ vectors[b]),
                "cross_lingual": left.language != right.language,
            }
        )
    try:
        suggestion = calibrate_semantic_threshold(measured)
    except ProtocolError as exc:
        suggestion = {"status": "UNVERIFIED", "reason": str(exc)}
    evaluations = {}
    for cross, key in ((False, "cosine_threshold"), (True, "cross_lingual_cosine_threshold")):
        subset = [p for p in measured if p["cross_lingual"] == cross]
        threshold = rules["semantic"][key]
        tp = sum(p["same_group"] and p["cosine"] >= threshold for p in subset)
        fp = sum(not p["same_group"] and p["cosine"] >= threshold for p in subset)
        fn = sum(p["same_group"] and p["cosine"] < threshold for p in subset)
        positives = sum(p["same_group"] for p in subset)
        negatives = len(subset) - positives
        precision = tp / (tp + fp) if tp + fp else None
        evaluations[key] = {
            "threshold": threshold,
            "pairs": len(subset),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "positive_pairs": positives,
            "negative_pairs": negatives,
            "precision": precision,
            "recall": tp / (tp + fn) if tp + fn else None,
            "evaluation_executed": bool(subset),
            "status": "VERIFIED"
            if positives and negatives and precision is not None and precision >= 0.95
            else ("PARTIAL" if subset else "UNVERIFIED"),
        }
    return {
        "status": "VERIFIED"
        if all(v["status"] == "VERIFIED" for v in evaluations.values())
        else "PARTIAL",
        "registered_thresholds": evaluations,
        "calibration_diagnostic": suggestion,
        "pairs_fingerprint": fingerprint(measured),
        "thresholds_changed": False,
        "test_sample_ids_used": False,
        "event_ground_truth_certified": False,
    }


def retrieved_document_overlap(ledger):
    """URL reuse is observable; a retrieved URL alone does not prove a fact check."""
    documents = collections.defaultdict(lambda: collections.defaultdict(set))
    for row in ledger:
        for key in row.get("retrieved_document_keys", []):
            documents[key][row["local_split"]].add(row["sample_id"])
    result = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = [groups for groups in documents.values() if groups[left] and groups[right]]
        result[left + "-" + right] = {
            "shared_retrieved_urls": len(shared),
            "document_sharing_incidences": sum(len(g[left]) * len(g[right]) for g in shared),
            "counting_unit": "claim-pair × URL; not unique claim pairs or verified fact-check sources",
        }
    return {
        "cross_partition": result,
        "verified_fact_check_identity": False,
        "used_for_group_assignment": False,
        "reason": "Retrieved pages are not automatically authoritative labeling documents or event identities.",
    }
