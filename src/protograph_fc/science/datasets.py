from __future__ import annotations

import collections
import copy
import json
import itertools
import hashlib
import os
import zipfile
from pathlib import Path
from typing import Iterable

from dateutil.parser import parse

from protograph_fc.schemas import EvidenceAtom, UnifiedSample

from .artifacts import (
    artifact_writer,
    atomic_json,
    file_fingerprint,
    fingerprint,
    namespace,
    write_jsonl,
)
from .features import FEATURE_SCHEMA
from .protocol import ProtocolError, bind_protocol
from protograph_fc.config import portable_path


def read_records(path: str | Path, *, preserve_duplicate_ids=False) -> list[dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        # JSON strings may contain literal NEL/U+2028/U+2029 characters.
        # str.splitlines() splits those valid strings; file iteration uses
        # physical record boundaries and preserves the original text.
        with path.open(encoding="utf-8-sig") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    text = path.read_text(encoding="utf-8-sig")
    if preserve_duplicate_ids:

        class Pairs(list):
            pass

        def mapping(value):
            if isinstance(value, Pairs):
                return {key: mapping(item) for key, item in value}
            if isinstance(value, list):
                return [mapping(item) for item in value]
            return value

        raw = json.loads(text, object_pairs_hook=Pairs)
        iterator = raw if isinstance(raw, Pairs) else enumerate(raw)
        return [
            {**mapping(value), "_source_id": str(key), "_source_index": i}
            for i, (key, value) in enumerate(iterator)
        ]
    raw = json.loads(text)
    iterator = raw.items() if isinstance(raw, dict) else enumerate(raw)
    return [
        {**value, "_source_id": str(key), "_source_index": i}
        for i, (key, value) in enumerate(iterator)
    ]


def sample_contract(sample: UnifiedSample) -> dict:
    contract = sample.metadata.get("scientific_contract")
    if not isinstance(contract, dict) or contract.get("feature_schema") != FEATURE_SCHEMA:
        raise ProtocolError(f"Sample lacks a canonical data contract: {sample.sample_id}")
    return contract


def validate_manifests(
    splits: dict[str, list[UnifiedSample]], protocol: dict, *, require_groups: bool = False
) -> dict:
    if set(splits) != {"train", "val", "test"}:
        raise ProtocolError(
            "Exactly train/val/test manifests are required, including explicit empty splits"
        )
    seen, group_splits, summary = set(), {}, {}
    for split, samples in splits.items():
        labels, languages = collections.Counter(), collections.Counter()
        for sample in samples:
            contract = sample_contract(sample)
            if sample.dataset != protocol["benchmark"] or sample.split != split:
                raise ProtocolError("Manifest benchmark/split mismatch")
            if sample.sample_id in seen:
                raise ProtocolError("Duplicate/cross-split sample identifier")
            seen.add(sample.sample_id)
            if contract["task"] != protocol["task"] or sample.label_text not in set(
                protocol["label_mapping"].values()
            ):
                raise ProtocolError("Benchmark task/label mapping mismatch")
            if contract.get("source_split") not in ("train", "val", "test", "dev"):
                raise ProtocolError("Original split correspondence is required")
            if not contract.get("original_sample_id"):
                raise ProtocolError("Original sample identifier is required")
            if (
                protocol["benchmark"] == "M4FC"
                and split == "train"
                and (
                    contract.get("evaluation_setting") != "english_imbalanced"
                    or sample.language != "en"
                )
            ):
                raise ProtocolError(
                    "M4FC training rows must be original English imbalanced verdict examples"
                )
            if require_groups:
                group = contract.get("overlap_group_id")
                if not group:
                    raise ProtocolError("Disjoint manifest lacks a reproducible group ID")
                if group in group_splits and group_splits[group] != split:
                    raise ProtocolError("Semantic/event component crosses partitions")
                group_splits[group] = split
            if protocol["evaluation_variant"] == "legacy_caption_grouped":
                group = contract.get("caption_group_id")
                if not group or (group in group_splits and group_splits[group] != split):
                    raise ProtocolError("Restored caption groups must stay within one partition")
                group_splits[group] = split
            labels[sample.label_text] += 1
            languages[sample.language] += 1
        summary[split] = {
            "samples": len(samples),
            "labels": dict(labels),
            "languages": dict(languages),
            "sample_ids_fingerprint": fingerprint(sorted(s.sample_id for s in samples)),
            "missing_local_images": sum(not s.claim_image_paths for s in samples),
        }
    if protocol["benchmark"] == "M4FC" and protocol["evaluation_variant"] == "source_partitions":
        ranges = {}
        for split, samples in splits.items():
            try:
                dates = [parse(s.claim_date) for s in samples]
            except (ValueError, TypeError, OverflowError) as exc:
                raise ProtocolError(
                    "M4FC temporal partitions require valid fc_pub_date values"
                ) from exc
            if dates:
                ranges[split] = (min(dates), max(dates))
                summary[split]["fc_pub_date_range"] = [d.isoformat() for d in ranges[split]]
        for left, right in (("train", "val"), ("val", "test"), ("train", "test")):
            if left in ranges and right in ranges and ranges[left][1] > ranges[right][0]:
                raise ProtocolError("M4FC source partitions violate temporal order")
    return summary


def _canonical_sample(
    protocol: dict,
    record: dict,
    *,
    source_dataset: str,
    source_split: str,
    original_id: str,
    image_root: Path,
    evaluation_setting: str,
    include_evidence: bool = True,
) -> tuple[UnifiedSample | None, str | None]:
    benchmark = protocol["benchmark"]
    split = "val" if source_split == "dev" else source_split
    if split not in ("train", "val", "test"):
        raise ProtocolError("Unsupported source partition")
    language = "zh" if source_dataset == "MR2-C" or benchmark == "MCFEND" else "en"
    evidence = []
    if benchmark == "M4FC":
        if record.get("task_name") and "manipulat" in str(record["task_name"]):
            raise ProtocolError("Manipulation export cannot be used as canonical M4FC verdict data")
        if record.get("task_verdict_prediction") is not True:
            return None, "not_verdict_prediction_task"
        verdict = str(record.get("verdict_coarse", "")).lower()
        if verdict not in ("true", "false"):
            return None, "unknown_verdict"
        if split == "train" and evaluation_setting != "english_imbalanced":
            # Evaluation variants retain the original imbalanced training claims.
            setting = "english_imbalanced"
        else:
            setting = evaluation_setting
        claim = str(record.get("claim") or "").strip()
        synthetic = (
            "balanced" in setting
            and "imbalanced" not in setting
            and bool(record.get("use_true_caption"))
        )
        if synthetic:
            claim = str(record.get("true_caption") or "").strip()
            verdict = "true"
        if setting.startswith("multilingual"):
            value = record.get("multilingual_true_caption" if synthetic else "multilingual_claim")
            if value and value != "not enough information":
                claim = str(value)
                language = str(record.get("claim_language") or "unknown").lower()
        label = 0 if verdict == "true" else 1
        time = record.get("fc_pub_date")
    elif benchmark == "MCFEND":
        claim = str(record.get("claim_text") or record.get("content") or "").strip()
        label = record.get("label_id")
        if label not in (0, 1):
            raise ProtocolError("MCFEND requires explicit fact=0/rumor=1 mapping")
        time = record.get("publish_time")
    else:
        claim = str(
            record.get("caption") or record.get("claim") or record.get("text") or ""
        ).strip()
        label = record.get("label")
        if str(label) not in ("0", "1", "2"):
            raise ProtocolError("MR2 label outside the declared mapping")
        time = record.get("claim_date")
    if not claim or claim == "not enough information":
        return None, "missing_claim"
    image = record.get("_local_image_path") or record.get("image_path")
    path = Path(str(image)) if image else None
    if path is not None and not path.is_absolute():
        path = image_root / path
    paths = [portable_path(path)] if path is not None and path.is_file() else []
    sid = f"{source_dataset}::{source_split}::{original_id}"
    contract = {
        "task": protocol["task"],
        "protocol_id": protocol["protocol_id"],
        "feature_schema": FEATURE_SCHEMA,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "processed_split": split,
        "original_sample_id": original_id,
        "official_status": protocol["source_partition_status"],
        "evaluation_setting": "english_imbalanced"
        if benchmark == "M4FC" and split == "train"
        else evaluation_setting,
        "annotation_context_permitted": False,
    }
    contract.update(
        processed_sample_id=str(record.get("_processed_id", original_id)),
        export_split=record.get("_export_split", source_split),
        correspondence_basis=record.get("_correspondence_basis", "source_manifest_key"),
        temporal_basis="fc_pub_date"
        if benchmark == "M4FC"
        else "observed_claim_timestamp_if_available",
    )
    contract.update(
        fact_check_document=record.get("article_url") or record.get("fact_check_document"),
        event_id=record.get("event_id"),
        translation_group_id=record.get("translation_group_id"),
    )
    if benchmark == "M4FC":
        contract.update(
            ris_image_key=str(record.get("image_path") or "").replace("\\", "/"),
            fact_check_organization=record.get("fc_org"),
            claim_variant="synthetic_true_caption" if synthetic else "original_claim",
        )
    contract["image_sha256"] = [file_fingerprint(p) for p in paths]
    # MR2 evidence consists of observable documents from the source retrieval files.
    if benchmark.startswith("MR2-") and include_evidence:
        from .readers import MR2EvidenceReader

        loader = MR2EvidenceReader(source_dataset, image_root)
        for kind, field in (("direct", "direct_path"), ("inverse", "inv_path")):
            if not record.get(field):
                continue
            directory = image_root / str(record[field])
            atoms = (
                loader._direct_atoms(sid, split, directory)
                if kind == "direct"
                else loader._inverse_atoms(sid, split, directory)
            )
            for atom in atoms:
                # Separate the appended inverse-retrieval URL from predictive text.
                text = " | ".join(
                    part
                    for part in (atom.text or "").split(" | ")
                    if part.strip() not in {atom.url, atom.image_url}
                )
                evidence.append(
                    atom.model_copy(
                        update={
                            "sample_id": sid,
                            "dataset": benchmark,
                            "dataset_name": benchmark,
                            "image_path": portable_path(image_root / atom.image_path)
                            if atom.image_path
                            else None,
                            "source_type": "retrieved",
                            "split": split,
                            "text": text or None,
                            "relation_label": None,
                            "metadata": {"evidence_origin": "training_associated_document"},
                            "provenance": {
                                "origin": "training_associated_document",
                                "source_dataset": source_dataset,
                                "source_split": source_split,
                                "source_id": atom.source_id,
                                "url": atom.url,
                            },
                        }
                    )
                )
    if benchmark == "MCFEND" and record.get("all_text"):
        chunks = []
        for line in str(record["all_text"]).splitlines():
            field, sep, value = line.partition(":")
            if sep and (field in ("content", "title") or field.startswith("context_")):
                chunks.append(value.strip())
        if chunks:
            evidence.append(
                EvidenceAtom(
                    atom_id=sid + "::context",
                    sample_id=sid,
                    dataset=benchmark,
                    split=split,
                    modality="text",
                    source_type="retrieved",
                    text="\n".join(chunks),
                    source_id=record.get("source_url"),
                    provenance={"origin": "training_social_context_observation"},
                    metadata={"evidence_origin": "training_social_context_observation"},
                )
            )
    # Exclude M4FC annotation context, true captions, and verdicts from evidence.
    sample = UnifiedSample.from_dataset_label(
        sample_id=sid,
        dataset=benchmark,
        split=split,
        source_id=original_id,
        claim_text=claim,
        raw_label=int(label),
        language=language,
        claim_date=str(time) if time else None,
        claim_image_paths=paths,
        evidence=evidence,
        metadata={
            "scientific_contract": contract,
            "image_available": bool(paths),
            "language": language,
        },
        source_metadata={"language": language},
        raw_record_ref=fingerprint(
            {
                k: (portable_path(v) if k == "_local_image_path" and v else v)
                for k, v in record.items()
                if k != "_image_root"
            }
        ),
    )
    return sample, None


def legacy_caption_assignments(records, options):
    """Restore the original MR2 group allocator, including its input/RNG order."""
    import random
    from protograph_fc.core import stable_hash
    from .readers import normalize_text

    assignment, group_ids, counts = {}, {}, {}
    for dataset in sorted({r["_source_dataset"] for r in records}):
        ordered = sorted(
            (r for r in records if r["_source_dataset"] == dataset),
            key=lambda r: (
                {"train": 0, "val": 1, "dev": 1, "test": 2}[r["_source_split"]],
                int(r["_source_index"]),
            ),
        )
        groups = collections.defaultdict(list)
        for row in ordered:
            caption = normalize_text(row.get("caption") or row.get("text") or row.get("claim"))
            key = (
                stable_hash({"caption": caption.lower()})
                if caption
                else stable_hash(
                    {name: row.get(name) for name in ("image_path", "direct_path", "inv_path")}
                )
            )
            groups[key].append(row)
        by_label = collections.defaultdict(list)
        for key, rows in groups.items():
            label = collections.Counter(str(r.get("label")) for r in rows).most_common(1)[0][0]
            by_label[label].append(key)
        rng = random.Random(options["seed"])
        allocated = {s: [] for s in ("train", "val", "test")}
        for keys in by_label.values():
            rng.shuffle(keys)
            train_end = int(round(len(keys) * options["ratios"]["train"]))
            val_end = train_end + int(round(len(keys) * options["ratios"]["val"]))
            allocated["train"].extend(keys[:train_end])
            allocated["val"].extend(keys[train_end:val_end])
            allocated["test"].extend(keys[val_end:])
        counts[dataset] = {}
        for split, keys in allocated.items():
            rng.shuffle(keys)
            counts[dataset][split] = 0
            for key in keys:
                for row in groups[key]:
                    identity = (dataset, row["_source_split"], str(row["_source_id"]))
                    if identity in assignment:
                        raise ProtocolError("Duplicate original identity in caption grouping")
                    assignment[identity] = split
                    group_ids[identity] = dataset + "::caption::" + key
                    counts[dataset][split] += 1
    return (
        assignment,
        group_ids,
        {
            "algorithm": "legacy_normalized_caption_label_stratified_v1",
            "seed": options["seed"],
            "ratios": options["ratios"],
            "counts_by_language_regime": counts,
            "bilingual_rule": "union_of_independently_grouped_language_partitions",
            "historical_run_ID_equivalence": "UNVERIFIED_WITHOUT_ORIGINAL_RUN_MANIFESTS",
            "official_partition_claim": False,
            "event_disjoint_claim": False,
            "assignment_fingerprint": fingerprint(
                sorted((list(k), v) for k, v in assignment.items())
            ),
        },
    )


def prepare_records(
    protocol: dict,
    records: Iterable[dict],
    *,
    image_root: str | Path,
    evaluation_setting: str = "english_imbalanced",
    limit_per_split: int | None = None,
    progress: bool = False,
) -> tuple[dict, dict]:
    from protograph_fc.core import progress_iter

    if evaluation_setting not in protocol.get("evaluation_variants", ["english_imbalanced"]):
        raise ProtocolError("Unsupported evaluation variant")
    splits = {s: [] for s in ("train", "val", "test")}
    dropped = collections.Counter()
    correspondence = []
    for i, row in enumerate(
        progress_iter(
            records,
            enabled=progress,
            total=len(records) if hasattr(records, "__len__") else None,
            desc="Preparing " + protocol["benchmark"] + " manifests",
            unit="record",
        )
    ):
        source_split = str(
            row.get("_source_split") or row.get("source_split") or row.get("split") or ""
        )
        processed = row.get("_prepared_split") or ("val" if source_split == "dev" else source_split)
        if processed not in splits:
            raise ProtocolError("Missing official-to-processed split correspondence")
        if limit_per_split is not None and len(splits[processed]) >= limit_per_split:
            continue
        source_dataset = str(row.get("_source_dataset") or protocol["benchmark"])
        original_id = str(
            row.get("_source_id")
            or row.get("source_sample_id")
            or row.get("news_id")
            or row.get("sample_id")
            or row.get("_source_index", i)
        )
        sample, reason = _canonical_sample(
            protocol,
            row,
            source_dataset=source_dataset,
            source_split=source_split,
            original_id=original_id,
            image_root=Path(row.get("_image_root") or image_root),
            evaluation_setting=evaluation_setting,
        )
        if sample is None:
            dropped[reason] += 1
            continue
        if row.get("_caption_group_id"):
            metadata = copy.deepcopy(sample.metadata)
            metadata["scientific_contract"].update(
                processed_split=processed,
                caption_group_id=row["_caption_group_id"],
                split_assignment="legacy_caption_grouped_seed42",
            )
            sample = sample.model_copy(
                update={
                    "split": processed,
                    "metadata": metadata,
                    "evidence": [
                        a.model_copy(update={"split": processed}) for a in sample.evidence
                    ],
                }
            )
        splits[processed].append(sample)
        correspondence.append({"sample_id": sample.sample_id, **sample_contract(sample)})
    for samples in splits.values():
        samples.sort(key=lambda s: s.sample_id)
    report = {
        "counts": validate_manifests(splits, protocol),
        "excluded": dict(dropped),
        "correspondence": correspondence,
        "coverage_scope": "smoke" if limit_per_split is not None else "full",
        "evaluation_setting": evaluation_setting,
    }
    return splits, report


def publish_manifests(
    protocol: dict,
    splits: dict,
    report: dict,
    *,
    artifact_root: str | Path,
    source_fingerprints: dict,
) -> Path:
    source_fingerprints = {
        portable_path(k.split("::")[0]) + ("::" + k.split("::", 1)[1] if "::" in k else ""): v
        for k, v in source_fingerprints.items()
    }
    validate_manifests(
        splits, protocol, require_groups=protocol["evaluation_variant"] == "semantic_group_disjoint"
    )
    if report["coverage_scope"] == "full" and any(not samples for samples in splits.values()):
        raise ProtocolError("Full benchmark manifests require nonempty train/val/test partitions")
    # Group-disjoint assignment order is seeded group order, whereas physical
    # indexes authenticate training samples in canonical sample-ID order.
    # Sort serialization only; retain every sample in its assigned partition.
    payload = {
        s: [row.model_dump(mode="json") for row in sorted(rows, key=lambda row: row.sample_id)]
        for s, rows in splits.items()
    }
    manifest_hashes = {s: fingerprint(rows) for s, rows in payload.items()}
    bound = bind_protocol(
        protocol,
        dataset_fingerprint=fingerprint(
            {
                "sources": source_fingerprints,
                "images": {
                    s.sample_id: sample_contract(s).get("image_sha256", [])
                    for rows in splits.values()
                    for s in rows
                },
            }
        ),
        manifest_fingerprints=manifest_hashes,
        scope=report["coverage_scope"],
    )
    identity = bound["fingerprint"]
    target = namespace(artifact_root, bound, "manifests", identity)
    if target.exists():
        from .artifacts import validate_artifact

        validate_artifact(target, kind="manifests", identity=identity)
        return target
    with artifact_writer(
        target, kind="manifests", identity=identity, dependencies=source_fingerprints
    ) as stage:
        for split, rows in payload.items():
            write_jsonl(stage / (split + ".jsonl"), rows)
        atomic_json(stage / "protocol.json", bound)
        atomic_json(stage / "manifest_report.json", report)
    return target


def load_manifest_bundle(path: str | Path, *, permit_smoke: bool = False) -> tuple[dict, dict]:
    from .artifacts import validate_artifact
    from .protocol import assert_bound

    path = Path(path)
    validate_artifact(path, kind="manifests")
    protocol = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
    assert_bound(protocol, permit_smoke=permit_smoke)
    splits = {
        s: [UnifiedSample.model_validate(r) for r in read_records(path / (s + ".jsonl"))]
        for s in ("train", "val", "test")
    }
    for split, rows in splits.items():
        if (
            fingerprint([r.model_dump(mode="json") for r in rows])
            != protocol["manifest_fingerprints"][split]
        ):
            raise ProtocolError("Split manifest fingerprint mismatch")
    validate_manifests(
        splits, protocol, require_groups=protocol["evaluation_variant"] == "semantic_group_disjoint"
    )
    return protocol, splits


def _m4fc_metadata(options, *, artifact_root, offline=False, progress=False):
    """Fetch/cache pinned official JSON arrays without images or model weights."""
    import urllib.request
    import uuid
    from tqdm.auto import tqdm

    expected = str(options["metadata_git_blob"])
    if len(expected) != 40 or any(c not in "0123456789abcdef" for c in expected):
        raise ProtocolError("M4FC metadata requires a pinned Git blob SHA")
    supplied = options.get("metadata_path")
    target = (
        Path(supplied)
        if supplied
        else Path(artifact_root) / "dataset_sources/M4FC" / (expected + ".json")
    )
    if not target.is_file():
        if supplied or offline:
            raise ProtocolError(
                "Pinned M4FC metadata is unavailable: "
                + str(target)
                + ". Enable online preparation once, or set "
                + ("dataset.m4fc_ris" if "enabled" in options else "dataset.m4fc_source")
                + ".metadata_path to the exact pinned official JSON."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".partial-" + uuid.uuid4().hex)
        try:
            with urllib.request.urlopen(options["metadata_url"], timeout=60) as response:
                total = int(response.headers.get("Content-Length") or 0) or None
                with (
                    temporary.open("xb") as handle,
                    tqdm(
                        total=total,
                        desc="Downloading M4FC metadata",
                        unit="B",
                        unit_scale=True,
                        dynamic_ncols=True,
                        disable=not progress,
                    ) as bar,
                ):
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
                        bar.update(len(chunk))
            raw = temporary.read_bytes()
            actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            if actual != expected:
                raise ProtocolError("Downloaded M4FC metadata differs from its pinned Git blob")
            os.replace(temporary, target)
        except Exception as exc:
            raise ProtocolError(
                "M4FC metadata acquisition failed; source data are unchanged: " + str(exc)
            ) from exc
    raw = target.read_bytes()
    actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if actual != expected:
        raise ProtocolError("Cached/supplied M4FC metadata differs from its pinned Git blob")
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ProtocolError("M4FC official metadata must be a nonempty indexed JSON array")
    return target, rows


def restore_m4fc_export(records, options, *, artifact_root, offline=False, progress=False):
    """Join image exports to authenticated verdict metadata by index AND content.

    The original export labels/splits are retained in an audit, never used as
    verdict targets. Missing eligible images force subset scope downstream.
    """
    from protograph_fc.core import progress_iter
    from .artifacts import validate_artifact

    metadata_path, official = _m4fc_metadata(
        options, artifact_root=artifact_root, offline=offline, progress=progress
    )
    indexed = {}
    fields = (
        "claim",
        "article_url",
        "image_url",
        "verdict_coarse",
        "is_manipulated_fake",
        "task_verdict_prediction",
    )
    for row in records:
        index = row.get("source_index")
        if type(index) is not int or not 0 <= index < len(official):
            raise ProtocolError("M4FC export requires a valid integer original source_index")
        if index in indexed:
            raise ProtocolError("Duplicate M4FC source_index in export: " + str(index))
        original = official[index]
        if any(
            field not in row or row[field] != original.get(field) for field in fields
        ) or row.get("source_split") != original.get("split"):
            raise ProtocolError(
                "M4FC export-to-official content/split mismatch at source_index " + str(index)
            )
        indexed[index] = row
    restored, ledger = [], []
    excluded = collections.Counter()
    official_splits, retained_splits = collections.Counter(), collections.Counter()
    missing_images, reassigned, corrected_labels = 0, 0, 0
    for index, original in progress_iter(
        enumerate(official),
        enabled=progress,
        total=len(official),
        desc="Restoring M4FC verdict protocol",
        unit="sample",
    ):
        split = original.get("split")
        if split not in {"train", "dev", "test"}:
            raise ProtocolError("M4FC metadata has an unsupported official split")
        verdict = str(original.get("verdict_coarse", "")).lower()
        claim = str(original.get("claim") or "").strip()
        reason = (
            "not_verdict_prediction_task"
            if original.get("task_verdict_prediction") is not True
            else "unknown_verdict"
            if verdict not in {"true", "false"}
            else "missing_claim"
            if not claim or claim == "not enough information"
            else None
        )
        eligible = reason is None
        if eligible:
            official_splits["val" if split == "dev" else split] += 1
        local = indexed.get(index)
        image = None
        if local:
            image_value = local.get("_local_image_path") or local.get("image_path")
            if image_value:
                image = Path(str(image_value).replace("\\", "/"))
                if not image.is_absolute():
                    image = Path(local["_image_root"]) / image
        available = image is not None and image.is_file()
        if eligible and not available:
            reason = "missing_local_image"
            missing_images += 1
        retained = reason is None
        label = (0 if verdict == "true" else 1) if eligible else None
        processed = "val" if split == "dev" else split
        exported_split = local.get("_source_split", local.get("split")) if local else None
        if retained:
            reassigned += exported_split != processed
            corrected_labels += local.get("label_id") != label
            retained_splits[processed] += 1
            restored.append(
                {
                    **original,
                    "_source_id": str(index),
                    "_source_dataset": "M4FC",
                    "_source_split": split,
                    "_processed_id": str(local.get("sample_id", index)),
                    "_export_split": exported_split,
                    "_correspondence_basis": "pinned_official_index_and_content_join",
                    "_image_root": local["_image_root"],
                    "_local_image_path": str(image.resolve()),
                }
            )
        else:
            excluded[reason] += 1
        ledger.append(
            {
                "source_index": index,
                "source_split": split,
                "processed_split": processed,
                "export_sample_id": local.get("sample_id") if local else None,
                "export_split": exported_split,
                "export_label_id": local.get("label_id") if local else None,
                "verdict_label_id": label,
                "verdict_coarse": verdict,
                "present_in_export": local is not None,
                "local_image_available": available,
                "image_path": portable_path(image) if image is not None else None,
                "retained": retained,
                "exclusion_reason": reason,
            }
        )
    report = {
        "status": "PARTIAL" if missing_images else "VERIFIED",
        "official_metadata_url": options["metadata_url"],
        "official_metadata_git_blob": options["metadata_git_blob"],
        "official_metadata_sha256": file_fingerprint(metadata_path),
        "official_rows": len(official),
        "local_export_rows": len(records),
        "official_verdict_rows": sum(official_splits.values()),
        "official_verdict_splits": dict(official_splits),
        "retained_rows": len(restored),
        "retained_splits": dict(retained_splits),
        "excluded": dict(excluded),
        "missing_verdict_images": missing_images,
        "restored_split_count": reassigned,
        "corrected_label_count": corrected_labels,
        "sample_correspondence": "VERIFIED_INDEX_CONTENT_AND_ORIGINAL_SPLIT",
        "coverage_scope": "subset" if missing_images else "full",
        "full_benchmark_comparability": not bool(missing_images),
        "original_exports_modified": False,
    }
    identity = fingerprint({"report": report, "ledger": ledger})
    target = Path(artifact_root) / "dataset_sources/M4FC/recoveries" / identity[:24]
    if target.exists():
        validate_artifact(target, kind="m4fc_source_recovery", identity=identity, progress=progress)
    else:
        with artifact_writer(
            target,
            kind="m4fc_source_recovery",
            identity=identity,
            progress=progress,
            dependencies={"official_metadata_sha256": report["official_metadata_sha256"]},
        ) as stage:
            atomic_json(stage / "recovery_report.json", report)
            write_jsonl(stage / "sample_correspondence.jsonl", ledger)
    report = {**report, "report_path": portable_path(target / "recovery_report.json")}
    if missing_images and options["missing_images"] == "error":
        raise ProtocolError(
            "M4FC is missing " + str(missing_images) + " official verdict images; "
            "complete-image execution was requested. Report: " + report["report_path"]
        )
    if not restored:
        raise ProtocolError("No authenticated M4FC verdict samples have existing local images")
    return (
        restored,
        report,
        {
            str(metadata_path): report["official_metadata_sha256"],
            str(target / "recovery_report.json"): file_fingerprint(target / "recovery_report.json"),
        },
    )


def prepare_from_paths(
    protocol: dict,
    inputs: dict[str, str],
    *,
    artifact_root: str | Path,
    limit_per_split: int | None = None,
    evaluation_setting: str = "english_imbalanced",
    scope: str | None = None,
    m4fc_source: dict | None = None,
    m4fc_ris: dict | None = None,
    offline: bool = False,
    progress: bool = False,
    workers: int = 0,
) -> Path:
    records, sources = [], {}
    expected = {"MR2-E", "MR2-C"} if protocol["benchmark"] == "MR2-Bi" else {protocol["benchmark"]}
    if set(inputs) - {"M4FC_images", "correspondence"} != expected:
        raise ProtocolError(
            "Supply exactly the declared source regime(s); MR2-Bi requires both MR2-E and MR2-C"
        )
    explicit_map = {}
    if inputs.get("correspondence"):
        mapping = read_records(inputs["correspondence"])
        sources[inputs["correspondence"]] = file_fingerprint(inputs["correspondence"])
        for item in mapping:
            if not item.get("original_sample_id") or not item.get("upstream_release"):
                raise ProtocolError(
                    "Explicit correspondence requires original_sample_id and upstream_release identity"
                )
            key = (item["source_dataset"], item["processed_split"], str(item["processed_id"]))
            if key in explicit_map:
                raise ProtocolError("Duplicate processed identifier in correspondence map")
            explicit_map[key] = item
        protocol = copy.deepcopy(protocol)
        protocol.update(
            source_partition_status="explicit_release_correspondence_pending_server_verification",
            upstream_releases=sorted({r["upstream_release"] for r in mapping}),
        )

    def apply_correspondence(item, local_map):
        processed_id = str(item.get("_source_id") or item.get("news_id") or item.get("sample_id"))
        key = (item["_source_dataset"], item["_source_split"], processed_id)
        mapped = explicit_map.get(key) or local_map.get((item["_source_split"], processed_id))
        if (explicit_map or local_map) and mapped is None:
            raise ProtocolError("Incomplete source-to-processed split correspondence")
        item["_processed_id"] = processed_id
        if mapped:
            original_split = mapped["source_split"]
            if key not in explicit_map and (
                "val" if original_split == "dev" else original_split
            ) != ("val" if item["_source_split"] == "dev" else item["_source_split"]):
                raise ProtocolError(
                    "Source-partition protocol refuses a re-stratified export; prepare from the original partitions"
                )
            item["_export_split"] = item["_source_split"]
            item.update(
                _source_id=str(mapped.get("original_sample_id", mapped.get("source_id"))),
                _source_split=original_split,
                _correspondence_basis="explicit_correspondence"
                if key in explicit_map
                else "source_index_map",
            )
        return item

    for source_dataset, raw_path in inputs.items():
        if source_dataset in {"M4FC_images", "correspondence"}:
            continue
        path = Path(raw_path)
        if not path.exists():
            raise ProtocolError(f"SERVER_REQUIRED: input not available: {path}")
        if path.suffix.lower() == ".zip":
            if limit_per_split is None:
                raise ProtocolError(
                    "SERVER_REQUIRED: extract existing MR2 assets on the server before full multimodal preparation"
                )
            with zipfile.ZipFile(path) as archive:
                members = [
                    n
                    for n in archive.namelist()
                    if f"/{source_dataset}/dataset_items_" in n and n.endswith(".json")
                ]
                if not members:
                    raise ProtocolError("Requested MR2 regime is absent from the archive")
                local_map = {}
                map_names = [
                    n
                    for n in archive.namelist()
                    if n.endswith(f"/{source_dataset}/source_index_map.json")
                ]
                if map_names:
                    raw_map = json.loads(archive.read(map_names[0]))
                    local_map = {
                        (s, str(r["new_id"])): r for s, rows in raw_map.items() for r in rows
                    }
                    sources[str(path) + "::" + map_names[0]] = fingerprint(raw_map)
                for member in sorted(members):
                    raw = json.loads(archive.read(member))
                    iterator = raw.items() if isinstance(raw, dict) else enumerate(raw)
                    split = Path(member).stem.removeprefix("dataset_items_")
                    sources[str(path) + "::" + member] = fingerprint(raw)
                    for index, row in iterator:
                        records.append(
                            apply_correspondence(
                                {
                                    **row,
                                    "_source_id": str(index),
                                    "_source_split": split,
                                    "_source_dataset": source_dataset,
                                    "_image_root": str(
                                        path.parent / "unextracted" / source_dataset
                                    ),
                                },
                                local_map,
                            )
                        )
            continue
        paths = [path] if path.is_file() else sorted(path.glob("dataset_items_*.json"))
        if not paths:
            paths = [path / (s + ".jsonl") for s in ("train", "val", "test")]
        image_lookup = {}
        local_map = {}
        index_map = (
            path / "source_index_map.json"
            if path.is_dir()
            else path.parent / "source_index_map.json"
        )
        if source_dataset.startswith("MR2-") and index_map.is_file():
            raw_map = json.loads(index_map.read_text(encoding="utf-8-sig"))
            local_map = {(s, str(r["new_id"])): r for s, rows in raw_map.items() for r in rows}
            sources[str(index_map)] = file_fingerprint(index_map)
        if protocol["benchmark"] == "M4FC":
            # A separately supplied image catalogue maps raw indices to existing files without copying pixels.
            catalogue = inputs.get("M4FC_images")
            if catalogue:
                sources[str(catalogue)] = file_fingerprint(catalogue)
                for row in read_records(catalogue):
                    image_lookup[int(row["source_index"])] = str(
                        Path(catalogue).parent / row["image_path"]
                    )
        for source in paths:
            sources[str(source)] = file_fingerprint(source)
            for i, row in enumerate(read_records(source)):
                source_split = row.get("split") or source.stem.removeprefix("dataset_items_")
                item = {
                    **row,
                    "_source_split": source_split,
                    "_source_dataset": source_dataset,
                    "_image_root": str(path.parent if path.is_file() else path),
                }
                if image_lookup:
                    image_index = int(row.get("source_index", row.get("_source_index", i)))
                    if image_index in image_lookup:
                        item["_local_image_path"] = image_lookup[image_index]
                records.append(apply_correspondence(item, local_map))
    recovery = None
    if (
        protocol["benchmark"] == "M4FC"
        and m4fc_source
        and m4fc_source.get("restore_export")
        and any("manipulat" in str(row.get("task_name", "")) for row in records)
    ):
        records, recovery, dependencies = restore_m4fc_export(
            records, m4fc_source, artifact_root=artifact_root, offline=offline, progress=progress
        )
        sources.update(dependencies)
        protocol = copy.deepcopy(protocol)
        protocol["source_partition_status"] = (
            "verified_release_temporal_available_image_subset"
            if recovery["coverage_scope"] == "subset"
            else "verified_release_temporal_partitions"
        )
        protocol["source_coverage"] = {
            key: recovery[key]
            for key in (
                "official_metadata_git_blob",
                "official_metadata_sha256",
                "official_verdict_rows",
                "retained_rows",
                "missing_verdict_images",
                "full_benchmark_comparability",
            )
        }
    caption_report = None
    if protocol["evaluation_variant"] == "legacy_caption_grouped":
        assignments, group_ids, caption_report = legacy_caption_assignments(
            records, protocol["split_policy"]["legacy_caption_grouping"]
        )
        for row in records:
            identity = (row["_source_dataset"], row["_source_split"], str(row["_source_id"]))
            row["_prepared_split"] = assignments[identity]
            row["_caption_group_id"] = group_ids[identity]
    if protocol["benchmark"] == "MR2-Bi" and limit_per_split is not None:
        # Round-robin the source languages so a tiny smoke manifest exercises both loaders.
        interleaved = []
        for split in ("train", "val", "test"):
            by_source = [
                [
                    r
                    for r in records
                    if r["_source_dataset"] == source
                    and (
                        r.get("_prepared_split")
                        or ("val" if r["_source_split"] == "dev" else r["_source_split"])
                    )
                    == split
                ]
                for source in sorted(expected)
            ]
            interleaved.extend(
                r for items in itertools.zip_longest(*by_source) for r in items if r is not None
            )
        records = interleaved
    splits, report = prepare_records(
        protocol,
        records,
        image_root=".",
        evaluation_setting=evaluation_setting,
        limit_per_split=limit_per_split,
        progress=progress,
    )
    if caption_report is not None:
        report["legacy_caption_grouping"] = caption_report
    if protocol["benchmark"] == "M4FC" and protocol.get("RIS", {}).get("enabled"):
        if not m4fc_ris or not m4fc_ris.get("enabled"):
            raise ProtocolError(
                "M4FC RIS is enabled but its pinned source/fetch configuration is missing"
            )
        from .readers import prepare_m4fc_ris

        ris, dependencies = prepare_m4fc_ris(
            splits["train"],
            m4fc_ris,
            artifact_root=artifact_root,
            offline=offline,
            progress=progress,
            workers=workers,
        )
        sources.update(dependencies)
        report["RIS"] = ris
        protocol = copy.deepcopy(protocol)
        protocol["RIS"] = {
            **protocol["RIS"],
            "source_manifest_git_blob": m4fc_ris["metadata_git_blob"],
            "corpus_identity": ris["identity"],
            "scope": "training_queries_only",
            "published_query_specific_RIS_comparable": False,
            "acquisition_report": ris["report_path"],
            "usable_documents": ris["retained_documents"],
            "visual_documents": ris["retained_visual_documents"],
            "training_samples_with_usable_RIS": ris["training_samples_with_usable_RIS"],
        }
        protocol["retrieval"]["evidence_acquisition"] = {
            "method": "training_owned_published_RIS",
            "corpus_identity": ris["identity"],
            "source_manifest_git_blob": m4fc_ris["metadata_git_blob"],
            "unknown_date_policy": "exclude",
            "heldout_query_RIS": "not_acquired",
        }
    if scope is not None:
        if scope not in {"full", "subset"} or (scope == "full" and limit_per_split is not None):
            raise ProtocolError("Invalid full/subset data scope")
        report["coverage_scope"] = scope
    if recovery:
        report["m4fc_source_recovery"] = recovery
        report["excluded"].update(recovery["excluded"])
        if recovery["coverage_scope"] == "subset":
            report["coverage_scope"] = "subset"
    return publish_manifests(
        protocol, splits, report, artifact_root=artifact_root, source_fingerprints=sources
    )


def mr2_audit_inputs(inputs, *, archive=None, artifact_root, progress=False):
    """Read existing directories, or materialize only audit assets from a local ZIP.

    The ZIP view is separate from training inputs: retrieved HTML, feature NPZs
    and retrieved image corpora are not required to audit claim overlap.
    """
    selected = {k: v for k, v in inputs.items() if k in {"MR2-E", "MR2-C"}}
    if selected and all(Path(v).is_dir() for v in selected.values()):
        return selected, {"kind": "local_directories", "training_assets_materialized": True}
    if not archive or not Path(archive).is_file():
        return {}, {
            "kind": "missing",
            "status": "UNVERIFIED",
            "reason": "Place MR2-E/MR2-C directories at dataset.inputs or the local archive at dataset.audit.archive.",
        }
    from protograph_fc.core import progress_iter

    archive = Path(archive)
    print("Fingerprinting the local MR2 archive (read only).", flush=True)
    checksum = file_fingerprint(archive)
    target = Path(artifact_root) / "reviewer_audit/input_cache" / checksum[:20]
    target.mkdir(parents=True, exist_ok=True)
    index_path = target / "asset_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    hashes = index.get("files", {})
    with zipfile.ZipFile(archive) as source:
        members = source.namelist()
        required = set()
        prefixes = {}
        for dataset in selected:
            candidates = [
                n for n in members if n.endswith("/" + dataset + "/dataset_items_train.json")
            ]
            if len(candidates) != 1:
                raise ProtocolError("MR2 archive needs one unambiguous root for " + dataset)
            prefix = candidates[0].rsplit("/", 1)[0] + "/"
            prefixes[dataset] = prefix
            for split in ("train", "val", "test"):
                name = prefix + "dataset_items_" + split + ".json"
                required.add(name)
                raw = json.loads(source.read(name))
                for row in raw.values() if isinstance(raw, dict) else raw:
                    if row.get("image_path"):
                        required.add(prefix + str(row["image_path"]).replace("\\", "/"))
                    for field, filename in (
                        ("direct_path", "direct_annotation.json"),
                        ("inv_path", "inverse_annotation.json"),
                    ):
                        if row.get(field):
                            name = (
                                prefix
                                + str(row[field]).replace("\\", "/").rstrip("/")
                                + "/"
                                + filename
                            )
                            if name in source.NameToInfo:
                                required.add(name)
            mapping = prefix + "source_index_map.json"
            if mapping in source.NameToInfo:
                required.add(mapping)
        absent = sorted(required - set(members))
        for i, name in enumerate(
            progress_iter(
                sorted(required & set(members)),
                enabled=progress,
                desc="MR2 audit assets",
                unit="file",
            )
        ):
            dataset = next(d for d, prefix in prefixes.items() if name.startswith(prefix))
            relative = Path(dataset) / name[len(prefixes[dataset]) :]
            destination = (target / relative).resolve()
            if not destination.is_relative_to(target.resolve()):
                raise ProtocolError("Unsafe archive asset path")
            key = relative.as_posix()
            if destination.is_file() and hashes.get(key) == file_fingerprint(destination):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".partial")
            digest = hashlib.sha256()
            with source.open(name) as reader, temporary.open("wb") as writer:
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(chunk)
                    digest.update(chunk)
            os.replace(temporary, destination)
            hashes[key] = digest.hexdigest()
            if i % 1000 == 0:
                atomic_json(index_path, {"archive_sha256": checksum, "files": hashes}, replace=True)
    atomic_json(index_path, {"archive_sha256": checksum, "files": hashes}, replace=True)
    return {dataset: str(target / dataset) for dataset in selected}, {
        "kind": "local_archive_audit_view",
        "archive": portable_path(archive),
        "archive_sha256": checksum,
        "archive_bytes": archive.stat().st_size,
        "missing_archive_assets": absent,
        "training_assets_materialized": False,
        "scope": "claim images and original JSON annotations only; never a training resource catalogue",
    }


def audit_mr2_correspondence(protocol, inputs, *, official_root=None, progress=False):
    """A lossless local ledger. A local source-index map is not official proof."""
    from .features import normalized_text
    from protograph_fc.core import progress_iter

    ledger, samples, sources, official = [], [], {}, {}
    official_root = Path(official_root) if official_root else None
    official_files = []
    official_rejection = None
    if official_root and official_root.is_dir():
        for split in ("train", "val", "test"):
            path = official_root / ("dataset_items_" + split + ".json")
            if not path.is_file():
                official = {}
                official_files = []
                break
            official_files.append({"path": portable_path(path), "sha256": file_fingerprint(path)})
            for row in read_records(path, preserve_duplicate_ids=True):
                official.setdefault((split, row["_source_id"]), []).append(row)
        demo_blobs = {
            "f2b117a0f8f34e443eca38acc10ae4eb72c0780f",
            "1b070476f6ed403ea42514189ece4b584a5bbb1b",
            "39456d24e82127b850f6c9f1d1ad2c328b5dd1ba",
        }
        observed_blobs = set()
        for item in official_files:
            content = Path(item["path"]).read_bytes()
            observed_blobs.add(
                hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            )
        if observed_blobs and observed_blobs.issubset(demo_blobs):
            official, official_files = {}, []
            official_rejection = (
                "Pinned GitHub files are five-record examples, not full official partitions."
            )
    processed_keys, original_keys = [], []
    occurrences = collections.Counter()
    for dataset, directory in sorted(inputs.items()):
        root = Path(directory)
        map_path = root / "source_index_map.json"
        mapping = json.loads(map_path.read_text(encoding="utf-8-sig")) if map_path.is_file() else {}
        if map_path.is_file():
            sources[portable_path(map_path)] = file_fingerprint(map_path)
        for split in ("train", "val", "test"):
            path = root / ("dataset_items_" + split + ".json")
            if not path.is_file():
                raise ProtocolError("Missing MR2 partition: " + str(path))
            sources[portable_path(path)] = file_fingerprint(path)
            lookup = collections.defaultdict(list)
            for item in mapping.get(split, []):
                lookup[str(item["new_id"])].append(item)
            rows = read_records(path, preserve_duplicate_ids=True)
            for row in progress_iter(
                rows,
                enabled=progress,
                total=len(rows),
                desc=f"Audit {dataset}/{split}",
                unit="claim",
            ):
                pid = row["_source_id"]
                matches = lookup.get(pid, [])
                source = matches[0] if len(matches) == 1 else {}
                oid = str(source.get("source_id", pid))
                original_split = str(source.get("source_split", split))
                original_split = "val" if original_split == "dev" else original_split
                issues = []
                if not source:
                    issues.append("missing_or_ambiguous_source_index_map")
                if original_split != split:
                    issues.append("map_declares_reassigned_split")
                if source and (
                    str(source.get("label")) != str(row.get("label"))
                    or source.get("caption") != row.get("caption")
                ):
                    issues.append("source_map_content_or_label_changed")
                text = str(row.get("caption") or row.get("claim") or row.get("text") or "")
                has_cjk = any(
                    "\u3400" <= char <= "\u4dbf"
                    or "\u4e00" <= char <= "\u9fff"
                    or "\uf900" <= char <= "\ufaff"
                    for char in text
                )
                has_latin = any("a" <= char <= "z" or "A" <= char <= "Z" for char in text)
                language_rule = has_cjk if dataset == "MR2-C" else has_latin and not has_cjk
                if not language_rule:
                    issues.append("reconstructed_language_rule_violation")
                candidates = official.get((original_split, oid), [])
                comparison = None
                if official_files:
                    if len(candidates) != 1:
                        comparison = "missing_or_ambiguous_official_identity"
                    else:
                        reference = candidates[0]
                        comparison = (
                            "MATCH"
                            if (
                                normalized_text(text)
                                == normalized_text(
                                    str(
                                        reference.get("caption")
                                        or reference.get("claim")
                                        or reference.get("text")
                                        or ""
                                    )
                                )
                                and str(row.get("label")) == str(reference.get("label"))
                            )
                            else "content_or_label_mismatch"
                        )
                    if comparison != "MATCH":
                        issues.append(comparison)
                sid = f"{dataset}::{split}::{oid}"
                # Retain duplicate observations in the audit ledger, outside training samples.

                occurrence = occurrences[(original_split, oid)]
                occurrences[(original_split, oid)] += 1
                audit_id = sid + ("::duplicate-" + str(occurrence) if occurrence else "")
                try:
                    sample, excluded = _canonical_sample(
                        protocol,
                        row,
                        source_dataset=dataset,
                        source_split=split,
                        original_id=oid,
                        image_root=root,
                        evaluation_setting="english_imbalanced",
                        include_evidence=False,
                    )
                except (ValueError, TypeError) as exc:
                    sample, excluded = None, "invalid_record: " + str(exc)
                if sample is not None:
                    sample = sample.model_copy(update={"sample_id": audit_id})
                    samples.append(sample)
                else:
                    issues.append("preprocessing_excluded")
                # Retrieval URL reuse is a diagnostic only. It is not evidence
                # that a URL is the authoritative fact-check source/event ID,
                # and does not introduce another grouping signal.
                from .readers import MR2EvidenceReader
                from .overlap import document_key

                loader = MR2EvidenceReader(dataset, root)
                urls = set()
                for kind, field in (("direct", "direct_path"), ("inverse", "inv_path")):
                    if row.get(field):
                        directory = root / str(row[field])
                        try:
                            atoms = (
                                loader._direct_atoms(sid, split, directory)
                                if kind == "direct"
                                else loader._inverse_atoms(sid, split, directory)
                            )
                            urls.update(key for atom in atoms if (key := document_key(atom.url)))
                        except (ValueError, OSError, TypeError):
                            issues.append("invalid_retrieval_annotation")
                ledger.append(
                    {
                        "sample_id": audit_id,
                        "source_dataset": dataset,
                        "local_split": split,
                        "processed_id": pid,
                        "original_sample_id": oid,
                        "map_source_split": original_split,
                        "label": row.get("label"),
                        "assigned_language": "zh" if dataset == "MR2-C" else "en",
                        "language_basis": "reconstructed_CJK_Latin_rule_not_official_platform_membership",
                        "language_rule_matches": language_rule,
                        "official_comparison": comparison,
                        "caption_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "retained_for_overlap": sample is not None,
                        "exclusion_reason": excluded,
                        "image_sha256": sample_contract(sample).get("image_sha256", [])
                        if sample
                        else [],
                        "retrieved_document_keys": sorted(urls),
                        "issues": issues,
                    }
                )
                processed_keys.append((dataset, split, pid))
                original_keys.append((original_split, oid))
    pcounts, ocounts = collections.Counter(processed_keys), collections.Counter(original_keys)
    for row, pkey, okey in zip(ledger, processed_keys, original_keys):
        if pcounts[pkey] > 1:
            row["issues"].append("duplicate_processed_id")
        if ocounts[okey] > 1:
            row["issues"].append("duplicate_reconstructed_original_id")
    observed = set(original_keys)
    missing = (
        [
            {"kind": "missing_official_sample", "official_split": split, "original_sample_id": oid}
            for split, oid in sorted(set(official) - observed)
        ]
        if official_files
        else None
    )
    # Numeric holes are candidates only: dense numbering does not prove that
    # these records existed or explain the historical 918-sample discrepancy.
    holes = {}
    for split in ("train", "val", "test"):
        values = {int(oid) for s, oid in original_keys if s == split and oid.isdigit()}
        holes[split] = (
            sorted(set(range(max(values) + 1)) - values)
            if values and max(values) <= 2 * len(values)
            else None
        )
    summary = {
        "local_records": len(ledger),
        "retained_for_overlap": len(samples),
        "source_fingerprints": sources,
        "official_snapshot_files": official_files,
        "official_records": sum(map(len, official.values())) if official_files else None,
        "official_missing_samples": missing,
        "local_map_identity_basis": "reconstructed_merged_release_partition_and_source_id",
        "numeric_source_index_holes": holes,
        "index_holes_are_proven_missing_samples": False,
        "local_issue_counts": dict(
            collections.Counter(issue for row in ledger for issue in row["issues"])
        ),
        "official_origin_authenticated": False,
        "official_snapshot_rejection_reason": official_rejection,
        "official_partition_preservation_verified": False,
    }
    return samples, ledger, summary


def mr2_upstream_evidence(path):
    """Verify cached upstream files against their pinned content identities."""
    if not path or not Path(path).is_file():
        return {
            "repository": "https://github.com/THU-BPM/MR2",
            "status": "UNVERIFIED",
            "reason": "No upstream acquisition evidence is available; reconstructed local maps are not official authentication.",
        }
    path = Path(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    checks = []
    names = {"README.md": record.get("readme_git_blob")}
    examples = record.get("repository_examples", {})
    names.update(
        {
            "examples/dataset_items_" + split + ".json": examples.get(split + "_git_blob")
            for split in ("train", "val", "test")
        }
    )
    for name, expected in names.items():
        source = path.parent / name
        observed = None
        if source.is_file():
            content = source.read_bytes()
            observed = hashlib.sha1(
                b"blob " + str(len(content)).encode() + b"\0" + content
            ).hexdigest()
        checks.append(
            {
                "path": name,
                "expected_git_blob": expected,
                "observed_git_blob": observed,
                "status": "VERIFIED" if expected and observed == expected else "UNVERIFIED",
            }
        )
    return {
        **record,
        "evidence_file_sha256": file_fingerprint(path),
        "pinned_file_verification": checks,
        "full_official_release_authenticated": False,
    }


def mr2_distributions(ledger):
    """Observed records and retained preprocessing populations, by split/class/language."""
    result = {}
    for source in ("MR2-Bi", "MR2-E", "MR2-C"):
        rows = [r for r in ledger if source == "MR2-Bi" or r["source_dataset"] == source]
        result[source] = {}
        for split in ("train", "val", "test", "all"):
            subset = [r for r in rows if split == "all" or r["local_split"] == split]
            result[source][split] = {
                "observed": len(subset),
                "retained": sum(r["retained_for_overlap"] for r in subset),
                "labels": dict(collections.Counter(str(r["label"]) for r in subset)),
                "assigned_languages": dict(
                    collections.Counter(r["assigned_language"] for r in subset)
                ),
                "language_assignment_verified_against_official_platform": False,
            }
    return result
