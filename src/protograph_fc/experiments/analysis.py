"""Primary-artifact supplementary analyses and human-annotation preparation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from protograph_fc.config import portable_path

from protograph_fc.science.artifacts import (
    atomic_json,
    file_fingerprint,
    validate_artifact,
)
from protograph_fc.science.datasets import load_manifest_bundle, read_records
from protograph_fc.science.retrieval import CanonicalRetriever
from protograph_fc.schemas import UnifiedSample
from .artifacts import read_json, validate_result
from .attribution import deletion_sample, summarize_deletion
from .generalization import evaluate_subsets, filtered_subsets, intervene, language_slices
from .retrieval_evaluation import blinded_annotation, retrieve_channels, retrieval_metrics


def analysis_rows(kind, primary):
    rows = []
    if kind == "attribution":
        summary = summarize_deletion(
            primary["instances"], repetitions=primary.get("bootstrap_repetitions", 2000)
        )
        if summary["status"] != "COMPLETED":
            return [{"experiment": primary["run_id"], "status": "FAILED_INCOMPLETE", "mean": ""}]
        for strategy, stats in summary["strategies"].items():
            for metric, values in stats.items():
                rows.append(
                    {
                        "experiment": primary["run_id"],
                        "strategy": strategy,
                        "metric": metric,
                        "status": "COMPLETED" if values.get("n", 0) else "UNAVAILABLE",
                        "mean": values.get("mean", ""),
                        "ci_low": values.get("percentile95_ci", ["", ""])[0],
                        "ci_high": values.get("percentile95_ci", ["", ""])[1],
                        "n_original_instances": values.get("n", 0),
                        "coverage": summary["coverage"],
                        "level": "inference_sensitivity",
                    }
                )
    elif kind in {"filtered_tests", "language_slices"}:
        for name, values in primary["evaluations"].items():
            metric = values.get("metrics")
            rows.append(
                {
                    "experiment": primary["run_id"],
                    "subset": name,
                    "status": values.get("status", "COMPLETED"),
                    "macro_f1": metric["macro_f1"] if metric else "",
                    "accuracy": metric["accuracy"] if metric else "",
                    "n": metric["n"] if metric else "",
                    "coverage": values.get("coverage", ""),
                    "level": "filtered_test_existing_checkpoint",
                }
            )
    elif kind == "retrieval_quality":
        metrics = retrieval_metrics(
            primary["private_key"],
            primary["annotations"],
            selected_sample_ids=primary["selected_sample_ids"],
            eligible_claims_by_channel=primary.get("eligible_claims_by_channel"),
        )
        if metrics["status"] != "COMPLETED_HUMAN_ANNOTATION":
            return [
                {
                    "experiment": "retrieval_annotation",
                    "status": metrics["status"],
                    "metric": "",
                    "mean": "",
                }
            ]
        for channel, values in metrics["channels"].items():
            for name in (
                "precision_at_12",
                "evidence_coverage_at_12",
                "verification_useful_rate",
                "irrelevant_rate",
                "near_duplicate_rate",
            ):
                rows.append(
                    {
                        "experiment": "retrieval_annotation",
                        "channel": channel,
                        "metric": name,
                        "status": "COMPLETED",
                        "mean": values[name],
                    }
                )
    elif kind == "efficiency":
        required = {
            "device",
            "vram_bytes",
            "disk_bytes",
            "batch_size",
            "warmup_steps",
            "measured_steps",
            "synchronized_cuda",
            "train_seconds",
            "latency_seconds",
            "peak_allocated_bytes",
            "parameters",
            "prediction_count",
        }
        if (
            not required.issubset(primary)
            or primary["synchronized_cuda"] is not True
            or primary["measured_steps"] < 1
        ):
            raise ValueError("Incomplete actual computational-efficiency measurement")
        for name in ("train_seconds", "latency_seconds", "peak_allocated_bytes", "parameters"):
            rows.append(
                {
                    "experiment": primary["run_id"],
                    "metric": name,
                    "mean": primary[name],
                    "status": "COMPLETED",
                }
            )
    else:
        raise ValueError("Unsupported table supplement")
    return rows


def publish_analysis(
    directory,
    kind,
    primary,
    *,
    sources,
    fixture=False,
    subset=False,
    status="COMPLETED",
    diagnostic=False,
):
    directory = Path(directory)
    if (directory / "analysis.json").exists():
        previous = read_json(directory / "analysis.json")
        if (
            previous["kind"] != kind
            or previous["sources"] != sources
            or read_json(directory / "primary.json") != primary
            or any(file_fingerprint(p) != sha for p, sha in previous["files"].items())
        ):
            raise ValueError("Existing analysis differs from the requested source/primary artifact")
        return directory / "analysis.json"
    directory.mkdir(parents=True, exist_ok=True)
    from .recovery import publish_json_once

    publish_json_once(directory / "primary.json", primary)
    artifact = {
        "schema_version": "evigraph-analysis-v3",
        "kind": kind,
        "status": status,
        "category": "synthetic_fixture"
        if fixture
        else (
            "diagnostic_e2e" if diagnostic else "debug_subset" if subset else "canonical_evigraph"
        ),
        "publication_eligible": not fixture and not subset and not diagnostic,
        "sources": sources,
        "primary": portable_path(directory / "primary.json"),
        "files": {
            portable_path(directory / "primary.json"): file_fingerprint(directory / "primary.json")
        },
        "table_rows": analysis_rows(kind, primary) if kind != "integrity" else [],
    }
    atomic_json(directory / "analysis.json", artifact)
    return directory / "analysis.json"


def execute_analysis(root, config, entry, stage):
    from .runtime import load_system

    result_path = Path(root) / "runs" / config["run_id"]
    diagnostic = config.get("execution_category") == "diagnostic_e2e"
    validated = validate_result(
        result_path, allow_subset=config["data_scope"] == "subset", allow_diagnostic=diagnostic
    )
    target = Path(root) / "analyses" / config["run_id"]
    sources = [
        {
            "kind": "validated_result",
            "path": portable_path(result_path),
            "result_sha256": file_fingerprint(result_path / "result.json"),
        }
    ]
    if stage == "filtered_test_inference":
        protocol, splits = load_manifest_bundle(entry["manifests"])
        if not entry.get("overlap_audit") or not entry.get("threshold_provenance"):
            raise ValueError(
                "Filtered-test analysis needs an overlap audit and independent development threshold provenance. Supply dataset.threshold_provenance, or select available analyze.kinds; no labels/provenance are invented."
            )
        audit = read_json(entry["overlap_audit"])
        overlap_record = validate_artifact(Path(entry["overlap_audit"]).parent, kind="overlap")
        if overlap_record["dependencies"].get("protocol") != protocol["fingerprint"]:
            raise ValueError("Overlap audit must be explicitly bound to this protocol fingerprint")
        reports = filtered_subsets(
            [s for rows in splits.values() for s in rows],
            audit,
            threshold_provenance=entry["threshold_provenance"],
            event_definition=entry.get("event_definition"),
        )
        predictions = read_records(result_path / "system_predictions.jsonl")
        primary = {
            "run_id": config["run_id"],
            "evaluations": evaluate_subsets(reports, predictions, classes=config["classes"]),
        }
        publish_analysis(
            target / "filtered_tests",
            "filtered_tests",
            primary,
            sources=sources,
            subset=config["data_scope"] == "subset",
            diagnostic=diagnostic,
        )
        publish_analysis(
            target / "language_slices",
            "language_slices",
            {
                "run_id": config["run_id"],
                "evaluations": language_slices(splits["test"], predictions, config["classes"]),
            },
            sources=sources,
            subset=config["data_scope"] == "subset",
            diagnostic=diagnostic,
        )
        return
    system, data, _ = load_system(root, config)
    if stage == "deletion_evaluation":
        records = [
            deletion_sample(
                UnifiedSample.model_validate(r["sample"]), r["hits"], system, seed=config["seed"]
            )
            for r in data["test"]
        ]
        publish_analysis(
            target / "attribution",
            "attribution",
            {"run_id": config["run_id"], "instances": records},
            sources=sources,
            subset=config["data_scope"] == "subset",
            diagnostic=diagnostic,
        )
    elif stage == "integrity_inference":
        docs = read_records(Path(entry["indexes"]) / "doc_store.jsonl")
        records = []
        for row in data["test"]:
            sample = UnifiedSample.model_validate(row["sample"])
            original = system(sample, row["hits"])
            interventions = {}
            for kind in (
                "metadata_only",
                "identifier_permutation",
                "duplicate_filtered",
                "same_event_excluded",
                "random_replacement",
                "source_identity_masked",
            ):
                try:
                    other, hits = intervene(
                        sample,
                        row["hits"],
                        kind,
                        seed=config["seed"],
                        training_documents=docs,
                        event_definition=entry.get("event_definition"),
                    )
                    outcome = system(other, hits, metadata_only=kind == "metadata_only")
                    if kind == "identifier_permutation" and not np.allclose(
                        original["probabilities"], outcome["probabilities"], atol=1e-6
                    ):
                        raise AssertionError("Identifier permutation changes canonical predictions")
                    interventions[kind] = {
                        "status": "COMPLETED",
                        "probabilities": outcome["probabilities"],
                        "retained_ids": [h["atom_id"] for h in hits],
                        "distribution": "inference intervention; model trained on original distribution",
                    }
                except ValueError as exc:
                    interventions[kind] = {"status": "BLOCKED", "reason": str(exc)}
            records.append(
                {
                    "sample_id": sample.sample_id,
                    "original": original["probabilities"],
                    "interventions": interventions,
                }
            )
        publish_analysis(
            target / "integrity",
            "integrity",
            {
                "run_id": config["run_id"],
                "instances": records,
                "canonical_source_result": validated["run_id"],
            },
            sources=sources,
            subset=config["data_scope"] == "subset",
            diagnostic=diagnostic,
        )
    else:
        raise ValueError("Unknown analysis stage")


def execute_retrieval(root, entry, *, size=200, seed=13, diagnostic=False):
    protocol, splits = load_manifest_bundle(entry["manifests"])
    from .retrieval_evaluation import stratified_sample
    from .recovery import publish_json_once, publish_jsonl_once

    samples = stratified_sample(splits["test"], size=size, seed=seed)
    retrieval = retrieve_channels(lambda: CanonicalRetriever(entry["indexes"], protocol), samples)
    annotation = blinded_annotation(samples, retrieval, size=size, seed=seed)
    target = Path(root) / "analyses/retrieval_annotation"
    target.mkdir(parents=True, exist_ok=True)
    publish_jsonl_once(target / "annotator_a.jsonl", annotation["public_items"])
    publish_jsonl_once(target / "annotator_b.jsonl", annotation["public_items"])
    publish_json_once(
        target / "private_key.json", {k: v for k, v in annotation.items() if k != "public_items"}
    )
    publish_json_once(target / "channel_retrieval.json", retrieval)
    publish_analysis(
        target / "pending_quality",
        "retrieval_quality",
        {**annotation, "annotations": []},
        sources=[
            {
                "kind": "bound_training_index",
                "path": entry["indexes"],
                "protocol": protocol["fingerprint"],
            }
        ],
        subset=protocol["scope"] == "subset",
        diagnostic=diagnostic,
    )
