"""Content-bound resources and prediction-recomputed completion records."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from protograph_fc.config import portable_path, evidence_budget

from protograph_fc.science.artifacts import (
    atomic_json,
    file_fingerprint,
    fingerprint,
    validate_artifact,
)
from protograph_fc.science.datasets import load_manifest_bundle, read_records
from protograph_fc.science.protocol import require_immutable_revision
from protograph_fc.science.retrieval import assert_membership, resolve_retrieval
from .registry import FROZEN, SEEDS, architecture_id, implementation_hash
from .statistics import classification_metrics, validate_predictions


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_resources(entry, *, benchmark, split_protocol, permit_fixture=False):
    protocol, splits = load_manifest_bundle(entry["manifests"], permit_smoke=permit_fixture)
    if protocol["benchmark"] != benchmark or protocol["evaluation_variant"] != split_protocol:
        raise ValueError("Wrong benchmark/split resource binding")
    if protocol["architecture_fingerprint"] != FROZEN or protocol["features"]["metadata_only"]:
        raise ValueError("Primary experiments require frozen full semantic architecture resources")
    if not permit_fixture:
        for model in protocol["encoders"].values():
            require_immutable_revision(model["revision"])
    index = validate_artifact(entry["indexes"], kind="indexes")
    retrieval = validate_artifact(entry["retrieval"], kind="retrieval")
    if (
        retrieval["dependencies"]["protocol"] != protocol["fingerprint"]
        or retrieval["dependencies"]["index_identity"] != index["identity"]
    ):
        raise ValueError("Retrieval and physical index lineage mismatch")
    contract = read_json(Path(entry["indexes"]) / "index_contract.json")
    expected = {
        "benchmark": benchmark,
        "task": protocol["task"],
        "protocol_id": protocol["protocol_id"],
        "retrieval": resolve_retrieval(protocol),
        "evidence_policy": protocol["evidence_policy"],
        "feature_schema": protocol["features"],
        "graph_schema": protocol["graph"]["schema_version"],
        "implementation": protocol["implementation_fingerprint"],
        "training_manifest": protocol["manifest_fingerprints"]["train"],
    }
    if contract != expected:
        raise ValueError("Index contract mismatch: disjoint training needs its own rebuilt index")
    docs = read_records(Path(entry["indexes"]) / "doc_store.jsonl")
    assert_membership(docs, protocol, {s.sample_id for s in splits["train"]})
    if fingerprint(docs) != index["dependencies"]["training_membership"]:
        raise ValueError("Index membership hash mismatch")
    store = {d["corpus_id"]: d for d in docs}
    for split, samples in splits.items():
        rows = read_records(Path(entry["retrieval"]) / benchmark / (split + ".jsonl"))
        if len(rows) != len(samples) or {r["sample_id"] for r in rows} != {
            s.sample_id for s in samples
        }:
            raise ValueError("Retrieval must cover every partition ID exactly once")
        if len({r["sample_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate retrieval sample IDs")
        for row in rows:
            if len(row["hits"]) > evidence_budget(protocol) or len(
                {h["atom_id"] for h in row["hits"]}
            ) != len(row["hits"]):
                raise ValueError("Noncanonical retained evidence set")
            for hit in row["hits"]:
                doc = store.get(hit["corpus_id"])
                if doc is None or any(
                    hit.get(k) != doc.get(k)
                    for k in ("atom_id", "text", "url", "image_path", "source_id", "provenance")
                ):
                    raise ValueError("Retrieved evidence is not the bound training-index document")
    return (
        protocol,
        splits,
        {
            "dataset_fingerprint": protocol["dataset_fingerprint"],
            "protocol_fingerprint": protocol["fingerprint"],
            "retrieval_fingerprint": retrieval["identity"],
            "index_fingerprint": index["identity"],
            "source_manifest_hashes": protocol["manifest_fingerprints"],
            "data_scope": protocol["scope"],
            "resource_paths": {
                k: portable_path(entry[k]) for k in ("manifests", "indexes", "retrieval")
            },
        },
    )


def seal_config(run, binding):
    result = copy.deepcopy(run)
    result.update(binding, binding_status="BOUND", implementation_fingerprint=implementation_hash())
    result.pop("configuration_fingerprint", None)
    result["configuration_fingerprint"] = fingerprint(
        {k: v for k, v in result.items() if k not in {"status", "block_reason"}}
    )
    return result


def validate_config(config):
    actual = fingerprint(
        {
            k: v
            for k, v in config.items()
            if k not in {"configuration_fingerprint", "status", "block_reason"}
        }
    )
    if config.get("binding_status") != "BOUND" or config["configuration_fingerprint"] != actual:
        raise ValueError("Configuration is unbound or changed after freeze")
    if (
        config["implementation_fingerprint"] != implementation_hash()
        or config["frozen_architecture_fingerprint"] != FROZEN
    ):
        raise ValueError("Experimental implementation changed; re-register affected experiments")
    diagnostic = config.get("execution_category") == "diagnostic_e2e"
    if diagnostic and (
        config.get("publication_eligible") is not False
        or config["experiment_id"] != "A06"
        or config["benchmark"] != "MR2-Bi"
        or type(config["seed"]) is not int
        or not 0 <= config["seed"] < 2**32
    ):
        raise ValueError("Invalid non-publication diagnostic run")
    if (config["seed"] not in SEEDS and not diagnostic) or config[
        "run_id"
    ] != f"{config['experiment_id']}_seed{config['seed']}":
        raise ValueError("Noncanonical seed/run identity")
    if config["architecture_fingerprint"] != architecture_id(
        config["model_family"], config["mechanisms"]
    ):
        raise ValueError("Baseline/mechanism architecture identity mismatch")
    if config["status"] == "BLOCKED":
        raise ValueError("Blocked external implementation cannot execute")


def checkpoint_identity(path, config, *, stage, graph_dependency=None):
    import torch

    validate_config(config)
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    signature = {
        key: config[key]
        for key in (
            "configuration_fingerprint",
            "architecture_fingerprint",
            "dataset_fingerprint",
            "retrieval_fingerprint",
            "protocol_fingerprint",
            "seed",
            "model_family",
        )
    }
    if checkpoint["signature"] != signature or checkpoint["stage"] != stage:
        raise ValueError("Checkpoint configuration/seed/task identity mismatch")
    if checkpoint.get("graph_dependency") != graph_dependency:
        raise ValueError("Verifier graph checkpoint SHA/feature dependency mismatch")
    return {
        "sha256": file_fingerprint(path),
        "signature": signature,
        "stage": stage,
        "runtime_fingerprint": checkpoint.get("runtime", {}).get("runtime_fingerprint"),
    }


def finalize_result(directory, config, *, expected_ids, graph_dependency=None, fixture=False):
    directory = Path(directory)
    validate_config(config)
    if (directory / "result.json").exists():
        existing = validate_result(
            directory,
            allow_fixture=fixture,
            allow_subset=config["data_scope"] == "subset",
            allow_diagnostic=config.get("execution_category") == "diagnostic_e2e",
        )
        if existing["configuration"] != config or existing["test_ids_fingerprint"] != fingerprint(
            sorted(expected_ids)
        ):
            raise ValueError("Completed result belongs to different configuration/test instances")
        return existing
    metrics = {}
    for level, name in [
        (
            "full_system" if config["mechanisms"]["graph_conditioning"] else "graph_free",
            "system_predictions.jsonl",
        ),
        ("verifier_component", "verifier_predictions.jsonl"),
        *(
            [("graph_only", "graph_predictions.jsonl")]
            if config["mechanisms"]["graph_conditioning"]
            else []
        ),
    ]:
        rows = read_records(directory / name)
        validate_predictions(rows, classes=config["classes"], expected_ids=expected_ids)
        metrics[level] = classification_metrics(rows, config["classes"])
    verifier_identity = checkpoint_identity(
        directory / "verifier/best.pt", config, stage="verifier", graph_dependency=graph_dependency
    )
    if config["mechanisms"]["graph_conditioning"]:
        actual = checkpoint_identity(directory / "graph/best.pt", config, stage="graph")
        if actual != graph_dependency:
            raise ValueError("Graph weights changed since verifier training")
    from .recovery import publish_json_once

    publish_json_once(directory / "metrics.json", metrics)
    files = {
        p.relative_to(directory).as_posix(): file_fingerprint(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "result.json"
    }
    record = {
        "schema_version": "evigraph-result-v3",
        "status": "COMPLETED",
        "actual_execution": True,
        "category": "synthetic_fixture"
        if fixture
        else (
            "diagnostic_e2e"
            if config.get("execution_category") == "diagnostic_e2e"
            else "debug_subset"
            if config["data_scope"] == "subset"
            else "canonical_evigraph"
        ),
        "publication_eligible": not fixture
        and config["data_scope"] == "full"
        and config.get("execution_category") != "diagnostic_e2e",
        "runtime_fingerprint": verifier_identity["runtime_fingerprint"],
        "execution_fingerprint": fingerprint(
            {
                "configuration": config["configuration_fingerprint"],
                "runtime": verifier_identity["runtime_fingerprint"],
            }
        ),
        "run_id": config["run_id"],
        "experiment_id": config["experiment_id"],
        "seed": config["seed"],
        "configuration": config,
        "test_ids_fingerprint": fingerprint(sorted(expected_ids)),
        "graph_dependency": graph_dependency,
        "files": files,
        "metrics": metrics,
    }
    atomic_json(directory / "result.json", record)
    return validate_result(
        directory,
        allow_fixture=fixture,
        allow_subset=config["data_scope"] == "subset",
        allow_diagnostic=config.get("execution_category") == "diagnostic_e2e",
    )


def validate_result(directory, *, allow_fixture=False, allow_subset=False, allow_diagnostic=False):
    directory = Path(directory)
    result = read_json(directory / "result.json")
    if (
        result.get("schema_version") != "evigraph-result-v3"
        or result.get("status") != "COMPLETED"
        or result.get("actual_execution") is not True
    ):
        raise ValueError("Incomplete/unexecuted result artifact")
    if (
        result["category"] != "canonical_evigraph"
        and not (allow_fixture and result["category"] == "synthetic_fixture")
        and not (allow_subset and result["category"] == "debug_subset")
        and not (allow_diagnostic and result["category"] == "diagnostic_e2e")
    ):
        raise ValueError("Fixture/historical/published scores cannot enter canonical tables")
    config = result["configuration"]
    validate_config(config)
    if config.get("execution_category") == "diagnostic_e2e" and (
        result["category"] not in {"diagnostic_e2e", "synthetic_fixture"}
        or result.get("publication_eligible") is not False
    ):
        raise ValueError("Diagnostic execution cannot certify canonical results")
    if (
        result["category"] == "diagnostic_e2e"
        and config.get("execution_category") != "diagnostic_e2e"
    ):
        raise ValueError("Diagnostic result/configuration mismatch")
    if any(result[k] != config[k] for k in ("run_id", "experiment_id", "seed")):
        raise ValueError("Result envelope/configuration identity mismatch")
    if (
        not allow_fixture
        and config["data_scope"] != "full"
        and not (
            allow_subset
            and config["data_scope"] == "subset"
            and result["category"] in {"debug_subset", "diagnostic_e2e"}
        )
    ):
        raise ValueError("Smoke data cannot certify a full benchmark")
    for name, sha in result["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_fingerprint(path) != sha:
            raise ValueError("Result payload tampered or missing: " + name)
    rows = read_records(directory / "system_predictions.jsonl")
    ids = [r["sample_id"] for r in rows]
    if fingerprint(sorted(ids)) != result["test_ids_fingerprint"]:
        raise ValueError("Test instance identity mismatch")
    for level, metric in result["metrics"].items():
        name = {
            "graph_only": "graph_predictions.jsonl",
            "verifier_component": "verifier_predictions.jsonl",
        }.get(level, "system_predictions.jsonl")
        level_rows = read_records(directory / name)
        validate_predictions(level_rows, classes=config["classes"], expected_ids=ids)
        if classification_metrics(level_rows, config["classes"]) != metric:
            raise ValueError("Metrics do not match primary predictions")
    verifier_identity = checkpoint_identity(
        directory / "verifier/best.pt",
        config,
        stage="verifier",
        graph_dependency=result["graph_dependency"],
    )
    if result.get("runtime_fingerprint") != verifier_identity["runtime_fingerprint"]:
        raise ValueError("Result runtime differs from its exact verifier checkpoint")
    if config["mechanisms"]["graph_conditioning"]:
        if (
            checkpoint_identity(directory / "graph/best.pt", config, stage="graph")
            != result["graph_dependency"]
        ):
            raise ValueError("Graph lineage substitution")
        import numpy as np

        graph_rows = {
            r["sample_id"]: r for r in read_records(directory / "graph_predictions.jsonl")
        }
        verifier_rows = {
            r["sample_id"]: r for r in read_records(directory / "verifier_predictions.jsonl")
        }
        for row in rows:
            sid = row["sample_id"]
            expected = 0.3 * np.array(graph_rows[sid]["probabilities"]) + 0.7 * np.array(
                verifier_rows[sid]["probabilities"]
            )
            if not np.allclose(expected, row["probabilities"], atol=1e-6):
                raise ValueError("System probabilities violate the canonical fusion policy")
    else:
        import numpy as np

        verifier_rows = {
            r["sample_id"]: r for r in read_records(directory / "verifier_predictions.jsonl")
        }
        if any(
            not np.allclose(
                row["probabilities"], verifier_rows[row["sample_id"]]["probabilities"], atol=1e-6
            )
            for row in rows
        ):
            raise ValueError(
                "Graph-free system must use its independently trained verifier probabilities"
            )
    return result
