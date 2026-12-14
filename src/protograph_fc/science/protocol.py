from __future__ import annotations

import copy


import re

from pathlib import Path

from .artifacts import file_fingerprint, fingerprint

from .architecture import (
    ARCHITECTURE_VERSION,
    GRAPH_SCHEMA,
    architecture_fingerprint,
    prediction_policy,
    resolve_mechanisms,
)

SEEDS = [13, 44, 123, 256, 2024]

BENCHMARKS = {"MR2-E", "MR2-C", "MR2-Bi", "M4FC", "MCFEND"}

IMPLEMENTATION_VERSION = "evigraph-foundation-v1"


class ProtocolError(ValueError):
    pass


def require_immutable_revision(revision: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}|local-sha256:[0-9a-f]{64}", revision):
        raise ProtocolError(
            "Immutable encoder revisions are required; initialize the configured model cache."
        )


def implementation_fingerprint() -> str:
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    paths = [
        *package.rglob("*.py"),
        *root.glob("*.py"),
        *(root / "script").glob("*.py"),
        root / "configs/architecture.yaml",
    ]
    return fingerprint({p.relative_to(root).as_posix(): file_fingerprint(p) for p in sorted(paths)})


def load_protocol(
    path: str | Path, benchmark: str, *, evaluation_variant: str | None = None
) -> dict:
    if isinstance(path, dict):
        raw = copy.deepcopy(path)
    else:
        from protograph_fc.config import read_yaml

        loaded = read_yaml(path)
        raw = loaded.get("protocol", loaded)
    if (
        raw.get("schema_version") not in {"evigraph-protocol-v1", "evigraph-protocol-v2"}
        or raw.get("category") != "canonical"
    ):
        raise ProtocolError("Canonical protocol schema/category required")
    if benchmark not in BENCHMARKS or benchmark not in raw.get("benchmarks", {}):
        raise ProtocolError("Unknown canonical benchmark")
    if raw.get("seeds") != SEEDS:
        raise ProtocolError("Canonical seeds must be 13, 44, 123, 256, 2024")
    if evaluation_variant is None:
        evaluation_variant = raw["benchmarks"][benchmark].get(
            "main_split_protocol", "source_partitions"
        )
    if evaluation_variant not in (
        "source_partitions",
        "semantic_group_disjoint",
        "legacy_caption_grouped",
    ):
        raise ProtocolError("Unknown split protocol")
    if evaluation_variant == "legacy_caption_grouped" and not benchmark.startswith("MR2-"):
        raise ProtocolError("Caption-grouped restoration applies only to MR2")
    result = {k: copy.deepcopy(v) for k, v in raw.items() if k != "benchmarks"}
    result.update(copy.deepcopy(raw["benchmarks"][benchmark]))
    result.update(
        benchmark=benchmark,
        protocol_id="canonical-v1-" + evaluation_variant,
        evaluation_variant=evaluation_variant,
        implementation_version=IMPLEMENTATION_VERSION,
    )
    if raw["schema_version"] == "evigraph-protocol-v2":
        result.update(
            protocol_id="canonical-v2-" + evaluation_variant,
            architecture_version=ARCHITECTURE_VERSION,
        )
        _resolve_architecture(result)
    result["split_policy"].update(
        preserve_source_partitions=evaluation_variant == "source_partitions",
        partition_assignment="source_manifest"
        if evaluation_variant == "source_partitions"
        else "versioned_overlap_components",
    )
    if evaluation_variant == "legacy_caption_grouped":
        from protograph_fc.config import mr2_split_options

        result["split_policy"].update(
            partition_assignment="legacy_normalized_caption_groups",
            legacy_caption_grouping=mr2_split_options(result.get("legacy_caption_grouping")),
            historical_split_ID_equivalence="UNVERIFIED_WITHOUT_ORIGINAL_RUN_MANIFESTS",
            official_partition_claim=False,
        )
    if result["graph"]["representation_dim"] != 1536 or result["graph"]["source_pooling"] != "mean":
        raise ProtocolError("Phase 01 preserves the verified graph representation/source pooling")
    from protograph_fc.config import evidence_budget

    if evidence_budget(result) != evidence_budget():
        raise ProtocolError("Evidence K must match the registered common YAML protocol")
    if result["graph"]["builder"]["max_retrieval_hits"] != evidence_budget(result):
        raise ProtocolError("Graph and retrieval evidence limits must agree")
    if benchmark == "M4FC" and (
        result["task"] != "verdict_prediction" or result["training_variant"] != "english_imbalanced"
    ):
        raise ProtocolError(
            "M4FC canonical training requires English imbalanced verdict prediction"
        )
    return result


def bind_protocol(
    protocol: dict, *, dataset_fingerprint: str, manifest_fingerprints: dict, scope: str
) -> dict:
    result = copy.deepcopy(protocol)
    result.pop("fingerprint", None)
    if result.get("architecture_version") == ARCHITECTURE_VERSION:
        _resolve_architecture(result)
    if not dataset_fingerprint or set(manifest_fingerprints) != {"train", "val", "test"}:
        raise ProtocolError("Dataset and all split fingerprints are required")
    result.update(
        dataset_fingerprint=dataset_fingerprint,
        dataset_version="sha256:" + dataset_fingerprint,
        manifest_fingerprints=manifest_fingerprints,
        scope=scope,
        implementation_fingerprint=implementation_fingerprint(),
    )
    result["fingerprint"] = fingerprint(result)
    return result


def assert_bound(protocol: dict, *, permit_smoke: bool = False) -> None:
    if not protocol.get("dataset_fingerprint") or not protocol.get("manifest_fingerprints"):
        raise ProtocolError("Unbound dataset/manifests: SERVER_REQUIRED before production use")
    if protocol.get("scope") not in {"full", "subset"} and not permit_smoke:
        raise ProtocolError("A smoke fixture is not a full benchmark/training artifact")
    claimed = protocol.get("fingerprint")
    if claimed != fingerprint({k: v for k, v in protocol.items() if k != "fingerprint"}):
        raise ProtocolError("Protocol content fingerprint mismatch")
    if protocol.get("implementation_fingerprint") != implementation_fingerprint():
        raise ProtocolError("Implementation changed: rebuild the canonical artifact")
    if protocol.get("architecture_version") == ARCHITECTURE_VERSION and protocol.get(
        "architecture_fingerprint"
    ) != architecture_fingerprint(
        protocol.get("mechanisms"),
        model_family=protocol.get("model_family", "evigraph_semantic_v2"),
    ):
        raise ProtocolError("Architecture changed: rebuild compatible artifacts")


def validate_encoder_scope(protocol: dict, *, permit_smoke: bool, injected: bool) -> None:
    if permit_smoke and protocol.get("scope") != "smoke":
        raise ProtocolError(
            "Test encoders require smoke manifests; full-scope synthetic artifacts are prohibited"
        )
    if injected and not permit_smoke:
        raise ProtocolError("Dependency-injected encoders are test-only and require smoke scope")


def _resolve_architecture(protocol: dict) -> None:
    switches = resolve_mechanisms(protocol.get("mechanisms"))
    family = protocol.get("model_family", "evigraph_semantic_v2")
    if family not in {"evigraph_semantic_v2", "graph_free_verifier_v2"}:
        raise ProtocolError(
            "Unimplemented or historically aliased architecture cannot enter a canonical protocol"
        )
    if family == "graph_free_verifier_v2" and switches["graph_conditioning"]:
        raise ProtocolError("Graph-free verifier must disable graph conditioning")
    protocol.update(
        model_family=family,
        mechanisms=switches,
        architecture_fingerprint=architecture_fingerprint(switches, model_family=family),
    )
    protocol["graph"].update(schema_version=GRAPH_SCHEMA, encoder=family)
    protocol["graph"]["builder"]["mechanisms"] = switches
    protocol["prediction_policy"] = prediction_policy(
        len(set(protocol["label_mapping"].values())), graph_enabled=switches["graph_conditioning"]
    )
