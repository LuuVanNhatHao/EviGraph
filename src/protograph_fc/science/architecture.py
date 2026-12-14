"""Versioned architectural interventions; no training or model loading."""

from __future__ import annotations

from pathlib import Path

from .artifacts import file_fingerprint, fingerprint

ARCHITECTURE_VERSION = "evigraph-architecture-v2"
GRAPH_SCHEMA = "evigraph-graph-v2"
PREDICTION_POLICY = "evigraph-probability-argmax-v2"
DEFAULT_MECHANISMS = {
    "retrieval_edge_weighting": True,
    "claim_aware_pooling": True,
    "relation_typing": True,
    "claim_evidence_relations": True,
    "same_source_relations": True,
    "source_readout": True,
    "source_pathway": True,
    "graph_conditioning": True,
    "retrieved_evidence": True,
    "claim_images": True,
}
ARCHITECTURE_SOURCES = (
    "models/graph.py",
    "models/verifier.py",
    "models/encoders.py",
    "models/objectives.py",
    "models/baselines.py",
    "models/fusion.py",
    "graph/builder.py",
    "graph/tensors.py",
    "graph/features.py",
    "science/features.py",
)


def resolve_mechanisms(values: dict | None = None) -> dict:
    values = values or {}
    if set(values) - set(DEFAULT_MECHANISMS) or any(type(v) is not bool for v in values.values()):
        raise ValueError("Unknown mechanism or non-boolean switch")
    return {**DEFAULT_MECHANISMS, **values}


def architecture_definition() -> dict:
    from protograph_fc.config import read_yaml

    path = Path(__file__).resolve().parents[3] / "configs/architecture.yaml"
    return read_yaml(path)


def architecture_fingerprint(
    mechanisms: dict | None = None, *, model_family: str = "evigraph_semantic_v2"
) -> str:
    return fingerprint(
        {
            "definition": architecture_definition(),
            "mechanisms": resolve_mechanisms(mechanisms),
            "model_family": model_family,
            "sources": architecture_source_hashes(),
        }
    )


def architecture_source_hashes() -> dict:
    package = Path(__file__).resolve().parents[1]
    return {name: file_fingerprint(package / name) for name in ARCHITECTURE_SOURCES}


def prediction_policy(num_labels: int, *, graph_enabled: bool = True) -> dict:
    if num_labels not in (2, 3):
        raise ValueError("Canonical tasks require two or three classes")
    return {
        "policy_version": PREDICTION_POLICY,
        "enabled": True,
        "num_labels": num_labels,
        "weights": {
            "graph": 0.30 if graph_enabled else 0.0,
            "verifier": 0.70 if graph_enabled else 1.0,
            "prototype": 0.0,
        },
        "positive_threshold": None,
        "min_override_margin": 0.0,
        "use_joint_checkpoint": False,
        "require_joint_checkpoint": False,
    }


def available_sample(sample, mechanisms: dict | None = None):
    switches = resolve_mechanisms(mechanisms)
    changes = {}
    if not switches["claim_images"]:
        changes["claim_image_paths"] = []
    if not switches["retrieved_evidence"]:
        changes["evidence"] = []
    return sample.model_copy(update=changes) if changes else sample
