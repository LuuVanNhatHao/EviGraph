from __future__ import annotations
from protograph_fc.core import stable_hash
from protograph_fc.schemas import EvidenceAtom, GraphNode, UnifiedSample
from protograph_fc.schemas.graph import GraphNodeType
from protograph_fc.science.features import source_domain
from protograph_fc.schemas import GraphEdge
import math
import numpy as np
from protograph_fc.core import text_hash
from protograph_fc.science.features import graph_node_text


def claim_node(sample: UnifiedSample) -> GraphNode:
    return GraphNode(
        node_id=f"claim::{sample.sample_id}",
        node_type="claim",
        text=sample.claim_text,
        metadata={"dataset": sample.dataset},
    )


def claim_image_node(sample: UnifiedSample, image_path: str) -> GraphNode:
    return GraphNode(
        node_id=f"claim_image::{stable_hash([sample.sample_id, image_path])}",
        node_type="claim_image",
        image_path=image_path,
        metadata={"sample_id": sample.sample_id},
    )


def evidence_node(atom: EvidenceAtom) -> GraphNode:
    node_type: GraphNodeType = "evidence_text"
    if atom.modality == "image":
        node_type = "evidence_image"
    elif atom.modality == "region" or atom.bbox is not None:
        node_type = "image_region"
    elif atom.source_type == "ocr_text":
        node_type = "ocr_text"
    return GraphNode(
        node_id=f"atom::{atom.atom_id}",
        node_type=node_type,
        text=atom.text,
        image_path=atom.image_path,
        atom_id=atom.atom_id,
        metadata={
            "dataset": atom.dataset,
            "split": atom.split,
            "source_type": atom.source_type,
            "modality": atom.modality,
            "url": atom.url,
            "relation_label": atom.relation_label,
            "rank": atom.rank,
            "retrieval": atom.metadata.get("retrieval", {}),
            "retrieval_mode": atom.metadata.get("retrieval_mode"),
            "source_unavailable": not bool(source_domain(atom.url or atom.source_id)),
            "source_domain": source_domain(atom.url or atom.source_id),
        },
    )


def entity_node(entity: str) -> GraphNode:
    return GraphNode(
        node_id=f"entity::{stable_hash(entity)}",
        node_type="entity",
        text=entity,
    )


def source_node(source: str) -> GraphNode:
    return GraphNode(
        node_id=f"source::{stable_hash(source)}",
        node_type="source",
        text=source_domain(source) or "unknown publisher",
        metadata={"source_domain": source_domain(source)},
    )


def time_node(value: str) -> GraphNode:
    return GraphNode(
        node_id=f"time::{stable_hash(value)}",
        node_type="time",
        text=value,
    )


def edge(source: str, target: str, edge_type: str, *, weight: float = 1.0, **metadata) -> GraphEdge:
    return GraphEdge(
        source=source,
        target=target,
        edge_type=edge_type,
        weight=weight,
        metadata=metadata,
    )


EDGE_TYPE_TO_ID: dict[str, int] = {
    "claim_to_evidence": 0,
    "semantic_support": 1,
    "semantic_refute": 2,
    "semantic_neutral": 3,
    "entity_overlap": 4,
    "visual_similarity": 5,
    "ocr_overlap": 6,
    "temporal_before": 7,
    "temporal_after": 8,
    "temporal_conflict": 9,
    "source_from": 10,
    "same_source": 11,
    "duplicate": 12,
    "contradiction": 13,
    "evidence_to_region": 14,
    "evidence_to_time": 15,
    "evidence_to_source": 16,
    "has_dataset_evidence": 0,
    "retrieved_candidate": 0,
    "mentions_entity": 4,
    "has_claim_image": 0,
    "has_region": 14,
}

EDGE_TYPE_TO_ID_V2 = {name: i for i, name in enumerate([*EDGE_TYPE_TO_ID, "graph_edge"])}


def edge_type_id(edge: GraphEdge) -> int:
    return EDGE_TYPE_TO_ID.get(edge.edge_type, len(EDGE_TYPE_TO_ID))


NODE_TYPE_TO_ID: dict[str, int] = {
    "claim": 0,
    "claim_sentence": 1,
    "claim_image": 2,
    "evidence_text": 3,
    "evidence_image": 4,
    "image_region": 5,
    "ocr_text": 6,
    "entity": 7,
    "time": 8,
    "source": 9,
    "prototype_candidate": 10,
    "evidence_atom": 3,
    "prototype": 10,
}


def node_feature_vector(node: GraphNode, *, feature_dim: int = 96) -> np.ndarray:
    if feature_dim < 16:
        raise ValueError("feature_dim must be at least 16")
    vec = np.zeros(feature_dim, dtype=np.float32)
    semantic_text = graph_node_text(node)
    type_id = NODE_TYPE_TO_ID.get(node.node_type, len(NODE_TYPE_TO_ID))
    vec[0] = float(type_id)
    vec[1] = 1.0 if node.text else 0.0
    vec[2] = 1.0 if node.image_path else 0.0
    vec[3] = math.log1p(len(semantic_text))
    vec[4] = math.log1p(len(semantic_text.split()))
    vec[5] = float(node.metadata.get("rank") or 0) / 100.0
    retrieval = node.metadata.get("retrieval") if isinstance(node.metadata, dict) else None
    if isinstance(retrieval, dict):
        vec[6] = float(retrieval.get("score_sparse") or 0.0)
        vec[7] = float(retrieval.get("score_dense") or 0.0)
        vec[8] = float(retrieval.get("score_fused") or retrieval.get("score") or 0.0)
    # Columns 9–13 are reserved, not direct/inverse/gold annotation indicators.
    vec[14] = 1.0 if "visual" in str(node.metadata.get("retrieval_mode") or "") else 0.0
    vec[15] = 1.0 if node.metadata.get("source_unavailable") else 0.0
    _fill_hash_features(vec[16:], semantic_text)
    return vec


def _fill_hash_features(target: np.ndarray, text: str) -> None:
    if target.size == 0:
        return
    for token in str(text).lower().split():
        h = int(text_hash(token, length=16), 16)
        idx = h % target.size
        sign = 1.0 if ((h >> 7) & 1) else -1.0
        target[idx] += sign
    norm = float(np.linalg.norm(target))
    if norm > 0:
        target /= norm
