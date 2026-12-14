from __future__ import annotations

from collections import OrderedDict


from typing import Any

import numpy as np

from protograph_fc.core import MissingDependencyError

from protograph_fc.core import text_hash


from protograph_fc.models.encoders import AtomEncoder, format_graph_node

from protograph_fc.schemas import GraphRecord

from protograph_fc.schemas.labels import verdict_to_id

from protograph_fc.science.features import FEATURE_SCHEMA

from protograph_fc.science.architecture import GRAPH_SCHEMA

from .features import EDGE_TYPE_TO_ID, EDGE_TYPE_TO_ID_V2, edge_type_id


from .features import NODE_TYPE_TO_ID, node_feature_vector


def require_torch():
    try:
        import torch  # type: ignore
    except ModuleNotFoundError as exc:
        raise MissingDependencyError(
            "Graph tensorization and graph encoder training require torch. "
            "Install torch before running python train.py BENCHMARK.yaml."
        ) from exc
    return torch


def tensorize_graph(
    graph: GraphRecord,
    *,
    feature_dim: int = 96,
    feature_backend: str = "structural_hash",
    embedding_backend: str = "hashing",
    embedding_model: str = "BAAI/bge-m3",
    semantic_dim: int | None = None,
    metadata_feature_dim: int = 16,
    encoder: AtomEncoder | None = None,
    embedding_cache: _EmbeddingCache | None = None,
    embedding_revision: str | None = None,
) -> dict[str, Any]:
    torch = require_torch()
    node_ids = [node.node_id for node in graph.nodes]
    node_index = {node_id: idx for idx, node_id in enumerate(node_ids)}
    features = _node_feature_matrix(
        graph,
        feature_dim=feature_dim,
        feature_backend=feature_backend,
        embedding_backend=embedding_backend,
        embedding_model=embedding_model,
        semantic_dim=semantic_dim,
        metadata_feature_dim=metadata_feature_dim,
        encoder=encoder,
        embedding_cache=embedding_cache,
        embedding_revision=embedding_revision,
    )
    node_type_ids = [
        NODE_TYPE_TO_ID.get(node.node_type, len(NODE_TYPE_TO_ID)) for node in graph.nodes
    ]
    edge_index_by_type: dict[str, list[list[int]]] = {}
    edge_weight_by_type: dict[str, list[float]] = {}
    retrieval_weight_mask_by_type: dict[str, list[bool]] = {}
    edge_type_ids = []
    for edge in graph.edges:
        if edge.source not in node_index or edge.target not in node_index:
            raise ValueError(f"Graph {graph.graph_id} has edge referencing missing node")
        rel = edge.edge_type
        edge_index_by_type.setdefault(rel, [[], []])
        edge_index_by_type[rel][0].append(node_index[edge.source])
        edge_index_by_type[rel][1].append(node_index[edge.target])
        edge_weight_by_type.setdefault(rel, []).append(float(edge.weight))
        retrieval_weight_mask_by_type.setdefault(rel, []).append(
            edge.metadata.get("weight_origin") == "retrieval_fused"
        )
        edge_type_ids.append(edge_type_id(edge))
    evidence_mask = [
        node.node_type
        in {"evidence_text", "evidence_image", "image_region", "ocr_text", "evidence_atom"}
        for node in graph.nodes
    ]
    source_mask = [node.node_type == "source" for node in graph.nodes]
    claim_mask = [
        node.node_type in {"claim", "claim_sentence", "claim_image"} for node in graph.nodes
    ]
    evidence_labels = [
        1.0
        if node.node_type
        in {"evidence_text", "evidence_image", "image_region", "ocr_text", "evidence_atom"}
        and node.metadata.get("source_type")
        in {"direct", "inverse", "mr2_direct_evidence", "mr2_inverse_evidence"}
        else 0.0
        for node in graph.nodes
    ]
    label = verdict_to_id(graph.label_text) if graph.label_text is not None else -1
    return {
        "graph_id": graph.graph_id,
        "sample_id": graph.sample_id,
        "dataset": graph.dataset,
        "split": graph.split,
        "node_ids": node_ids,
        "node_type_mapping": NODE_TYPE_TO_ID,
        "edge_type_mapping": EDGE_TYPE_TO_ID_V2
        if graph.metadata.get("graph_schema") == GRAPH_SCHEMA
        else EDGE_TYPE_TO_ID,
        "graph_schema": graph.metadata.get("graph_schema", "historical_graph_v1"),
        "mechanisms": graph.metadata.get("mechanisms"),
        "evidence_id_by_node": [node.atom_id or node.node_id for node in graph.nodes],
        "feature_config": {
            "feature_schema": FEATURE_SCHEMA,
            "feature_backend": feature_backend,
            "feature_dim": int(features.shape[1]),
            "embedding_backend": embedding_backend
            if _is_semantic_backend(feature_backend)
            else None,
            "embedding_model": embedding_model if _is_semantic_backend(feature_backend) else None,
            "embedding_revision": embedding_revision
            if _is_semantic_backend(feature_backend)
            else None,
            "semantic_dim": semantic_dim,
            "metadata_feature_dim": metadata_feature_dim,
        },
        "x": torch.tensor(features, dtype=torch.float32),
        "node_type_ids": torch.tensor(node_type_ids, dtype=torch.long),
        "edge_index_by_type": {
            rel: torch.tensor(indices, dtype=torch.long)
            for rel, indices in edge_index_by_type.items()
        },
        "edge_weight_by_type": {
            rel: torch.tensor(weights, dtype=torch.float32)
            for rel, weights in edge_weight_by_type.items()
        },
        "retrieval_weight_mask_by_type": {
            rel: torch.tensor(values, dtype=torch.bool)
            for rel, values in retrieval_weight_mask_by_type.items()
        },
        "node_mask": torch.ones(len(graph.nodes), dtype=torch.bool),
        "claim_mask": torch.tensor(claim_mask, dtype=torch.bool),
        "evidence_mask": torch.tensor(evidence_mask, dtype=torch.bool),
        "source_mask": torch.tensor(source_mask, dtype=torch.bool),
        "evidence_labels": torch.tensor(evidence_labels, dtype=torch.float32),
        "label": torch.tensor(label, dtype=torch.long),
        "metadata": graph.metadata,
    }


def _node_feature_matrix(
    graph: GraphRecord,
    *,
    feature_dim: int,
    feature_backend: str,
    embedding_backend: str,
    embedding_model: str,
    semantic_dim: int | None,
    metadata_feature_dim: int,
    encoder: AtomEncoder | None,
    embedding_cache: _EmbeddingCache | None,
    embedding_revision: str | None = None,
) -> np.ndarray:
    backend = feature_backend.strip().lower()
    if backend == "metadata_only":
        if metadata_feature_dim != 16 or feature_dim < 16:
            raise ValueError(
                "Metadata-only features require exactly 16 structural slots and no text-hash slots"
            )
        metadata = np.vstack(
            [node_feature_vector(node, feature_dim=metadata_feature_dim) for node in graph.nodes]
        )
        return np.concatenate(
            [
                np.zeros((len(graph.nodes), feature_dim - metadata_feature_dim), dtype=np.float32),
                metadata,
            ],
            axis=1,
        )
    if backend in {"structural_hash", "hash", "hashing", "baseline"}:
        return np.vstack(
            [node_feature_vector(node, feature_dim=feature_dim) for node in graph.nodes]
        )
    if backend in {"semantic", "semantic_text", "semantic_hybrid"}:
        node_encoder = encoder or _make_node_encoder(
            feature_backend=backend,
            embedding_backend=embedding_backend,
            embedding_model=embedding_model,
            semantic_dim=semantic_dim,
            embedding_revision=embedding_revision,
        )
        semantic = _semantic_node_embeddings(
            list(graph.nodes),
            node_encoder,
            embedding_cache=embedding_cache,
        )
        metadata = np.vstack(
            [node_feature_vector(node, feature_dim=metadata_feature_dim) for node in graph.nodes]
        ).astype(np.float32)
        return np.concatenate([semantic, metadata], axis=1)
    raise ValueError(f"Unsupported graph feature_backend: {feature_backend}")


def _make_node_encoder(
    *,
    feature_backend: str,
    embedding_backend: str,
    embedding_model: str,
    semantic_dim: int | None,
    quiet: bool = False,
    embedding_revision: str | None = None,
) -> AtomEncoder | None:
    if not _is_semantic_backend(feature_backend):
        return None
    return AtomEncoder(
        backend=embedding_backend,
        model_name=embedding_model,
        dimension=semantic_dim,
        quiet=quiet,
        revision=embedding_revision,
    )


def _is_semantic_backend(feature_backend: str) -> bool:
    return feature_backend.strip().lower().startswith("semantic")


class _EmbeddingCache:
    def __init__(self, *, max_items: int | None = 500_000) -> None:
        self.max_items = None if max_items is None else max(int(max_items), 0)
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.skipped_full = 0

    def get(self, key: str) -> np.ndarray | None:
        value = self._items.get(key)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        return value

    def put(self, key: str, value: np.ndarray) -> bool:
        if key in self._items:
            return True
        if self.max_items == 0:
            self.skipped_full += 1
            return False
        if self.max_items is not None and len(self._items) >= self.max_items:
            self.skipped_full += 1
            return False
        self._items[key] = np.asarray(value, dtype=np.float32)
        self.inserts += 1
        return True

    def contains(self, key: str) -> bool:
        return key in self._items

    def can_accept(self, pending: int = 0) -> bool:
        if self.max_items is None:
            return True
        return len(self._items) + pending < self.max_items

    def stats(self) -> dict[str, Any]:
        return {
            "size": len(self._items),
            "max_items": self.max_items,
            "hits": self.hits,
            "misses": self.misses,
            "inserts": self.inserts,
            "skipped_full": self.skipped_full,
        }


def _semantic_node_embeddings(
    nodes: list[Any],
    encoder: AtomEncoder,
    *,
    embedding_cache: _EmbeddingCache | None,
) -> np.ndarray:
    if embedding_cache is None:
        return encoder.encode_graph_nodes(nodes).astype(np.float32)
    vectors: list[np.ndarray | None] = []
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    missing_keys: list[str] = []
    for idx, node in enumerate(nodes):
        text = format_graph_node(node)
        key = _embedding_cache_key(text)
        cached = embedding_cache.get(key)
        vectors.append(cached)
        if cached is None:
            missing_indices.append(idx)
            missing_texts.append(text)
            missing_keys.append(key)
    if missing_texts:
        encoded = encoder.text_encoder.encode(missing_texts)
        for idx, key, vector in zip(missing_indices, missing_keys, encoded):
            arr = np.asarray(vector, dtype=np.float32)
            embedding_cache.put(key, arr)
            vectors[idx] = arr
    return np.vstack([np.asarray(vector, dtype=np.float32) for vector in vectors])


def _embedding_cache_key(text: str) -> str:
    return text_hash(FEATURE_SCHEMA + "::" + text, length=32)
