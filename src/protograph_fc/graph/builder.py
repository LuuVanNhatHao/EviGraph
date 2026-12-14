from __future__ import annotations


from typing import Any

import math

from dateutil.parser import parse


from protograph_fc.core import stable_hash


from protograph_fc.schemas import EvidenceAtom, GraphEdge, GraphNode, GraphRecord, UnifiedSample

from protograph_fc.science.architecture import GRAPH_SCHEMA, available_sample, resolve_mechanisms

from .features import edge

from .features import (
    claim_image_node,
    claim_node,
    entity_node,
    evidence_node,
    source_node,
    time_node,
)


def _add_node(nodes: dict[str, GraphNode], node: GraphNode) -> None:
    nodes[node.node_id] = node


def _add_atom_subgraph(
    *,
    sample: UnifiedSample,
    atom: EvidenceAtom,
    nodes: dict[str, GraphNode],
    edges: list[GraphEdge],
    edge_type: str,
    weight: float = 1.0,
    metadata: dict[str, Any] | None = None,
    include_source_nodes: bool = True,
    include_time_nodes: bool = True,
    include_entity_nodes: bool = True,
    typed_claim_evidence_edges: bool = True,
    retrieval_derived: bool = False,
    canonical: bool = False,
) -> None:
    cnode = f"claim::{sample.sample_id}"
    anode = evidence_node(atom)
    if canonical:
        anode.metadata["source_key_internal"] = (
            atom.source_id or atom.source_name or atom.url or atom.image_url
        )
    _add_node(nodes, anode)
    semantic_type = _semantic_edge_type(atom, sample)
    edge_meta = {
        **(metadata or {}),
        "weight_origin": "retrieval_fused" if retrieval_derived else "static",
    }
    edges.append(edge(cnode, anode.node_id, "claim_to_evidence", weight=weight, **edge_meta))
    if typed_claim_evidence_edges:
        edges.append(edge(cnode, anode.node_id, semantic_type, weight=weight, **edge_meta))
        if edge_type not in {"claim_to_evidence", semantic_type}:
            edges.append(edge(cnode, anode.node_id, edge_type, weight=weight, **edge_meta))
    source_key = atom.source_id or atom.source_name or atom.url or atom.image_url
    if include_source_nodes and source_key:
        src = str(source_key)
        snode = source_node(str(src))
        _add_node(nodes, snode)
        edges.append(
            edge(anode.node_id, snode.node_id, "evidence_to_source", weight=1.0, url=atom.url)
        )
        edges.append(edge(anode.node_id, snode.node_id, "source_from", weight=1.0, url=atom.url))
    if include_time_nodes and atom.published_at:
        tnode = time_node(atom.published_at)
        _add_node(nodes, tnode)
        edges.append(edge(anode.node_id, tnode.node_id, "evidence_to_time", weight=1.0))
        later = _later_than(atom.published_at, sample.claim_date)
        if later is True:
            edges.append(edge(cnode, anode.node_id, "temporal_after", weight=0.5))
        elif later is False:
            edges.append(edge(cnode, anode.node_id, "temporal_before", weight=1.0))
    entities = atom.entities if include_entity_nodes else []
    for ent in entities:
        enode = entity_node(ent)
        _add_node(nodes, enode)
        edges.append(edge(anode.node_id, enode.node_id, "entity_overlap", weight=1.0))
        edges.append(edge(anode.node_id, enode.node_id, "mentions_entity", weight=1.0))
    if atom.modality == "region" and atom.image_path:
        inode_id = f"image::{stable_hash(atom.image_path)}"
        _add_node(
            nodes,
            GraphNode(
                node_id=inode_id,
                node_type="claim_image",
                image_path=atom.image_path,
                metadata={"derived_from_region_atom": atom.atom_id},
            ),
        )
        edges.append(
            edge(inode_id, anode.node_id, "evidence_to_region", weight=1.0, bbox=atom.bbox)
        )
        edges.append(edge(inode_id, anode.node_id, "has_region", weight=1.0, bbox=atom.bbox))


def build_graph_for_sample(
    sample: UnifiedSample,
    retrieval_hits: list[dict[str, Any]] | None = None,
    *,
    max_retrieval_hits: int = 20,
    include_sample_evidence: bool = True,
    neutralize_retrieved_source_type: bool = False,
    include_claim_images: bool = True,
    include_visual_evidence: bool = True,
    include_visual_edges: bool = True,
    include_source_nodes: bool = True,
    include_time_nodes: bool = True,
    include_entity_nodes: bool = True,
    include_evidence_evidence_edges: bool = True,
    typed_claim_evidence_edges: bool = True,
    collapse_edge_types: bool = False,
    collapsed_edge_type: str = "graph_edge",
    mechanisms: dict | None = None,
) -> GraphRecord:
    canonical = mechanisms is not None
    switches = resolve_mechanisms(mechanisms)
    if canonical:
        sample = available_sample(sample, switches)
        include_claim_images = include_claim_images and switches["claim_images"]
        include_source_nodes = include_source_nodes and switches["source_pathway"]
        include_evidence_evidence_edges = (
            include_evidence_evidence_edges and switches["same_source_relations"]
        )
        if not switches["retrieved_evidence"]:
            retrieval_hits = []
            include_sample_evidence = False
    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []
    cnode = claim_node(sample)
    _add_node(nodes, cnode)
    for image_path in sample.claim_image_paths if include_claim_images else []:
        inode = claim_image_node(sample, image_path)
        _add_node(nodes, inode)
        edges.append(edge(cnode.node_id, inode.node_id, "claim_to_evidence", weight=0.5))
        edges.append(edge(cnode.node_id, inode.node_id, "has_claim_image", weight=1.0))
    evidence_atom_ids: list[str] = []
    if include_sample_evidence:
        for atom in sample.evidence:
            evidence_atom_ids.append(atom.atom_id)
            _add_atom_subgraph(
                sample=sample,
                atom=atom,
                nodes=nodes,
                edges=edges,
                edge_type="has_dataset_evidence",
                weight=1.0,
                metadata={"source_type": atom.source_type, "relation_label": atom.relation_label},
                include_source_nodes=include_source_nodes,
                include_time_nodes=include_time_nodes,
                include_entity_nodes=include_entity_nodes,
                typed_claim_evidence_edges=typed_claim_evidence_edges,
                canonical=canonical,
            )
    kept_hits = []
    for hit in retrieval_hits or []:
        if len(kept_hits) >= max_retrieval_hits:
            break
        if not include_visual_evidence and _is_visual_retrieval_hit(hit):
            continue
        kept_hits.append(hit)
    for hit in kept_hits:
        source_type = hit.get("source_type") or "retrieved"
        if neutralize_retrieved_source_type:
            source_type = "retrieved"
        atom = EvidenceAtom(
            atom_id=hit.get("atom_id") or f"retrieved_{stable_hash(hit)}",
            sample_id=hit.get("sample_id"),
            dataset=hit.get("dataset_name") or hit.get("dataset") or "retrieved",
            split=None,
            modality="image"
            if "visual" in str(hit.get("retrieval_mode"))
            and (hit.get("image_path") or hit.get("image_url"))
            else "text",
            source_type=source_type,
            source_id=hit.get("source_id"),
            text=hit.get("text"),
            url=hit.get("url"),
            rank=hit.get("rank"),
            image_path=hit.get("image_path"),
            image_url=hit.get("image_url"),
            provenance=hit.get("provenance", {}),
            published_at=hit.get("published_at") if canonical else None,
            metadata={
                "retrieval": hit,
                "retrieval_mode": hit.get("retrieval_mode"),
                "source_unavailable": not bool(
                    hit.get("source_id")
                    or hit.get("url")
                    or hit.get("image_path")
                    or hit.get("image_url")
                ),
            },
        )
        evidence_atom_ids.append(atom.atom_id)
        _add_atom_subgraph(
            sample=sample,
            atom=atom,
            nodes=nodes,
            edges=edges,
            edge_type="retrieved_candidate",
            weight=_retrieval_weight(hit),
            metadata={
                "channels": hit.get("channels", {}),
                "retrieval_mode": hit.get("retrieval_mode"),
                "score_sparse": hit.get("score_sparse"),
                "score_dense": hit.get("score_dense"),
                "score_fused": hit.get("score_fused", hit.get("score")),
                "provenance": hit.get("provenance", {}),
            },
            include_source_nodes=include_source_nodes,
            include_time_nodes=include_time_nodes,
            include_entity_nodes=include_entity_nodes,
            typed_claim_evidence_edges=typed_claim_evidence_edges,
            retrieval_derived=True,
            canonical=canonical,
        )
        if (
            include_visual_edges
            and hit.get("retrieval_mode")
            and "visual" in str(hit.get("retrieval_mode"))
        ):
            for image_path in sample.claim_image_paths if include_claim_images else []:
                claim_image_id = claim_image_node(sample, image_path).node_id
                edges.append(
                    edge(
                        claim_image_id,
                        f"atom::{atom.atom_id}",
                        "visual_similarity",
                        weight=_retrieval_weight(hit),
                        weight_origin="retrieval_fused",
                    )
                )
    if include_evidence_evidence_edges:
        _add_same_source_edges(nodes, edges, independent_source_keys=canonical)
    if canonical and not switches["claim_evidence_relations"]:
        family = {"semantic_support", "semantic_refute", "semantic_neutral", "retrieved_candidate"}
        edges = [
            item.model_copy(update={"edge_type": "claim_to_evidence"})
            if item.edge_type in family
            else item
            for item in edges
        ]
    if canonical and not switches["relation_typing"]:
        collapse_edge_types = True
    if collapse_edge_types:
        edges = _collapse_edge_types(edges, collapsed_edge_type)
    # Construction order is semantic/retrieval order, independent of internal identifier spelling.
    ordered_nodes = list(nodes.values())
    node_order = {node.node_id: i for i, node in enumerate(ordered_nodes)}
    ordered_edges = sorted(
        edges,
        key=lambda item: (
            item.edge_type,
            node_order.get(item.source, -1),
            node_order.get(item.target, -1),
        ),
    )
    return GraphRecord(
        graph_id=f"graph::{sample.sample_id}",
        sample_id=sample.sample_id,
        dataset=sample.dataset,
        split=sample.split,
        label_text=sample.label_text,
        nodes=ordered_nodes,
        edges=ordered_edges,
        evidence_atom_ids=sorted(set(evidence_atom_ids)),
        metadata={
            "num_nodes": len(ordered_nodes),
            "num_edges": len(ordered_edges),
            "claim_images": len(sample.claim_image_paths),
            "retrieval_hits": len(kept_hits),
            "retrieval_hits_seen": len(retrieval_hits or []),
            "include_claim_images": bool(include_claim_images),
            "include_visual_evidence": bool(include_visual_evidence),
            "include_evidence_evidence_edges": bool(include_evidence_evidence_edges),
            "typed_claim_evidence_edges": bool(typed_claim_evidence_edges),
            "collapse_edge_types": bool(collapse_edge_types),
            **({"graph_schema": GRAPH_SCHEMA, "mechanisms": switches} if canonical else {}),
        },
    )


def _semantic_edge_type(atom: EvidenceAtom, sample: UnifiedSample) -> str:
    label = (atom.relation_label or atom.source_type or "").lower()
    if "refute" in label or "inverse" in label:
        return "semantic_refute"
    if "support" in label or "direct" in label:
        return "semantic_support"
    return "semantic_neutral"


def _add_same_source_edges(
    nodes: dict[str, GraphNode], edges: list[GraphEdge], *, independent_source_keys: bool = False
) -> None:
    source_to_atoms: dict[str, list[str]] = {}
    if independent_source_keys:
        for node in nodes.values():
            key = node.metadata.get("source_key_internal")
            if key:
                source_to_atoms.setdefault(str(key), []).append(node.node_id)
    else:
        for edge_item in edges:
            if edge_item.edge_type != "evidence_to_source":
                continue
            source_to_atoms.setdefault(edge_item.target, []).append(edge_item.source)
    for atoms in source_to_atoms.values():
        atoms = sorted(set(atoms))
        for idx, source_atom in enumerate(atoms):
            for target_atom in atoms[idx + 1 :]:
                edges.append(edge(source_atom, target_atom, "same_source", weight=1.0))
                edges.append(edge(target_atom, source_atom, "same_source", weight=1.0))


def _is_visual_retrieval_hit(hit: dict[str, Any]) -> bool:
    mode = str(hit.get("retrieval_mode") or "").lower()
    if "visual" in mode or "image" in mode:
        return True
    has_image = bool(hit.get("image_path") or hit.get("image_url"))
    has_text = bool(str(hit.get("text") or "").strip())
    return has_image and not has_text


def _collapse_edge_types(edges: list[GraphEdge], edge_type: str) -> list[GraphEdge]:
    return [
        edge(
            item.source,
            item.target,
            edge_type,
            weight=float(item.weight),
            **dict(item.metadata or {}),
        )
        for item in edges
    ]


def _retrieval_weight(hit: dict) -> float:
    raw = hit.get("score_fused")
    raw = hit.get("score", 0.0) if raw is None else raw
    value = float(raw or 0.0)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Retrieval-derived edge weights must be finite and nonnegative")
    return value


def _later_than(value, cutoff):
    if not value or not cutoff:
        return None
    try:
        from datetime import timezone

        left, right = parse(str(value)), parse(str(cutoff))
        left = (
            left.replace(tzinfo=timezone.utc)
            if left.tzinfo is None
            else left.astimezone(timezone.utc)
        )
        right = (
            right.replace(tzinfo=timezone.utc)
            if right.tzinfo is None
            else right.astimezone(timezone.utc)
        )
        return left > right
    except (ValueError, TypeError, OverflowError):
        return None
