from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


GraphNodeType = Literal[
    "claim",
    "claim_sentence",
    "claim_image",
    "evidence_text",
    "evidence_image",
    "image_region",
    "ocr_text",
    "prototype_candidate",
    "evidence_atom",
    "entity",
    "time",
    "source",
    "prototype",
]


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    node_type: GraphNodeType
    text: str | None = None
    image_path: str | None = None
    atom_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    edge_type: str
    weight: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("weight")
    @classmethod
    def finite_weight(cls, value: float) -> float:
        if value != value:
            raise ValueError("edge weight cannot be NaN")
        return float(value)


class GraphRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph_id: str
    sample_id: str
    dataset: str
    split: str
    label_text: str | None = None
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    evidence_atom_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("edges")
    @classmethod
    def validate_edges_reference_nodes(cls, edges: list[GraphEdge], info: Any) -> list[GraphEdge]:
        nodes = info.data.get("nodes") if hasattr(info, "data") else None
        if not nodes:
            return edges
        node_ids = {node.node_id for node in nodes}
        missing = [
            f"{edge.source}->{edge.target}"
            for edge in edges
            if edge.source not in node_ids or edge.target not in node_ids
        ]
        if missing:
            raise ValueError(f"Graph edges reference missing nodes: {missing[:5]}")
        return edges
