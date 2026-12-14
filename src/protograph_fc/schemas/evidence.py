from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


EvidenceModality = Literal["text", "image", "ocr", "region", "metadata"]
EvidenceSourceType = Literal[
    "claim",
    "direct",
    "inverse",
    "retrieved",
    "graph_summary",
    "source_node",
    "temporal_node",
]
EvidenceAtomType = Literal[
    "claim_sentence",
    "mr2_direct_evidence",
    "mr2_inverse_evidence",
    "ocr_text",
    "image_region",
    "source_node",
    "temporal_node",
    "retrieved_candidate",
    "graph_summary",
]


class EvidenceSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    source_type: EvidenceSourceType | str
    dataset_name: str
    sample_id: str | None = None
    url: str | None = None
    title: str | None = None
    path: str | None = None
    published_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ImageAsset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str
    dataset_name: str
    sample_id: str | None = None
    image_path: str | None = None
    image_url: str | None = None
    has_local_image: bool = False
    role: str = "evidence"
    caption: str | None = None
    width: int | None = None
    height: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceAtom(BaseModel):
    model_config = ConfigDict(extra="forbid")

    atom_id: str
    sample_id: str | None = None
    dataset: str
    dataset_name: str | None = None
    split: str | None = None
    atom_type: EvidenceAtomType | None = None
    modality: EvidenceModality
    source_type: EvidenceSourceType
    source_id: str | None = None
    text: str | None = None
    image_path: str | None = None
    image_url: str | None = None
    has_local_image: bool = False
    bbox: list[float] | None = None
    url: str | None = None
    published_at: str | None = None
    source_name: str | None = None
    entities: list[str] = Field(default_factory=list)
    relation_label: str | None = None
    embedding_key: str | None = None
    rank: int | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def fill_compat_fields(self) -> "EvidenceAtom":
        if self.dataset_name is None:
            self.dataset_name = self.dataset
        if self.image_url is None and self.metadata.get("image_url"):
            self.image_url = str(self.metadata["image_url"])
        if self.source_id is None:
            self.source_id = self.metadata.get("source_id")
        if self.atom_type is None:
            self.atom_type = infer_atom_type(self.source_type, self.modality, self.dataset)
        self.has_local_image = bool(self.image_path)
        if not self.provenance:
            self.provenance = {
                "dataset_name": self.dataset_name,
                "sample_id": self.sample_id,
                "source_type": self.source_type,
                "source_id": self.source_id,
                "url": self.url,
                "image_path": self.image_path,
                "image_url": self.image_url,
                "rank": self.rank,
            }
        return self

    @field_validator("text")
    @classmethod
    def empty_text_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if len(value) != 4:
            raise ValueError("bbox must have exactly four coordinates")
        return [float(v) for v in value]


def infer_atom_type(source_type: str, modality: str, dataset: str) -> EvidenceAtomType:
    if source_type == "claim":
        return "claim_sentence"
    if dataset.startswith("MR2-") and source_type == "direct":
        return "mr2_direct_evidence"
    if dataset.startswith("MR2-") and source_type == "inverse":
        return "mr2_inverse_evidence"
    if source_type == "retrieved":
        return "retrieved_candidate"
    if source_type == "graph_summary":
        return "graph_summary"
    if source_type == "source_node":
        return "source_node"
    if source_type == "temporal_node":
        return "temporal_node"
    return "retrieved_candidate"
