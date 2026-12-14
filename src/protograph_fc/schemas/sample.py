from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .evidence import EvidenceAtom, ImageAsset
from .labels import canonical_verdict, dataset_label_to_verdict, verdict_to_id


class UnifiedSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str
    dataset: str
    dataset_name: str | None = None
    split: str
    source_id: str | None = None
    claim_text: str
    claim_image_paths: list[str] = Field(default_factory=list)
    claim_image_urls: list[str] = Field(default_factory=list)
    image_assets: list[ImageAsset] = Field(default_factory=list)
    label: str | int | None = None
    label_id: int
    label_text: str
    raw_label: str | int | None = None
    language: str = "en"
    claim_time: str | None = None
    claim_date: str | None = None
    created_at: str | None = None
    source_url: str | None = None
    direct_evidence: list[EvidenceAtom] = Field(default_factory=list)
    inverse_evidence: list[EvidenceAtom] = Field(default_factory=list)
    article_text: str | None = None
    evidence_quotes: list[EvidenceAtom] = Field(default_factory=list)
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    raw_record_ref: str | None = None
    evidence: list[EvidenceAtom] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def fill_dataset_aliases_before(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "dataset" not in data and "dataset_name" in data:
                data["dataset"] = data["dataset_name"]
            if "dataset_name" not in data and "dataset" in data:
                data["dataset_name"] = data["dataset"]
            if "label" not in data and "raw_label" in data:
                data["label"] = data["raw_label"]
            if "claim_date" not in data and "claim_time" in data:
                data["claim_date"] = data["claim_time"]
        return data

    @model_validator(mode="after")
    def fill_compat_fields_after(self) -> "UnifiedSample":
        if self.dataset_name is None:
            self.dataset_name = self.dataset
        self.label_text = canonical_verdict(self.label_text)
        self.label_id = verdict_to_id(self.label_text)
        if self.label is None:
            self.label = self.raw_label if self.raw_label is not None else self.label_text
        if self.claim_date is None:
            self.claim_date = self.claim_time
        if self.claim_time is None:
            self.claim_time = self.claim_date
        if not self.source_metadata:
            self.source_metadata = dict(self.metadata)
        if not self.raw_record_ref:
            self.raw_record_ref = self.metadata.get("original_record_hash")
        return self

    @field_validator("claim_text")
    @classmethod
    def non_empty_claim(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("claim_text must not be empty")
        return value

    @classmethod
    def from_dataset_label(
        cls,
        *,
        sample_id: str,
        dataset: str,
        split: str,
        claim_text: str,
        raw_label: str | int,
        **kwargs: Any,
    ) -> "UnifiedSample":
        label_text = dataset_label_to_verdict(dataset, raw_label)
        return cls(
            sample_id=sample_id,
            dataset=dataset,
            dataset_name=dataset,
            split=split,
            claim_text=claim_text,
            raw_label=raw_label,
            label=raw_label,
            label_text=label_text,
            label_id=verdict_to_id(label_text),
            **kwargs,
        )
