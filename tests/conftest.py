from __future__ import annotations

import json
from pathlib import Path

import pytest

from protograph_fc.core import write_jsonl
from protograph_fc.schemas import EvidenceAtom, UnifiedSample


@pytest.fixture
def sample_record() -> UnifiedSample:
    atom = EvidenceAtom(
        atom_id="a1",
        sample_id="s1",
        dataset="MR2-E",
        split="train",
        modality="text",
        source_type="direct",
        source_id="src1",
        text="Water was detected on Mars.",
    )
    return UnifiedSample.from_dataset_label(
        sample_id="s1",
        dataset="MR2-E",
        split="train",
        claim_text="Mars has water",
        raw_label=0,
        evidence=[atom],
        direct_evidence=[atom],
    )


@pytest.fixture
def mini_manifest(tmp_path: Path, sample_record: UnifiedSample) -> Path:
    path = tmp_path / "manifests" / "MR2-E" / "train.jsonl"
    write_jsonl(path, [sample_record])
    return path


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
