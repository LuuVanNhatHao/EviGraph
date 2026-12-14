from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from protograph_fc.core import MissingDependencyError
from protograph_fc.schemas import UnifiedSample
from protograph_fc.science.features import evidence_semantics, source_domain
from protograph_fc.science.architecture import available_sample, resolve_mechanisms
from protograph_fc.schemas import GraphRecord

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore

DEFAULT_TEXT_MODEL = "FacebookAI/xlm-roberta-large"

DEFAULT_VISION_MODEL = "openai/clip-vit-large-patch14"

VERIFIER_SOURCE = "encoder_fusion_xlmr_clip_graph"


def encoder_record(
    sample: UnifiedSample,
    *,
    retrieved_evidence: list[dict[str, Any]] | None = None,
    graph: Any | None = None,
    graph_summary: dict[str, Any] | None = None,
    mechanisms: dict | None = None,
) -> dict[str, Any]:
    return {
        "sample": sample,
        "retrieved_evidence": retrieved_evidence or [],
        "graph_summary": graph_summary if graph_summary is not None else summarize_graph(graph),
        "mechanisms": resolve_mechanisms(mechanisms),
    }


def graph_feature_vector(
    graph_embedding: list[float] | tuple[float, ...] | Any | None,
    graph_logits: list[float] | tuple[float, ...] | Any | None,
    *,
    expected_dim: int | None = None,
    strict: bool = False,
) -> list[float]:
    values = [*_as_float_list(graph_embedding), *_as_float_list(graph_logits)]
    if expected_dim is None:
        return values
    if strict:
        if len(values) != int(expected_dim):
            raise ValueError(
                "Graph checkpoint feature dimension mismatch; canonical features cannot be padded or truncated"
            )
        return values
    width = max(int(expected_dim), 1)
    if len(values) < width:
        values.extend([0.0] * (width - len(values)))
    return values[:width]


class EncoderFusionCollator:
    def __init__(
        self,
        tokenizer: Any,
        image_processor: Any,
        *,
        max_length: int,
        graph_feature_dim: int,
        project_root: str | Path | None = None,
        max_images_per_sample: int = 1,
        strict_graph_features: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max(int(max_length), 8)
        self.graph_feature_dim = max(int(graph_feature_dim), 0)
        self.strict_graph_features = strict_graph_features
        self.project_root = Path(project_root).resolve() if project_root else None
        self.max_images_per_sample = max(int(max_images_per_sample), 0)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        local_torch = _require_torch()
        tokens = self.tokenizer(
            [str(item["text"]) for item in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        graph_features = [
            graph_feature_vector(
                item.get("graph_features"),
                None,
                expected_dim=self.graph_feature_dim,
                strict=self.strict_graph_features,
            )
            for item in batch
        ]
        labels = [int(item.get("label_id", -100)) for item in batch]
        encoded: dict[str, Any] = {
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "graph_features": local_torch.tensor(graph_features, dtype=local_torch.float32),
            "labels": local_torch.tensor(labels, dtype=local_torch.long),
            "sample_ids": [str(item.get("sample_id", "")) for item in batch],
        }
        images = []
        image_batch_indices = []
        for batch_idx, item in enumerate(batch):
            for path in existing_image_paths(
                item.get("image_paths", []),
                root=self.project_root,
                max_images=self.max_images_per_sample,
            ):
                image = _load_rgb_image(path)
                if image is None:
                    continue
                images.append(image)
                image_batch_indices.append(batch_idx)
        if images:
            pixel_values = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
            encoded["pixel_values"] = pixel_values
            encoded["image_batch_indices"] = local_torch.tensor(
                image_batch_indices,
                dtype=local_torch.long,
            )
        return encoded


class FusionEncoderVerifier(nn.Module if nn is not None else object):  # type: ignore[misc]
    def __init__(
        self,
        *,
        text_model_name: str = DEFAULT_TEXT_MODEL,
        vision_model_name: str = DEFAULT_VISION_MODEL,
        graph_feature_dim: int,
        fusion_hidden_dim: int = 512,
        num_labels: int = 3,
        dropout: float = 0.2,
        freeze_vision: bool = True,
        text_revision: str | None = None,
        vision_revision: str | None = None,
        mechanisms: dict | None = None,
        text_encoder: Any | None = None,
        vision_encoder: Any | None = None,
        auxiliary_losses: bool = False,
    ) -> None:
        if nn is None:
            raise MissingDependencyError("Encoder fusion verifier requires torch")
        super().__init__()
        self.mechanisms = resolve_mechanisms(mechanisms)
        if text_encoder is None or (vision_encoder is None and self.mechanisms["claim_images"]):
            try:
                from transformers import AutoModel, CLIPVisionModelWithProjection
            except ModuleNotFoundError as exc:
                raise MissingDependencyError(
                    "Encoder fusion verifier requires transformers"
                ) from exc
        self.text_model_name = text_model_name
        self.vision_model_name = vision_model_name
        self.text_revision = text_revision
        self.vision_revision = vision_revision
        self.graph_feature_dim = (
            int(graph_feature_dim) if self.mechanisms["graph_conditioning"] else 0
        )
        if self.mechanisms["graph_conditioning"] and self.graph_feature_dim <= 0:
            raise ValueError("Graph conditioning requires nonempty compatible graph features")
        self.fusion_hidden_dim = int(fusion_hidden_dim)
        self.num_labels = int(num_labels)
        self.dropout = float(dropout)
        self.freeze_vision = bool(freeze_vision)
        self.auxiliary_losses = bool(auxiliary_losses)
        self.injected_encoders = text_encoder is not None or vision_encoder is not None
        self.text_encoder = (
            text_encoder
            if text_encoder is not None
            else AutoModel.from_pretrained(
                text_model_name, trust_remote_code=True, revision=text_revision
            )
        )
        self.vision_encoder = (
            (
                vision_encoder
                if vision_encoder is not None
                else CLIPVisionModelWithProjection.from_pretrained(
                    vision_model_name, revision=vision_revision
                )
            )
            if self.mechanisms["claim_images"]
            else None
        )
        text_dim = int(getattr(self.text_encoder.config, "hidden_size"))
        vision_dim = (
            int(
                getattr(
                    self.vision_encoder.config,
                    "projection_dim",
                    getattr(self.vision_encoder.config, "hidden_size"),
                )
            )
            if self.vision_encoder is not None
            else 0
        )
        self.vision_dim = vision_dim
        hidden = self.fusion_hidden_dim
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vision_projection = (
            nn.Sequential(
                nn.LayerNorm(vision_dim),
                nn.Linear(vision_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if self.vision_encoder is not None
            else None
        )
        self.graph_projection = (
            nn.Sequential(
                nn.LayerNorm(self.graph_feature_dim),
                nn.Linear(self.graph_feature_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if self.mechanisms["graph_conditioning"]
            else None
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 4 + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, self.num_labels),
        )
        self.itm_classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )
        if not self.auxiliary_losses:
            self.itm_classifier.requires_grad_(False)
        if self.freeze_vision and self.vision_encoder is not None:
            for parameter in self.vision_encoder.parameters():
                parameter.requires_grad = False
            self.vision_encoder.eval()

    def forward(
        self,
        *,
        input_ids: Any,
        attention_mask: Any,
        graph_features: Any,
        pixel_values: Any | None = None,
        image_batch_indices: Any | None = None,
        labels: Any | None = None,
    ) -> dict[str, Any]:
        local_torch = _require_torch()
        text_output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_hidden = self.text_projection(_pool_text(text_output, attention_mask))
        if self.mechanisms["graph_conditioning"]:
            if graph_features.ndim != 2 or graph_features.shape[1] != self.graph_feature_dim:
                raise ValueError("Verifier graph-feature width conflicts with its checkpoint")
            graph_hidden = self.graph_projection(
                graph_features.detach().to(dtype=text_hidden.dtype)
            )
            discrepancy = local_torch.abs(text_hidden - graph_hidden)
        else:
            graph_hidden = local_torch.zeros_like(text_hidden)
            discrepancy = local_torch.zeros_like(text_hidden)
        vision_raw, image_mask = self._vision_features(
            pixel_values=pixel_values,
            image_batch_indices=image_batch_indices,
            batch_size=int(input_ids.shape[0]),
            dtype=text_hidden.dtype,
            device=text_hidden.device,
        )
        vision_hidden = (
            self.vision_projection(vision_raw.to(dtype=text_hidden.dtype)) * image_mask
            if self.vision_projection is not None
            else local_torch.zeros_like(text_hidden)
        )
        fused = local_torch.cat(
            [
                text_hidden,
                graph_hidden,
                vision_hidden,
                discrepancy,
                image_mask.to(dtype=text_hidden.dtype),
            ],
            dim=-1,
        )
        logits = self.classifier(fused)
        output = {
            "logits": logits,
            "text_embedding": text_hidden,
            "graph_embedding": graph_hidden,
            "vision_embedding": vision_hidden,
            "fusion_embedding": fused,
            "itm_logits": self.itm_logits_from_embeddings(text_hidden, vision_hidden)
            if self.auxiliary_losses
            else logits.new_zeros((len(logits), 2)),
            "image_mask": image_mask,
        }
        if labels is not None and F is not None:
            output["loss"] = F.cross_entropy(logits, labels)
        return output

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vision and self.vision_encoder is not None:
            self.vision_encoder.eval()
        return self

    def itm_logits_from_embeddings(self, text_hidden: Any, vision_hidden: Any) -> Any:
        local_torch = _require_torch()
        pair = local_torch.cat(
            [
                text_hidden,
                vision_hidden,
                local_torch.abs(text_hidden - vision_hidden),
            ],
            dim=-1,
        )
        return self.itm_classifier(pair)

    def _vision_features(
        self,
        *,
        pixel_values: Any | None,
        image_batch_indices: Any | None,
        batch_size: int,
        dtype: Any,
        device: Any,
    ) -> tuple[Any, Any]:
        local_torch = _require_torch()
        vision_dim = self.vision_dim
        pooled = local_torch.zeros((batch_size, vision_dim), device=device, dtype=dtype)
        counts = local_torch.zeros((batch_size, 1), device=device, dtype=dtype)
        if (
            self.vision_encoder is None
            or pixel_values is None
            or image_batch_indices is None
            or int(pixel_values.shape[0]) == 0
        ):
            return pooled, counts
        context = local_torch.no_grad() if self.freeze_vision else nullcontext()
        if self.freeze_vision:
            self.vision_encoder.eval()
        with context:
            output = self.vision_encoder(pixel_values=pixel_values.to(device))
            features = getattr(output, "image_embeds", None)
            if features is None:
                features = getattr(output, "pooler_output", None)
            if features is None:
                features = output.last_hidden_state[:, 0]
        features = features.to(device=device, dtype=dtype)
        indices = image_batch_indices.to(device=device)
        pooled.index_add_(0, indices, features)
        counts.index_add_(
            0, indices, local_torch.ones((features.shape[0], 1), device=device, dtype=dtype)
        )
        return pooled / counts.clamp_min(1.0), (counts > 0).to(dtype=dtype)


def existing_image_paths(
    paths: list[str],
    *,
    root: Path | None = None,
    max_images: int = 1,
) -> list[Path]:
    existing = []
    for value in paths[: max(int(max_images), 0)]:
        raw = Path(value)
        candidates = [raw]
        if root is not None and not raw.is_absolute():
            candidates.insert(0, root / raw)
        for candidate in candidates:
            if candidate.exists():
                existing.append(candidate)
                break
    return existing


def _pool_text(output: Any, attention_mask: Any) -> Any:
    hidden = output.last_hidden_state
    cls = hidden[:, 0]
    if cls.numel():
        return cls
    weights = attention_mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _load_rgb_image(path: Path) -> Any | None:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return image.convert("RGB")
    except Exception:
        return None


def _as_float_list(value: Any | None) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1).tolist()
    elif hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for item in value:
        try:
            out.append(float(item))
        except (TypeError, ValueError):
            continue
    return out


def _require_torch() -> Any:
    if torch is None:
        raise MissingDependencyError("Encoder fusion verifier requires torch")
    return torch


OUTPUT_VERDICTS = {
    "supported": "supported",
    "refuted": "refuted",
    "not_enough_evidence": "not_enough_evidence",
}

VERIFIER_LABELS = ("supported", "refuted", "not_enough_evidence")

VERIFIER_TARGET_MODES = {"full", "verdict_only"}


def summarize_graph(graph: GraphRecord | None) -> dict[str, Any]:
    if graph is None:
        return {}
    edge_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    for node in graph.nodes:
        node_counts[node.node_type] = node_counts.get(node.node_type, 0) + 1
    for edge in graph.edges:
        edge_counts[edge.edge_type] = edge_counts.get(edge.edge_type, 0) + 1
    return {
        "graph_id": graph.graph_id,
        "num_nodes": len(graph.nodes),
        "num_edges": len(graph.edges),
        "node_counts": node_counts,
        "edge_counts": edge_counts,
        "evidence_atom_ids": graph.evidence_atom_ids[:48],
    }


def build_encoder_text(record: dict[str, Any], *, max_evidence_chars: int = 720) -> str:
    switches = resolve_mechanisms(record.get("mechanisms"))
    sample: UnifiedSample = available_sample(record["sample"], switches)
    sections = [
        "[CLAIM]",
        sample.claim_text,
        "",
        "[CLAIM_METADATA]",
        f"claim_images={len(sample.claim_image_paths)}",
        "",
        "[EVIDENCE_GRAPH]",
        _graph_summary_text(record.get("graph_summary", {}))
        if switches["graph_conditioning"]
        else "graph conditioning disabled",
        "",
        "[RETRIEVED_EVIDENCE]",
    ]
    evidence_rows = (
        (record.get("retrieved_evidence", []) or []) if switches["retrieved_evidence"] else []
    )
    if not evidence_rows:
        sections.append("none")
    for idx, hit in enumerate(evidence_rows, start=1):
        text = evidence_semantics(hit).replace("\n", " ")
        publisher = source_domain(hit.get("source_domain") or hit.get("url")) or "unknown publisher"
        sections.append(f"{idx}. publisher={publisher}\n{text[:max_evidence_chars]}")
    sections.extend(
        [
            "",
            "[TASK]",
            "Choose exactly one label: supported or refuted."
            if sample.dataset in {"M4FC", "MCFEND"}
            else "Choose exactly one label: supported, refuted, or not_enough_evidence.",
        ]
    )
    return "\n".join(sections)


def _graph_summary_text(summary: dict[str, Any]) -> str:
    if not summary:
        return "none"
    node_counts = _compact_counts(summary.get("node_counts", {}))
    edge_counts = _compact_counts(summary.get("edge_counts", {}))
    return (
        f"nodes={summary.get('num_nodes', 0)} edges={summary.get('num_edges', 0)} "
        f"node_types={node_counts} edge_types={edge_counts}"
    )


def _compact_counts(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return "none"
    return ",".join(f"{key}:{value[key]}" for key in sorted(value))
