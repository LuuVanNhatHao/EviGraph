from __future__ import annotations

import math

from typing import Any

from protograph_fc.core import MissingDependencyError

from protograph_fc.science.architecture import ARCHITECTURE_VERSION, resolve_mechanisms

from protograph_fc.models.objectives import claim_evidence_consistency

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


class SemanticHGTGraphEncoder(nn.Module if nn is not None else object):  # type: ignore[misc]
    """EviGraph encoder with relation-wise attention and claim-aware readout.

    Incoming edges normalize within each destination/relation bucket. Retrieval
    importance weights messages after softmax; pooled claim, evidence, and source
    states form the graph representation.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int = 384,
        num_node_types: int = 16,
        num_edge_types: int = 32,
        num_labels: int = 4,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
        mechanisms: dict | None = None,
        evidence_supervision: bool = False,
    ) -> None:
        if torch is None or nn is None:
            raise MissingDependencyError("SemanticHGTGraphEncoder requires torch")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_labels = num_labels
        self.mechanisms = resolve_mechanisms(mechanisms)
        self.architecture_version = ARCHITECTURE_VERSION
        self.evidence_supervision = bool(evidence_supervision)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.node_type_embedding = nn.Embedding(num_node_types + 8, hidden_dim)
        self.edge_type_embedding = nn.Embedding(
            num_edge_types + 8 if self.mechanisms["relation_typing"] else 1, hidden_dim
        )
        self.layers = nn.ModuleList(
            _SemanticHGTLayer(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        )
        self.claim_attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.evidence_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.graph_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_labels),
        )
        if not self.mechanisms["claim_aware_pooling"]:
            self.claim_attention.requires_grad_(False)
        if not self.evidence_supervision:
            self.evidence_scorer.requires_grad_(False)
        if num_layers == 0:
            self.edge_type_embedding.requires_grad_(False)

    def forward(self, graph: dict[str, Any], *, return_attention: bool = False) -> dict[str, Any]:
        if (
            graph.get("mechanisms") is not None
            and resolve_mechanisms(graph["mechanisms"]) != self.mechanisms
        ):
            raise ValueError("Graph mechanisms do not match the registered encoder")
        valid = graph.get(
            "node_mask", torch.ones(graph["x"].shape[0], dtype=torch.bool, device=graph["x"].device)
        ).bool()
        x = torch.where(valid.unsqueeze(-1), graph["x"], torch.zeros_like(graph["x"]))
        node_type_ids = torch.where(
            valid, graph["node_type_ids"].clamp_min(0), torch.zeros_like(graph["node_type_ids"])
        )
        h = self.input_proj(x) + self.node_type_embedding(node_type_ids)
        h = h * valid.unsqueeze(-1)
        layer_details = []
        for layer in self.layers:
            result = layer(
                h,
                graph,
                self.edge_type_embedding,
                retrieval_weighting=self.mechanisms["retrieval_edge_weighting"],
                node_mask=valid,
                return_details=return_attention,
            )
            if return_attention:
                h, detail = result
                layer_details.append(detail)
            else:
                h = result
        claim_mask, evidence_mask, source_mask = (
            graph[key].bool() & valid for key in ("claim_mask", "evidence_mask", "source_mask")
        )
        claim_pool = _masked_mean(h, claim_mask)
        evidence_pool, pooling_weights = self._claim_aware_pool(
            h, evidence_mask, claim_pool, return_weights=True
        )
        source_pool = (
            _masked_mean(h, source_mask)
            if self.mechanisms["source_readout"]
            else h.new_zeros(self.hidden_dim)
        )
        graph_embedding = torch.cat(
            [claim_pool, evidence_pool, source_pool, torch.abs(claim_pool - evidence_pool)],
            dim=-1,
        )
        logits = self.graph_classifier(graph_embedding)
        evidence_node_embeddings = h[evidence_mask]
        if self.evidence_supervision and evidence_node_embeddings.numel():
            claim_context = claim_pool.expand(evidence_node_embeddings.shape[0], -1)
            evidence_scores = self.evidence_scorer(
                torch.cat([evidence_node_embeddings, claim_context], dim=-1)
            ).squeeze(-1)
        else:
            evidence_scores = h.new_zeros((len(evidence_node_embeddings),))
        importance = h.new_zeros(h.shape[0])
        importance[evidence_mask] = pooling_weights
        consistency = claim_evidence_consistency(
            claim_pool, evidence_pool, has_evidence=bool(evidence_mask.any())
        )
        node_ids = graph.get(
            "evidence_id_by_node", graph.get("node_ids", [str(i) for i in range(len(h))])
        )
        evidence_ids = [
            node_ids[i] for i in evidence_mask.nonzero(as_tuple=False).flatten().tolist()
        ]
        return {
            "graph_embedding": graph_embedding,
            "node_embeddings": h,
            "evidence_node_embeddings": evidence_node_embeddings,
            "evidence_scores": evidence_scores,
            "graph_verdict_logits": logits,
            "node_importance_scores": importance,
            "relation_consistency_loss": consistency,
            "claim_pool": claim_pool,
            "evidence_pool": evidence_pool,
            "source_pool": source_pool,
            "evidence_pooling_weights": pooling_weights,
            "evidence_ids": evidence_ids,
            "evidence_supervision_active": self.evidence_supervision,
            "attention_details": layer_details if return_attention else None,
        }

    def _claim_aware_pool(
        self, h: Any, mask: Any, claim_pool: Any, *, return_weights: bool = False
    ) -> Any:
        mask = mask.to(h.device)
        evidence = h[mask]
        if evidence.numel() == 0:
            pooled, weights = h.new_zeros(h.shape[-1]), h.new_zeros((0,))
            return (pooled, weights) if return_weights else pooled
        claim_context = claim_pool.expand(evidence.shape[0], -1)
        if self.mechanisms["claim_aware_pooling"]:
            scores = self.claim_attention(torch.cat([evidence, claim_context], dim=-1)).squeeze(-1)
            weights = torch.softmax(
                scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores, dim=0
            ).to(h.dtype)
        else:
            weights = h.new_full((len(evidence),), 1.0 / len(evidence))
        pooled = (weights.unsqueeze(-1) * evidence).sum(dim=0)
        return (pooled, weights) if return_weights else pooled

    def forward_batch(self, graphs: list[dict[str, Any]]) -> dict[str, Any]:
        if not graphs:
            raise ValueError("Graph microbatch cannot be empty")
        outputs = [self(graph) for graph in graphs]
        return {
            "graphs": outputs,
            "graph_embeddings": torch.stack([o["graph_embedding"] for o in outputs]),
            "logits": torch.stack([o["graph_verdict_logits"] for o in outputs]),
        }


class _SemanticHGTLayer(nn.Module if nn is not None else object):  # type: ignore[misc]
    def __init__(self, *, hidden_dim: int, num_heads: int, dropout: float) -> None:
        if torch is None or nn is None:
            raise MissingDependencyError("Semantic HGT layer requires torch")
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: Any,
        graph: dict[str, Any],
        edge_type_embedding: Any,
        *,
        retrieval_weighting: bool = True,
        node_mask=None,
        return_details: bool = False,
    ) -> Any:
        aggregate = torch.zeros_like(h)
        details = {"attention": {}, "messages": {}, "edges": {}}
        valid = (
            torch.ones(len(h), dtype=torch.bool, device=h.device)
            if node_mask is None
            else node_mask.to(h.device)
        )
        for rel_name, edge_index in graph["edge_index_by_type"].items():
            if edge_index.numel() == 0:
                continue
            rel_id = int(graph["edge_type_mapping"].get(rel_name, len(graph["edge_type_mapping"])))
            rel_id = min(rel_id, edge_type_embedding.num_embeddings - 1)
            src, dst = edge_index[0].to(h.device), edge_index[1].to(h.device)
            keep = valid[src] & valid[dst]
            src, dst = src[keep], dst[keep]
            if src.numel() == 0:
                continue
            rel = edge_type_embedding(torch.tensor(rel_id, dtype=torch.long, device=h.device)).view(
                self.num_heads, self.head_dim
            )
            q = self.q_proj(h[dst]).view(-1, self.num_heads, self.head_dim)
            k = self.k_proj(h[src]).view(-1, self.num_heads, self.head_dim)
            v = self.v_proj(h[src]).view(-1, self.num_heads, self.head_dim)
            work_type = torch.float32 if h.dtype in (torch.float16, torch.bfloat16) else h.dtype
            scores = (q.to(work_type) * (k.to(work_type) + rel.to(work_type).unsqueeze(0))).sum(
                dim=-1
            ) / math.sqrt(self.head_dim)
            attn = _edge_softmax(scores, dst, h.shape[0])
            msg = (attn.unsqueeze(-1) * (v + rel.unsqueeze(0))).reshape(-1, self.hidden_dim)
            weights = graph.get("edge_weight_by_type", {}).get(rel_name)
            if weights is not None:
                weights = weights.to(h.device, dtype=work_type)[keep]
                if not torch.isfinite(weights).all() or (weights < 0).any():
                    raise ValueError("Edge weights must be finite and nonnegative")
                if not retrieval_weighting:
                    is_retrieval = graph.get("retrieval_weight_mask_by_type", {}).get(rel_name)
                    if is_retrieval is None:
                        raise ValueError(
                            "Weight ablation requires explicit retrieval-derived edge attributes"
                        )
                    weights = torch.where(
                        is_retrieval.to(h.device)[keep], torch.ones_like(weights), weights
                    )
                msg = msg * weights.unsqueeze(-1)
            aggregate.index_add_(0, dst, msg.to(h.dtype))
            if return_details:
                details["attention"][rel_name] = attn
                details["messages"][rel_name] = msg
                details["edges"][rel_name] = torch.stack([src, dst])
        if return_details:
            details["aggregate_before_projection"] = aggregate
        aggregate = self.out_proj(aggregate)
        gate = torch.sigmoid(self.gate(torch.cat([h, aggregate], dim=-1)))
        h = self.norm(h + self.dropout(gate * aggregate))
        h = self.ffn_norm(h + self.dropout(self.ffn(h)))
        h = torch.where(valid.unsqueeze(-1), h, torch.zeros_like(h))
        return (h, details) if return_details else h


def _edge_softmax(scores: Any, dst: Any, num_nodes: int) -> Any:
    out = torch.zeros_like(scores)
    for node in torch.unique(dst):
        mask = dst == node
        out[mask] = torch.softmax(scores[mask], dim=0)
    return out


def _masked_mean(x: Any, mask: Any) -> Any:
    if torch is None:
        raise MissingDependencyError("Graph pooling requires torch")
    weights = mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
    return torch.where(weights.bool(), x, torch.zeros_like(x)).sum(dim=0) / weights.sum().clamp_min(
        1.0
    )
