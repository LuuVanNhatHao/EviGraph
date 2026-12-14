"""Independent graph controls with matched task inputs and readout.

Each family implements its own propagation operator. The HGT task adaptation
uses observable edge weights on static graphs.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from protograph_fc.models.graph import SemanticHGTGraphEncoder
from protograph_fc.models.objectives import claim_evidence_consistency
from protograph_fc.science.architecture import resolve_mechanisms


def destination_softmax(scores, dst):
    result = torch.zeros_like(scores)
    for node in torch.unique(dst):
        keep = dst == node
        work = (
            scores[keep].float()
            if scores.dtype in (torch.float16, torch.bfloat16)
            else scores[keep]
        )
        result[keep] = torch.softmax(work, dim=0).to(scores.dtype)
    return result


def edges(graph, valid, *, self_loops=False):
    parts, rels, weights = [], [], []
    for name, edge in graph["edge_index_by_type"].items():
        edge = edge.to(valid.device)
        keep = valid[edge[0]] & valid[edge[1]]
        parts.append(edge[:, keep])
        rels.append(
            torch.full(
                (int(keep.sum()),),
                graph["edge_type_mapping"][name],
                dtype=torch.long,
                device=valid.device,
            )
        )
        weight = (
            graph.get("edge_weight_by_type", {})
            .get(name, torch.ones(edge.shape[1], device=valid.device))
            .to(valid.device)
        )
        if not torch.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("Invalid edge attributes")
        weights.append(weight[keep])
    edge = (
        torch.cat(parts, dim=1)
        if parts
        else torch.empty((2, 0), dtype=torch.long, device=valid.device)
    )
    relation = torch.cat(rels) if rels else torch.empty(0, dtype=torch.long, device=valid.device)
    weight = torch.cat(weights) if weights else torch.empty(0, device=valid.device)
    if self_loops:
        nodes = valid.nonzero().flatten()
        edge = torch.cat((edge, torch.stack((nodes, nodes))), dim=1)
        relation = torch.cat((relation, torch.zeros_like(nodes)))
        weight = torch.cat((weight, torch.ones(len(nodes), device=valid.device)))
    return edge[0], edge[1], relation, weight


class GCNLayer(nn.Module):
    """D^-1/2 (A+I) D^-1/2 H W; A[dst,src] counts multiedges.

    Directed conversion preserves all original edges; incoming degrees are used
    on both sides. This directed task adaptation is disclosed in the contract.
    """

    def __init__(self, hidden, **_):
        super().__init__()
        self.linear = nn.Linear(hidden, hidden)

    def forward(self, h, graph, valid):
        src, dst, _, _ = edges(graph, valid, self_loops=True)
        degree = torch.bincount(dst, minlength=len(h)).to(h.dtype).clamp_min(1)
        coefficient = degree[src].rsqrt() * degree[dst].rsqrt()
        aggregate = torch.zeros_like(h).index_add(0, dst, h[src] * coefficient[:, None])
        return F.relu(self.linear(aggregate))


class GATLayer(nn.Module):
    """Original additive LeakyReLU GAT; all incoming edges share softmax."""

    def __init__(self, hidden, heads=4, **_):
        super().__init__()
        if hidden % heads:
            raise ValueError("Head width must divide hidden width")
        self.heads, self.width = heads, hidden // heads
        self.linear = nn.Linear(hidden, hidden, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.width))
        self.a_dst = nn.Parameter(torch.empty(heads, self.width))
        self.bias = nn.Parameter(torch.zeros(hidden))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, h, graph, valid):
        src, dst, _, _ = edges(graph, valid, self_loops=True)
        z = self.linear(h).view(len(h), self.heads, self.width)
        score = F.leaky_relu((z[src] * self.a_src).sum(-1) + (z[dst] * self.a_dst).sum(-1), 0.2)
        alpha = destination_softmax(score, dst)
        message = (alpha[..., None] * z[src]).reshape(-1, h.shape[1])
        return F.elu(torch.zeros_like(h).index_add(0, dst, message) + self.bias)


class RGCNLayer(nn.Module):
    """Relation-degree-normalized sum W_r h_j plus independent self W_0 h_i."""

    def __init__(self, hidden, relations=40, **_):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(relations, hidden, hidden))
        self.self_linear = nn.Linear(hidden, hidden)
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h, graph, valid):
        src, dst, relation, _ = edges(graph, valid)
        result = self.self_linear(h)
        for rel in torch.unique(relation):
            keep = relation == rel
            degree = torch.bincount(dst[keep], minlength=len(h)).clamp_min(1)
            message = (h[src[keep]] @ self.weight[rel]) / degree[dst[keep], None]
            result = result.index_add(0, dst[keep], message)
        return F.relu(result)


class MatchedHGTLayer(nn.Module):
    """Type-specific Q/K/V/A, relation matrices and meta-relation priors.

    Attention normalizes across ALL incoming types/relations per target/head.
    Observable edge importance multiplies messages after softmax (adaptation).
    Static graphs use no temporal encoding or HGSampling.
    """

    def __init__(self, hidden, heads=4, types=24, relations=40, dropout=0.25, **_):
        super().__init__()
        if hidden % heads:
            raise ValueError("Head width must divide hidden width")
        self.heads, self.width = heads, hidden // heads
        self.q = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(types))
        self.k = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(types))
        self.v = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(types))
        self.a = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(types))
        self.att = nn.Parameter(torch.empty(relations, heads, self.width, self.width))
        self.msg = nn.Parameter(torch.empty(relations, heads, self.width, self.width))
        self.prior = nn.Parameter(torch.ones(types, relations, types, heads))
        self.skip = nn.Parameter(torch.ones(types))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(types))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.att)
        nn.init.xavier_uniform_(self.msg)

    def forward(self, h, graph, valid):
        node_type = torch.where(
            valid, graph["node_type_ids"], torch.zeros_like(graph["node_type_ids"])
        )
        q, k, v = (torch.zeros_like(h) for _ in range(3))
        for kind in torch.unique(node_type[valid]):
            mask = valid & (node_type == kind)
            q[mask], k[mask], v[mask] = (
                self.q[kind](h[mask]),
                self.k[kind](h[mask]),
                self.v[kind](h[mask]),
            )
        src, dst, relation, weight = edges(graph, valid)
        q, k, v = (t.view(len(h), self.heads, self.width) for t in (q, k, v))
        key = torch.einsum("ehd,ehdf->ehf", k[src], self.att[relation])
        score = (
            (q[dst] * key).sum(-1)
            * self.prior[node_type[src], relation, node_type[dst]]
            / math.sqrt(self.width)
        )
        alpha = destination_softmax(score, dst)
        value = torch.einsum("ehd,ehdf->ehf", v[src], self.msg[relation])
        message = (alpha[..., None] * value * weight[:, None, None]).reshape(-1, h.shape[1])
        aggregate = torch.zeros_like(h).index_add(0, dst, message)
        result = torch.zeros_like(h)
        for kind in torch.unique(node_type[valid]):
            mask = valid & (node_type == kind)
            proposal = self.dropout(self.a[kind](F.gelu(aggregate[mask])))
            gate = torch.sigmoid(self.skip[kind])
            result[mask] = self.norm[kind](gate * proposal + (1 - gate) * h[mask])
        return result


class MatchedReadoutEncoder(nn.Module):
    """Common task adapter, independently implemented from EviGraph propagation."""

    layer_class = None

    def __init__(
        self,
        *,
        input_dim=1040,
        hidden_dim=384,
        num_labels=3,
        num_layers=3,
        num_heads=4,
        num_node_types=16,
        num_edge_types=32,
        dropout=0.25,
        mechanisms=None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mechanisms = resolve_mechanisms(mechanisms)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.node_type_embedding = nn.Embedding(num_node_types + 8, hidden_dim)
        self.layers = (
            nn.ModuleList(
                self.layer_class(
                    hidden_dim,
                    heads=num_heads,
                    types=num_node_types + 8,
                    relations=num_edge_types + 8,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            )
            if self.layer_class
            else nn.ModuleList()
        )
        self.claim_attention = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1)
        )
        self.graph_classifier = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_labels),
        )
        if not self.mechanisms["claim_aware_pooling"]:
            self.claim_attention.requires_grad_(False)

    def forward(self, graph):
        if (
            graph.get("mechanisms") is not None
            and resolve_mechanisms(graph["mechanisms"]) != self.mechanisms
        ):
            raise ValueError("Graph mechanism mismatch")
        valid = graph.get(
            "node_mask", torch.ones(len(graph["x"]), dtype=torch.bool, device=graph["x"].device)
        )
        x = torch.where(valid[:, None], graph["x"], torch.zeros_like(graph["x"]))
        types = torch.where(valid, graph["node_type_ids"], torch.zeros_like(graph["node_type_ids"]))
        h = self.input_proj(x) + self.node_type_embedding(types)
        h = torch.where(valid[:, None], h, torch.zeros_like(h))
        for layer in self.layers:
            h = layer(h, graph, valid)
            h = torch.where(valid[:, None], h, torch.zeros_like(h))
        masks = [
            graph[key].bool() & valid for key in ("claim_mask", "evidence_mask", "source_mask")
        ]

        def mean(mask):
            return h[mask].mean(0) if mask.any() else h.new_zeros(self.hidden_dim)

        claim, source = mean(masks[0]), mean(masks[2])
        evidence = h[masks[1]]
        if len(evidence):
            scores = self.claim_attention(
                torch.cat((evidence, claim.expand_as(evidence)), -1)
            ).flatten()
            beta = (
                torch.softmax(scores, 0)
                if self.mechanisms["claim_aware_pooling"]
                else scores.new_full(scores.shape, 1 / len(scores))
            )
            pooled = (evidence * beta[:, None]).sum(0)
        else:
            pooled, beta = h.new_zeros(self.hidden_dim), h.new_zeros(0)
        if not self.mechanisms["source_readout"]:
            source = torch.zeros_like(source)
        z = torch.cat((claim, pooled, source, (claim - pooled).abs()))
        ids = graph.get("evidence_id_by_node", graph["node_ids"])
        evidence_ids = [ids[i] for i in masks[1].nonzero().flatten().tolist()]
        return {
            "graph_embedding": z,
            "graph_verdict_logits": self.graph_classifier(z),
            "node_embeddings": h,
            "claim_pool": claim,
            "evidence_pool": pooled,
            "source_pool": source,
            "evidence_ids": evidence_ids,
            "evidence_pooling_weights": beta,
            "relation_consistency_loss": claim_evidence_consistency(
                claim, pooled, has_evidence=bool(len(evidence))
            ),
            "evidence_scores": h.new_zeros(len(evidence)),
            "evidence_supervision_active": False,
        }


class NoGraphPoolingEncoder(MatchedReadoutEncoder):
    """A01: no messages, same additive claim-aware readout/head as A06."""


class GCNEncoder(MatchedReadoutEncoder):
    layer_class = GCNLayer


class GATEncoder(MatchedReadoutEncoder):
    layer_class = GATLayer


class RGCNEncoder(MatchedReadoutEncoder):
    layer_class = RGCNLayer


class MatchedHGTEncoder(MatchedReadoutEncoder):
    layer_class = MatchedHGTLayer


FAMILIES = {
    "pooling_matched_v3": NoGraphPoolingEncoder,
    "gcn_v3": GCNEncoder,
    "gat_v3": GATEncoder,
    "rgcn_v3": RGCNEncoder,
    "matched_hgt_v3": MatchedHGTEncoder,
    "evigraph_semantic_v2": SemanticHGTGraphEncoder,
}


def build_encoder(family, **kwargs):
    if family not in FAMILIES:
        raise ValueError("Unknown independent baseline family: " + family)
    return FAMILIES[family](**kwargs)


def parameter_counts(model):
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
