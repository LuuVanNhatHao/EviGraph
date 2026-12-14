from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from protograph_fc.graph.builder import build_graph_for_sample
from protograph_fc.graph.tensors import tensorize_graph
from protograph_fc.models.fusion import canonical_fuse_decision
from protograph_fc.models.graph import SemanticHGTGraphEncoder, _SemanticHGTLayer
from protograph_fc.models.verifier import (
    FusionEncoderVerifier,
    build_encoder_text,
    encoder_record,
    graph_feature_vector,
)
from protograph_fc.science.architecture import prediction_policy, resolve_mechanisms
from protograph_fc.schemas import UnifiedSample
from protograph_fc.models.objectives import (
    claim_evidence_consistency,
    training_class_weights,
    weighted_cross_entropy,
)


@pytest.fixture(autouse=True)
def deterministic_tensors():
    torch.manual_seed(13)


def graph_fixture():
    return {
        "x": torch.randn(5, 6),
        "node_type_ids": torch.tensor([0, 3, 3, 9, 2]),
        "node_ids": ["claim", "node-a", "node-b", "source", "image"],
        "evidence_id_by_node": ["claim", "evidence-a", "evidence-b", "source", "image"],
        "claim_mask": torch.tensor([1, 0, 0, 0, 1], dtype=torch.bool),
        "evidence_mask": torch.tensor([0, 1, 1, 0, 0], dtype=torch.bool),
        "source_mask": torch.tensor([0, 0, 0, 1, 0], dtype=torch.bool),
        "node_mask": torch.ones(5, dtype=torch.bool),
        "edge_type_mapping": {
            "claim_to_evidence": 0,
            "evidence_to_source": 1,
            "source_from": 2,
            "same_source": 3,
        },
        "edge_index_by_type": {
            "claim_to_evidence": torch.tensor([[0, 0], [1, 2]]),
            "evidence_to_source": torch.tensor([[1, 2], [3, 3]]),
            "source_from": torch.tensor([[1, 2], [3, 3]]),
            "same_source": torch.tensor([[1, 2], [2, 1]]),
        },
        "edge_weight_by_type": {
            "claim_to_evidence": torch.tensor([0.2, 0.8]),
            "evidence_to_source": torch.ones(2),
            "source_from": torch.ones(2),
            "same_source": torch.ones(2),
        },
        "retrieval_weight_mask_by_type": {
            "claim_to_evidence": torch.ones(2, dtype=torch.bool),
            "evidence_to_source": torch.zeros(2, dtype=torch.bool),
            "source_from": torch.zeros(2, dtype=torch.bool),
            "same_source": torch.zeros(2, dtype=torch.bool),
        },
    }


def encoder(hidden=8, layers=2, mechanisms=None):
    return SemanticHGTGraphEncoder(
        input_dim=6,
        hidden_dim=hidden,
        num_heads=2 if hidden == 8 else 4,
        num_layers=layers,
        num_labels=3,
        dropout=0.0,
        mechanisms=mechanisms,
    ).eval()


def affine(x, layer):
    return x @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()


def stable_softmax(values, axis=0):
    values = values - values.max(axis=axis, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=axis, keepdims=True)


def normalization(x, layer):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(
        x.var(-1, keepdims=True) + layer.eps
    ) * layer.weight.detach().numpy() + layer.bias.detach().numpy()


def test_attention_messages_and_refinement_match_independent_numpy_reference():
    graph = graph_fixture()
    layer = _SemanticHGTLayer(hidden_dim=8, num_heads=2, dropout=0.0).double().eval()
    relation = nn.Embedding(8, 8).double()
    h = torch.randn(5, 8, dtype=torch.double)
    result, details = layer(h, graph, relation, return_details=True)
    raw = h.detach().numpy()
    aggregate = np.zeros_like(raw)
    for name, edge_index in graph["edge_index_by_type"].items():
        src, dst = edge_index.numpy()
        rel = relation.weight[graph["edge_type_mapping"][name]].detach().numpy().reshape(2, 4)
        q, k, v = [
            affine(raw[index], module).reshape(-1, 2, 4)
            for index, module in ((dst, layer.q_proj), (src, layer.k_proj), (src, layer.v_proj))
        ]
        scores = (q * (k + rel)).sum(-1) / math.sqrt(4)
        alpha = np.zeros_like(scores)
        for destination in np.unique(dst):
            mask = dst == destination
            alpha[mask] = stable_softmax(scores[mask])
            np.testing.assert_allclose(alpha[mask].sum(0), np.ones(2), atol=1e-12)
        message = (alpha[..., None] * (v + rel)).reshape(-1, 8) * graph["edge_weight_by_type"][
            name
        ].numpy()[:, None]
        np.add.at(aggregate, dst, message)
        np.testing.assert_allclose(details["attention"][name].detach(), alpha, atol=1e-12)
        np.testing.assert_allclose(details["messages"][name].detach(), message, atol=1e-12)
    np.testing.assert_allclose(
        details["aggregate_before_projection"].detach(), aggregate, atol=1e-12
    )
    projected = affine(aggregate, layer.out_proj)
    gate = 1.0 / (1.0 + np.exp(-affine(np.concatenate([raw, projected], -1), layer.gate)))
    first = normalization(raw + gate * projected, layer.norm)
    ff = affine(first, layer.ffn[0])
    ff = 0.5 * ff * (1.0 + np.vectorize(math.erf)(ff / math.sqrt(2.0)))
    expected = normalization(first + affine(ff, layer.ffn[3]), layer.ffn_norm)
    np.testing.assert_allclose(result.detach(), expected, atol=2e-12, rtol=2e-12)
    assert np.array_equal(aggregate[0], np.zeros(8))  # isolated destination


@pytest.mark.parametrize("weight", [0.0, 1e-12, 0.25, 0.75])
def test_single_neighbor_retrieval_weight_modulates_post_softmax_message(weight):
    layer = _SemanticHGTLayer(hidden_dim=4, num_heads=2, dropout=0.0).eval()
    table = nn.Embedding(2, 4)
    graph = {
        "edge_type_mapping": {"r": 0},
        "edge_index_by_type": {"r": torch.tensor([[0], [1]])},
        "edge_weight_by_type": {"r": torch.tensor([weight])},
        "retrieval_weight_mask_by_type": {"r": torch.tensor([True])},
    }
    h = torch.randn(2, 4)
    _, detail = layer(h, graph, table, return_details=True)
    expected = weight * (affine(h[:1].numpy(), layer.v_proj) + table.weight[0].detach().numpy())
    np.testing.assert_allclose(detail["attention"]["r"].detach(), np.ones((1, 2)), atol=0)
    np.testing.assert_allclose(detail["messages"]["r"].detach(), expected, atol=1e-7)
    assert torch.isfinite(detail["messages"]["r"]).all()
    _, neutral = layer(h, graph, table, retrieval_weighting=False, return_details=True)
    assert torch.allclose(neutral["messages"]["r"], layer.v_proj(h[:1]) + table.weight[0])


def test_relation_key_shift_cancels_in_softmax_but_relation_values_still_change():
    layer = _SemanticHGTLayer(hidden_dim=4, num_heads=2, dropout=0.0).double().eval()
    table = nn.Embedding(2, 4).double()
    h = torch.randn(3, 4, dtype=torch.double)
    graph = {
        "edge_type_mapping": {"r": 0},
        "edge_index_by_type": {"r": torch.tensor([[0, 1], [2, 2]])},
    }
    _, a = layer(h, graph, table, return_details=True)
    with torch.no_grad():
        table.weight[0] += torch.tensor([0.2, -0.4, 0.3, 0.6], dtype=torch.double)
    _, b = layer(h, graph, table, return_details=True)
    assert torch.allclose(a["attention"]["r"], b["attention"]["r"], atol=1e-12, rtol=1e-12)
    assert not torch.allclose(a["messages"]["r"], b["messages"]["r"])


def test_additive_claim_pooling_reference_and_non_degenerate_claim_dependence():
    model = encoder(layers=0).double()
    h = torch.randn(4, 8, dtype=torch.double)
    claim = torch.linspace(-1.0, 1.0, 8, dtype=torch.double)
    mask = torch.tensor([False, True, True, False])
    pooled, weights = model._claim_aware_pool(h, mask, claim, return_weights=True)
    pair = np.concatenate([h[mask].numpy(), np.tile(claim.numpy(), (2, 1))], -1)
    scores = affine(
        np.tanh(affine(pair, model.claim_attention[0])), model.claim_attention[2]
    ).squeeze(-1)
    beta = stable_softmax(scores)
    np.testing.assert_allclose(weights.detach(), beta, atol=1e-12)
    np.testing.assert_allclose(
        pooled.detach(), (beta[:, None] * h[mask].numpy()).sum(0), atol=1e-12
    )
    _, other = model._claim_aware_pool(h, mask, claim * -3, return_weights=True)
    assert not torch.allclose(weights, other, atol=1e-7)
    assert float(weights.detach().sum()) == pytest.approx(1.0)


def test_mean_pooling_and_empty_evidence_are_explicit():
    model = encoder(mechanisms={"claim_aware_pooling": False})
    graph = graph_fixture()
    output = model(graph)
    assert torch.equal(output["evidence_pooling_weights"], torch.tensor([0.5, 0.5]))
    assert not any(p.requires_grad for p in model.claim_attention.parameters())
    graph["evidence_mask"].zero_()
    graph["source_mask"].zero_()
    empty = model(graph)
    assert empty["evidence_ids"] == [] and empty["evidence_pooling_weights"].numel() == 0
    assert (
        torch.count_nonzero(empty["evidence_pool"])
        == torch.count_nonzero(empty["source_pool"])
        == 0
    )
    assert empty["relation_consistency_loss"].item() == 0.0
    assert torch.isfinite(empty["graph_verdict_logits"]).all()


def test_provenance_has_forward_and_gradient_path_without_reverse_source_messages():
    model, graph = encoder(), graph_fixture()
    graph["x"].requires_grad_()
    output = model(graph)
    output["graph_verdict_logits"][0].backward()
    assert graph["x"].grad[3].abs().sum() > 0
    changed = copy.deepcopy(graph_fixture())
    changed["x"] = graph["x"].detach().clone()
    changed["x"][3, 0] += 1.0
    other = model(changed)
    assert not torch.allclose(output["source_pool"], other["source_pool"])
    assert not torch.allclose(output["graph_verdict_logits"], other["graph_verdict_logits"])
    assert torch.equal(
        output["node_embeddings"][[0, 1, 2, 4]], other["node_embeddings"][[0, 1, 2, 4]]
    )


def test_source_readout_ablation_preserves_width_and_removes_source_input_gradient():
    model, graph = encoder(mechanisms={"source_readout": False}), graph_fixture()
    graph["x"].requires_grad_()
    output = model(graph)
    assert output["graph_embedding"].shape == (32,)
    assert torch.count_nonzero(output["graph_embedding"][16:24]) == 0
    output["graph_verdict_logits"].sum().backward()
    assert torch.count_nonzero(graph["x"].grad[3]) == 0


def permute_graph(graph, order):
    result = copy.deepcopy(graph)
    inverse = torch.argsort(order)
    for key in ("x", "node_type_ids", "claim_mask", "evidence_mask", "source_mask", "node_mask"):
        result[key] = graph[key][order]
    for key in ("node_ids", "evidence_id_by_node"):
        result[key] = [graph[key][i] for i in order]
    result["edge_index_by_type"] = {
        name: inverse[edges] for name, edges in graph["edge_index_by_type"].items()
    }
    return result


def test_node_permutation_preserves_graph_outputs_and_evidence_weight_alignment():
    model, graph = encoder(), graph_fixture()
    output = model(graph)
    other = model(permute_graph(graph, torch.tensor([3, 2, 4, 0, 1])))
    assert torch.allclose(output["graph_embedding"], other["graph_embedding"], atol=1e-6, rtol=1e-5)
    assert torch.allclose(
        output["graph_verdict_logits"], other["graph_verdict_logits"], atol=1e-6, rtol=1e-5
    )
    aligned = dict(
        zip(output["evidence_ids"], output["evidence_pooling_weights"].tolist(), strict=True)
    )
    assert aligned == pytest.approx(
        dict(zip(other["evidence_ids"], other["evidence_pooling_weights"].tolist(), strict=True)),
        abs=1e-6,
    )


def test_readout_is_independently_calculated_four_part_1536_vector():
    graph, model = graph_fixture(), encoder(hidden=384, layers=1)
    output = model(graph)
    h = output["node_embeddings"].detach().numpy()
    claim = h[graph["claim_mask"]].mean(0)
    evidence = (
        output["evidence_pooling_weights"].detach().numpy()[:, None] * h[graph["evidence_mask"]]
    ).sum(0)
    source = h[graph["source_mask"]].mean(0)
    expected = np.concatenate([claim, evidence, source, np.abs(claim - evidence)])
    np.testing.assert_allclose(output["graph_embedding"].detach(), expected, atol=2e-6, rtol=1e-5)
    assert output["graph_embedding"].numel() == model.graph_classifier[0].in_features == 1536
    assert [
        module.out_features for module in model.graph_classifier if isinstance(module, nn.Linear)
    ] == [384, 192, 3]


def test_padding_nan_features_and_incident_edges_are_masked_before_computation():
    graph, model = graph_fixture(), encoder()
    expected = model(graph)
    padded = copy.deepcopy(graph)
    padded["x"] = torch.cat([graph["x"], torch.full((2, 6), float("nan"))]).requires_grad_()
    padded["node_type_ids"] = torch.cat([graph["node_type_ids"], torch.tensor([999, 999])])
    for key in ("claim_mask", "evidence_mask", "source_mask"):
        padded[key] = torch.cat([graph[key], torch.tensor([True, True])])
    padded["node_mask"] = torch.cat([graph["node_mask"], torch.tensor([False, False])])
    padded["node_ids"] += ["padding1", "padding2"]
    padded["evidence_id_by_node"] += ["padding1", "padding2"]
    padded["edge_index_by_type"]["same_source"] = torch.cat(
        [graph["edge_index_by_type"]["same_source"], torch.tensor([[5], [1]])], 1
    )
    padded["edge_weight_by_type"]["same_source"] = torch.ones(3)
    padded["retrieval_weight_mask_by_type"]["same_source"] = torch.zeros(3, dtype=torch.bool)
    actual = model(padded)
    assert torch.allclose(actual["graph_embedding"], expected["graph_embedding"], atol=1e-6)
    assert torch.count_nonzero(actual["node_embeddings"][5:]) == 0
    actual["graph_verdict_logits"].sum().backward()
    assert torch.isfinite(padded["x"].grad).all() and torch.count_nonzero(padded["x"].grad[5:]) == 0


def test_variable_graph_sizes_microbatch_remains_graph_local():
    model, a = encoder(), graph_fixture()
    b = copy.deepcopy(a)
    b["evidence_mask"].zero_()
    b["source_mask"].zero_()
    b["node_mask"][-2:] = False
    output = model.forward_batch([a, b])
    assert output["logits"].shape == (2, 3)
    assert torch.equal(output["logits"][0], model(a)["graph_verdict_logits"])
    assert torch.equal(output["logits"][1], model(b)["graph_verdict_logits"])


def test_active_components_have_finite_gradients_and_inactive_scorer_is_frozen():
    model, graph = encoder(), graph_fixture()
    output = model(graph)
    F.cross_entropy(output["graph_verdict_logits"].view(1, -1), torch.tensor([1])).backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        else:
            assert parameter.grad is None, name
    for name in (
        "input_proj",
        "layers.0.q_proj",
        "layers.0.k_proj",
        "layers.0.v_proj",
        "edge_type_embedding",
        "claim_attention",
        "graph_classifier",
    ):
        assert (
            sum(
                float(p.grad.abs().sum())
                for key, p in model.named_parameters()
                if key.startswith(name) and p.grad is not None
            )
            > 0
        ), name
    assert not any(p.requires_grad for p in model.evidence_scorer.parameters())


def test_consistency_is_dimension_mean_with_evidence_stop_gradient():
    claim, evidence = torch.randn(8, requires_grad=True), torch.randn(8, requires_grad=True)
    expected = 2.0 / 8 * (claim.detach() - evidence.detach())
    loss = claim_evidence_consistency(claim, evidence, has_evidence=True)
    loss.backward()
    assert torch.allclose(claim.grad, expected)
    assert evidence.grad is None
    assert claim_evidence_consistency(claim, evidence, has_evidence=False).item() == 0.0


def test_class_weighting_survives_singleton_reduction_and_matches_reference():
    logits = torch.tensor([[0.2, -0.4, 0.5]], dtype=torch.double, requires_grad=True)
    label, weights = torch.tensor([1]), torch.tensor([0.5, 3.0, 1.0], dtype=torch.double)
    actual = weighted_cross_entropy(logits, label, class_weights=weights)
    expected = -3.0 * (float(logits[0, 1].detach()) - np.log(np.exp(logits.detach().numpy()).sum()))
    assert actual.item() == pytest.approx(expected, abs=1e-12)
    assert actual.item() == pytest.approx(3.0 * F.cross_entropy(logits, label).item())
    assert weighted_cross_entropy(logits, label, class_weights=weights).item() == pytest.approx(
        expected
    )
    actual.backward()
    target = stable_softmax(logits.detach().numpy(), axis=1)
    target[0, 1] -= 1.0
    np.testing.assert_allclose(logits.grad, 3.0 * target, atol=1e-12)
    np.testing.assert_allclose(
        training_class_weights([0, 0, 0, 1], 3), [2.0 / 3.0, 2.0, 0.0], atol=1e-7
    )


def test_canonical_fusion_is_convex_argmax_without_historical_margin_override():
    policy = prediction_policy(2)
    actual = canonical_fuse_decision(
        verifier_probs=[0.49, 0.51], graph_probs=[0.6, 0.4], config=policy
    )
    expected = 0.7 * np.array([0.49, 0.51]) + 0.3 * np.array([0.6, 0.4])
    np.testing.assert_allclose(list(actual["scores"].values()), expected, atol=1e-12)
    assert actual["label_id"] == 0 and actual["override_blocked"] is False
    assert expected.sum() == pytest.approx(1.0) and actual["margin"] < 0.08
    assert (
        canonical_fuse_decision(verifier_probs=[0.5, 0.5], graph_probs=[0.5, 0.5], config=policy)[
            "label_id"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="dimension"):
        canonical_fuse_decision(
            verifier_probs=[0.1, 0.2, 0.7], graph_probs=[0.5, 0.5], config=policy
        )


class TinyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(12, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(
            last_hidden_state=self.embedding(input_ids) * attention_mask[..., None]
        )


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=6, projection_dim=6)
        self.projection = nn.Linear(12, 6)

    def forward(self, pixel_values):
        return SimpleNamespace(image_embeds=self.projection(pixel_values.flatten(1)))


@pytest.mark.parametrize("classes", [2, 3])
def test_verifier_task_dimensions_frozen_graph_and_clip_gradient_boundaries(classes):
    model = FusionEncoderVerifier(
        graph_feature_dim=1536 + classes,
        fusion_hidden_dim=8,
        num_labels=classes,
        dropout=0.0,
        text_encoder=TinyText(),
        vision_encoder=TinyVision(),
    ).train()
    graph_features = torch.randn(2, 1536 + classes, requires_grad=True)
    output = model(
        input_ids=torch.tensor([[1, 2], [3, 4]]),
        attention_mask=torch.ones(2, 2),
        graph_features=graph_features,
        pixel_values=torch.randn(1, 3, 2, 2),
        image_batch_indices=torch.tensor([0]),
    )
    assert output["logits"].shape == (2, classes) and output["fusion_embedding"].shape == (2, 33)
    assert output["image_mask"].tolist() == [[1.0], [0.0]]
    assert not model.vision_encoder.training
    F.cross_entropy(output["logits"], torch.tensor([0, 1])).backward()
    assert graph_features.grad is None
    assert all(p.grad is None for p in model.vision_encoder.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.graph_projection.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.text_encoder.parameters()
    )
    assert all(p.grad is None for p in model.itm_classifier.parameters())


def test_independent_graph_free_content_only_branches_exclude_graph_images_and_evidence():
    switches = resolve_mechanisms(
        {"graph_conditioning": False, "claim_images": False, "retrieved_evidence": False}
    )
    model = FusionEncoderVerifier(
        graph_feature_dim=0,
        fusion_hidden_dim=8,
        num_labels=3,
        dropout=0.0,
        mechanisms=switches,
        text_encoder=TinyText(),
    ).eval()
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    a = model(**inputs, graph_features=torch.empty(1, 0))
    b = model(
        **inputs,
        graph_features=torch.randn(1, 100),
        pixel_values=torch.randn(1, 3, 2, 2),
        image_batch_indices=torch.tensor([0]),
    )
    assert torch.equal(a["logits"], b["logits"])
    assert model.graph_projection is None and model.vision_encoder is None
    assert torch.count_nonzero(a["fusion_embedding"][:, 8:]) == 0
    sample = UnifiedSample.from_dataset_label(
        sample_id="internal",
        dataset="MR2-E",
        split="train",
        claim_text="A claim",
        raw_label=0,
        claim_image_paths=["private/label/0.jpg"],
    )
    text = build_encoder_text(
        encoder_record(
            sample,
            retrieved_evidence=[{"text": "forbidden evidence"}],
            graph_summary={"num_nodes": 99},
            mechanisms=switches,
        )
    )
    assert "forbidden evidence" not in text and "99" not in text and "claim_images=0" in text


def test_strict_feature_width_cannot_be_silently_padded_or_truncated():
    assert (
        len(graph_feature_vector([0.0] * 1536, [0.0] * 3, expected_dim=1539, strict=True)) == 1539
    )
    with pytest.raises(ValueError, match="dimension"):
        graph_feature_vector([0.0] * 1536, [0.0] * 2, expected_dim=1539, strict=True)


def schema_fixture(mechanisms=None):
    sample = UnifiedSample.from_dataset_label(
        sample_id="internal-id",
        dataset="MR2-E",
        split="train",
        raw_label=0,
        claim_text="An observed claim",
        claim_image_paths=["private/image.png"],
    )
    hits = [
        {
            "atom_id": aid,
            "text": "Observed " + aid,
            "source_id": "https://source.example/document",
            "url": "https://source.example/document",
            "score_fused": score,
            "retrieval_mode": "dense+visual",
            "image_path": "private/evidence.png",
        }
        for aid, score in (("a", 0.3), ("b", 0.8))
    ]
    return build_graph_for_sample(
        sample,
        hits,
        include_sample_evidence=False,
        neutralize_retrieved_source_type=True,
        mechanisms=resolve_mechanisms(mechanisms),
    )


def test_source_pathway_and_same_source_switches_are_independent():
    full = schema_fixture()
    no_nodes = schema_fixture({"source_pathway": False})
    no_dependencies = schema_fixture({"same_source_relations": False})
    assert sum(n.node_type == "source" for n in full.nodes) == 1
    assert not any(n.node_type == "source" for n in no_nodes.nodes)
    assert sum(e.edge_type == "same_source" for e in no_nodes.edges) == 2
    assert sum(e.edge_type == "same_source" for e in full.edges) == 2
    assert not any(e.edge_type == "same_source" for e in no_dependencies.edges)
    assert sum(e.edge_type == "evidence_to_source" for e in no_dependencies.edges) == 2


def test_relation_coarsening_preserves_directed_topology_and_parallel_edge_multiplicity():
    full = schema_fixture()
    untyped = schema_fixture({"relation_typing": False})
    no_claim_types = schema_fixture({"claim_evidence_relations": False})

    def pairs(graph):
        return sorted((e.source, e.target) for e in graph.edges)

    assert pairs(full) == pairs(untyped) == pairs(no_claim_types)
    assert len(full.edges) == len(untyped.edges) == len(no_claim_types.edges)
    assert {e.edge_type for e in untyped.edges} == {"graph_edge"}
    assert not any(
        e.edge_type in {"semantic_neutral", "retrieved_candidate"} for e in no_claim_types.edges
    )


def test_missing_claim_image_has_no_dangling_visual_edges_and_evidence_disable_is_complete():
    no_image = schema_fixture({"claim_images": False})
    tensor = tensorize_graph(no_image, feature_dim=16)
    assert not any(n.node_type == "claim_image" for n in no_image.nodes)
    assert not any(e.edge_type == "visual_similarity" for e in no_image.edges)
    assert tensor["evidence_mask"].sum() == 2
    no_evidence = tensorize_graph(schema_fixture({"retrieved_evidence": False}), feature_dim=16)
    assert no_evidence["evidence_mask"].sum() == no_evidence["source_mask"].sum() == 0


def test_pooling_attribution_does_not_use_the_separate_auxiliary_head():
    model, graph = encoder(), graph_fixture()
    before = model(graph)
    with torch.no_grad():
        for parameter in model.evidence_scorer.parameters():
            parameter.fill_(100.0)
    after = model(graph)
    assert torch.equal(before["evidence_pooling_weights"], after["evidence_pooling_weights"])
    assert torch.equal(before["graph_verdict_logits"], after["graph_verdict_logits"])
    assert before["evidence_ids"] == ["evidence-a", "evidence-b"]


def test_v2_identifier_invariance_preserves_semantics_tensors_and_connectivity():
    def make(sid, aid, prefix):
        sample = UnifiedSample.from_dataset_label(
            sample_id=sid,
            dataset="MR2-E",
            split="test",
            raw_label=0,
            claim_text="Water was observed",
            claim_image_paths=[prefix + "/claim.png"],
        )
        hit = {
            "atom_id": aid,
            "text": "Independent evidence reports water",
            "source_id": "https://publisher.example/" + aid,
            "url": "https://publisher.example/" + aid,
            "image_path": prefix + "/evidence.png",
            "retrieval_mode": "dense+visual",
            "score_fused": 0.4,
        }
        graph = build_graph_for_sample(
            sample, [hit], include_sample_evidence=False, mechanisms=resolve_mechanisms()
        )
        return tensorize_graph(
            graph,
            feature_backend="semantic_hybrid",
            embedding_backend="hashing",
            semantic_dim=24,
            metadata_feature_dim=16,
        )

    a, b = (
        make("train_label_0", "gold0", "private/train/0"),
        make("test_id_999", "changed", "elsewhere/test/9"),
    )
    assert torch.equal(a["x"], b["x"])
    assert torch.equal(a["node_type_ids"], b["node_type_ids"])
    assert all(
        torch.equal(edges, b["edge_index_by_type"][name])
        for name, edges in a["edge_index_by_type"].items()
    )


def test_inactive_loss_diagnostics_remain_zero_with_nan_padding_and_finite_gradients():
    model, graph = encoder(), graph_fixture()
    graph["x"][-1] = float("nan")
    graph["x"].requires_grad_()
    graph["node_mask"][-1] = False
    graph["label"] = torch.tensor(0)
    output = model(graph)
    loss = (
        weighted_cross_entropy(
            output["graph_verdict_logits"].unsqueeze(0), graph["label"].reshape(1)
        )
        + 0.01 * output["relation_consistency_loss"]
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(graph["x"].grad).all() and torch.count_nonzero(graph["x"].grad[-1]) == 0


def test_architecture_freeze_rejects_unregistered_concrete_dimensions_or_dropout():
    from protograph_fc.experiments.registry import build_registry
    from protograph_fc.experiments.orchestration import validate_registry

    original = build_registry()
    for key, value in [("hidden_dim", 128), ("dropout", 0.5)]:
        modified = copy.deepcopy(original)
        modified["configurations"][0]["graph"][key] = value
        with pytest.raises(ValueError, match="canonical"):
            validate_registry(modified)
        modified = copy.deepcopy(original)
        modified["runs"][0]["graph"][key] = value
        with pytest.raises(ValueError, match="canonical"):
            validate_registry(modified)


def test_v2_group_disjoint_export_preserves_architecture_namespace_and_phase01_group_contract(
    tmp_path,
):
    from pathlib import Path
    from protograph_fc.science.protocol import load_protocol
    from protograph_fc.science.datasets import (
        prepare_records,
        publish_manifests,
        load_manifest_bundle,
    )
    from protograph_fc.science.overlap import publish_overlap

    protocol = load_protocol("configs/common.yaml", "MR2-E")
    records = [
        {"split": split, "caption": "Distinct observed claim " + split, "label": 0}
        for split in ("train", "val", "test")
    ]
    splits, report = prepare_records(protocol, records, image_root=tmp_path, limit_per_split=1)
    source = publish_manifests(
        protocol,
        splits,
        report,
        artifact_root=tmp_path / "s",
        source_fingerprints={"synthetic": "groups-v2"},
    )
    bound, splits = load_manifest_bundle(source, permit_smoke=True)
    samples = sorted([s for rows in splits.values() for s in rows], key=lambda s: s.sample_id)
    rules = __import__("yaml").safe_load(Path("configs/common.yaml").read_text())["dataset"][
        "overlap"
    ]
    _, target = publish_overlap(
        bound,
        samples,
        rules,
        artifact_root=tmp_path / "g",
        embeddings=np.eye(3, dtype=np.float32),
        regroup=True,
    )
    grouped, assigned = load_manifest_bundle(target, permit_smoke=True)
    assert (
        grouped["protocol_id"] == "canonical-v2-semantic_group_disjoint"
        and "canonical-v2" in target.parts
    )
    assert grouped["architecture_fingerprint"] == bound["architecture_fingerprint"]
    assert (
        grouped["graph"]["schema_version"] == "evigraph-graph-v2"
        and grouped["independent_training_required"]
    )
    assert {s.sample_id for rows in assigned.values() for s in rows} == {
        s.sample_id for s in samples
    }
