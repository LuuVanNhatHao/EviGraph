from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
import torch
from torch import nn
from sklearn.metrics import classification_report

from protograph_fc.models.baselines import (
    FAMILIES,
    GATLayer,
    GCNLayer,
    MatchedHGTLayer,
    RGCNLayer,
    build_encoder,
    parameter_counts,
)
from protograph_fc.experiments.registry import FROZEN, SEEDS, accounting, build_registry
from protograph_fc.experiments.artifacts import (
    checkpoint_identity,
    finalize_result,
    seal_config,
    validate_config,
    validate_result,
)
from protograph_fc.experiments.attribution import deletion_sample, summarize_deletion
from protograph_fc.experiments.generalization import filtered_subsets, intervene, language_slices
from protograph_fc.experiments.orchestration import dry_run, validate_registry
from protograph_fc.experiments.reporting import aggregate_experiment, generate_tables
from protograph_fc.experiments.runtime import (
    checkpoint_payload,
    fit,
    fused_probabilities,
)
from protograph_fc.experiments.statistics import (
    classification_metrics,
    factorial,
    paired_bootstrap,
    paired_seed_difference,
    seed_summary,
    validate_predictions,
)
from protograph_fc.experiments.retrieval_evaluation import (
    agreement,
    blinded_annotation,
    retrieval_metrics,
    stratified_sample,
)
from protograph_fc.science.architecture import architecture_fingerprint, resolve_mechanisms
from protograph_fc.science.artifacts import write_jsonl
from protograph_fc.schemas import UnifiedSample


def sample(sid="claim", split="test", label=0, language="en"):
    return UnifiedSample.from_dataset_label(
        sample_id=sid,
        dataset="MR2-E",
        split=split,
        raw_label=label,
        claim_text="Water level report " + sid,
        claim_image_paths=[],
        language=language,
    )


def graph_fixture(width=8):
    return {
        "x": torch.randn(4, width),
        "node_type_ids": torch.tensor([0, 1, 1, 2]),
        "node_ids": ["c", "e1", "e2", "s"],
        "evidence_id_by_node": ["c", "a", "b", "s"],
        "node_mask": torch.tensor([True] * 4),
        "claim_mask": torch.tensor([True, False, False, False]),
        "evidence_mask": torch.tensor([False, True, True, False]),
        "source_mask": torch.tensor([False, False, False, True]),
        "edge_index_by_type": {
            "r0": torch.tensor([[0, 0, 1], [1, 2, 3]]),
            "r1": torch.tensor([[2, 1], [1, 2]]),
        },
        "edge_type_mapping": {"r0": 0, "r1": 1},
        "edge_weight_by_type": {"r0": torch.tensor([0.2, 0.8, 1.0]), "r1": torch.ones(2)},
        "retrieval_weight_mask_by_type": {
            "r0": torch.tensor([True, True, False]),
            "r1": torch.zeros(2, dtype=torch.bool),
        },
        "label": torch.tensor(0),
        "mechanisms": resolve_mechanisms(),
    }


@pytest.mark.parametrize("family", list(FAMILIES))
def test_independent_baseline_identity_forward_backward_and_finite_empty_boundaries(family):
    torch.manual_seed(13)
    model = build_encoder(
        family, input_dim=8, hidden_dim=8, num_labels=3, num_heads=2, num_layers=3, dropout=0
    )
    assert type(model) is FAMILIES[family]
    if family != "evigraph_semantic_v2":
        assert not isinstance(model, FAMILIES["evigraph_semantic_v2"])
    graph = graph_fixture()
    output = model(graph)
    assert output["graph_embedding"].shape == (32,) and output["graph_verdict_logits"].shape == (3,)
    assert output["evidence_ids"] == ["a", "b"]
    assert torch.allclose(output["evidence_pooling_weights"].sum(), torch.tensor(1.0))
    (
        output["graph_verdict_logits"].square().mean() + 0.01 * output["relation_consistency_loss"]
    ).backward()
    assert any(p.grad is not None for p in model.input_proj.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    graph["evidence_mask"][:] = False
    graph["source_mask"][:] = False
    graph["edge_index_by_type"] = {}
    output = model(graph)
    assert (
        torch.isfinite(output["graph_embedding"]).all()
        and len(output["evidence_pooling_weights"]) == 0
    )


def test_gcn_directed_multigraph_matches_independent_matrix_normalization():
    layer = GCNLayer(2).double()
    with torch.no_grad():
        layer.linear.weight.copy_(torch.eye(2))
        layer.linear.bias.zero_()
    h = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
    graph = {
        "edge_index_by_type": {"r": torch.tensor([[0, 0, 1], [1, 1, 2]])},
        "edge_type_mapping": {"r": 0},
    }
    adjacency = np.eye(3)
    adjacency[1, 0] = 2
    adjacency[2, 1] = 1
    inv = np.diag(1 / np.sqrt(adjacency.sum(1)))
    expected = inv @ adjacency @ inv @ h.numpy()
    assert np.allclose(
        layer(h, graph, torch.ones(3, dtype=torch.bool)).detach().numpy(), expected, atol=1e-12
    )


def test_gat_additive_attention_matches_independent_numpy_reference():
    layer = GATLayer(2, heads=2).double()
    with torch.no_grad():
        layer.linear.weight.copy_(torch.eye(2))
        layer.a_src.fill_(0.3)
        layer.a_dst.fill_(0.7)
    h = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    graph = {
        "edge_index_by_type": {"r": torch.tensor([[0, 1], [1, 0]])},
        "edge_type_mapping": {"r": 0},
    }
    expected = []
    for dst in range(2):
        scores = 0.3 * h.numpy() + 0.7 * h.numpy()[dst]
        alpha = np.exp(scores - scores.max(0))
        alpha /= alpha.sum(0)
        expected.append((alpha * h.numpy()).sum(0))
    assert np.allclose(
        layer(h, graph, torch.ones(2, dtype=torch.bool)).detach().numpy(), expected, atol=1e-12
    )


def test_rgcn_relation_specific_matrices_and_per_relation_degrees_match_reference():
    layer = RGCNLayer(2, relations=2).double()
    with torch.no_grad():
        layer.self_linear.weight.copy_(torch.eye(2))
        layer.self_linear.bias.zero_()
        layer.weight[0].copy_(2 * torch.eye(2))
        layer.weight[1].copy_(3 * torch.eye(2))
    h = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
    graph = {
        "edge_index_by_type": {"a": torch.tensor([[0, 1], [2, 2]]), "b": torch.tensor([[0], [2]])},
        "edge_type_mapping": {"a": 0, "b": 1},
    }
    expected = h.numpy().copy()
    expected[2] += (2 * h[0].numpy() + 2 * h[1].numpy()) / 2 + 3 * h[0].numpy()
    assert np.allclose(
        layer(h, graph, torch.ones(3, dtype=torch.bool)).detach().numpy(), expected, atol=1e-12
    )


def test_matched_hgt_type_matrices_prior_cross_relation_softmax_and_readout_reference():
    torch.manual_seed(44)
    layer = MatchedHGTLayer(4, heads=2, types=2, relations=2, dropout=0).double()
    h = torch.randn(3, 4, dtype=torch.float64)
    graph = {
        "edge_index_by_type": {"a": torch.tensor([[0], [2]]), "b": torch.tensor([[1], [2]])},
        "edge_weight_by_type": {"a": torch.tensor([0.2]), "b": torch.tensor([0.8])},
        "edge_type_mapping": {"a": 0, "b": 1},
        "node_type_ids": torch.tensor([0, 1, 0]),
    }

    def affine(module, x):
        return x @ module.weight.detach().numpy().T + module.bias.detach().numpy()

    raw, typ = h.numpy(), graph["node_type_ids"].numpy()
    q = np.stack([affine(layer.q[t], x) for x, t in zip(raw, typ)]).reshape(3, 2, 2)
    k = np.stack([affine(layer.k[t], x) for x, t in zip(raw, typ)]).reshape(3, 2, 2)
    v = np.stack([affine(layer.v[t], x) for x, t in zip(raw, typ)]).reshape(3, 2, 2)
    scores, values = [], []
    for src, rel in [(0, 0), (1, 1)]:
        key = np.einsum("hd,hdf->hf", k[src], layer.att[rel].detach().numpy())
        scores.append(
            (q[2] * key).sum(-1) * layer.prior[typ[src], rel, typ[2]].detach().numpy() / np.sqrt(2)
        )
        values.append(np.einsum("hd,hdf->hf", v[src], layer.msg[rel].detach().numpy()))
    scores = np.array(scores)
    alpha = np.exp(scores - scores.max(0))
    alpha /= alpha.sum(0)
    aggregate = np.zeros((3, 4))
    aggregate[2] = (
        (alpha[:, :, None] * np.array(values) * np.array([0.2, 0.8])[:, None, None])
        .sum(0)
        .reshape(4)
    )
    expected = []
    for index, kind in enumerate(typ):
        z = aggregate[index]
        gelu = 0.5 * z * (1 + np.vectorize(math.erf)(z / np.sqrt(2)))
        gate = 1 / (1 + np.exp(-float(layer.skip[kind].detach())))
        x = gate * affine(layer.a[kind], gelu) + (1 - gate) * raw[index]
        norm = layer.norm[kind]
        x = (x - x.mean()) / np.sqrt(
            x.var() + norm.eps
        ) * norm.weight.detach().numpy() + norm.bias.detach().numpy()
        expected.append(x)
    assert np.allclose(
        layer(h, graph, torch.ones(3, dtype=torch.bool)).detach().numpy(), expected, atol=1e-8
    )
    assert not np.allclose(
        alpha, np.ones_like(alpha)
    )  # cross-relation competition, unlike singleton relation buckets


def test_relation_key_offset_cancellation_has_independent_numpy_reference_without_architecture_change():
    rng = np.random.default_rng(123)
    q, keys, relation = rng.normal(size=4), rng.normal(size=(5, 4)), rng.normal(size=4)

    def softmax(values):
        values = np.exp(values - values.max())
        return values / values.sum()

    assert np.allclose(softmax(keys @ q / 2), softmax((keys + relation) @ q / 2), atol=1e-14)
    assert architecture_fingerprint() == FROZEN


def test_no_graph_pooling_matches_canonical_readout_without_changing_pooling_factor():
    torch.manual_seed(13)
    kwargs = dict(input_dim=8, hidden_dim=384, num_labels=3, num_heads=4, num_layers=0, dropout=0)
    base, pool = (
        build_encoder("evigraph_semantic_v2", **kwargs),
        build_encoder("pooling_matched_v3", **kwargs),
    )
    for name in ("input_proj", "node_type_embedding", "claim_attention", "graph_classifier"):
        getattr(pool, name).load_state_dict(getattr(base, name).state_dict())
    graph = graph_fixture()
    a, b = base(graph), pool(graph)
    assert len(pool.layers) == 0 and pool.mechanisms["claim_aware_pooling"]
    assert a["graph_embedding"].shape == (1536,) and torch.allclose(
        a["graph_embedding"], b["graph_embedding"]
    )
    assert torch.allclose(a["graph_verdict_logits"], b["graph_verdict_logits"])
    with pytest.raises(ValueError):
        build_encoder("hgt", **kwargs)


def test_registry_complete_seed_expansion_job_accounting_and_no_incompatible_alias():
    registry = build_registry()
    validate_registry(registry)
    budget = accounting(registry)
    assert budget["base_configurations"] == 27 and budget["planned_configuration_seed_runs"] == 135
    assert (
        budget["physical_fits_unblocked"] == 225
        and budget["physical_fits_including_blocked"] == 240
    )
    assert (
        budget["planned_trainable_graph_fits"] == 105
        and budget["planned_trainable_verifier_fits"] == 120
    )
    assert (
        budget["blocked_configuration_seed_runs"] == 15
        and budget["actual_training_jobs_executed"] == 0
    )
    assert budget["planned_jobs_by_kind"]["shared_preprocessing"] == 23
    for config in registry["configurations"]:
        assert config["seeds"] == list(SEEDS)
        if config["benchmark"] == "M4FC":
            assert config["task"] == "verdict_prediction"
        if config["benchmark"] == "MCFEND":
            assert config["task"] == "binary_misinformation_verification"
    assert registry["aliases"]["B04"]["reuse"] == "A06" and "B04" not in {
        c["experiment_id"] for c in registry["configurations"]
    }
    for run in registry["runs"]:
        if run["experiment_id"] in {"D01", "D02", "D03"}:
            assert run["graph_checkpoint_dependency"] is None
        if run["experiment_id"].startswith("G"):
            assert run["status"] == "BLOCKED"
            assert (
                run["architecture_fingerprint"] is None
                and run["physical_training_cost_verified"] is False
            )


def test_dry_run_resolves_dependencies_without_models_or_launches_and_rejects_cycles(tmp_path):
    registry = build_registry()
    report = dry_run(registry, tmp_path, selected=["A05_seed13:finalize"])
    assert report["model_loads"] == report["launches"] == report["downloads"] == 0
    assert len(report["jobs"]) == 7
    assert "A05_seed13:features" in {j["id"] for j in report["jobs"]}
    registry["jobs"][0]["dependencies"] = [registry["jobs"][0]["id"]]
    with pytest.raises(ValueError, match="cyclic"):
        validate_registry(registry)


def config_fixture(eid="A06", seed=13):
    run = next(r for r in build_registry()["runs"] if r["run_id"] == f"{eid}_seed{seed}")
    return seal_config(
        run,
        {
            "dataset_fingerprint": "fixture_data",
            "retrieval_fingerprint": "fixture_retrieval",
            "protocol_fingerprint": "fixture_protocol",
            "data_scope": "smoke",
            "source_manifest_hashes": {},
            "resource_paths": {},
        },
    )


def test_config_freeze_and_exact_checkpoint_substitution_rejection(tmp_path):
    config = config_fixture()
    validate_config(config)
    bad = copy.deepcopy(config)
    bad["budget"]["verifier_epochs"] += 1
    with pytest.raises(ValueError, match="changed"):
        validate_config(bad)
    model = nn.Linear(2, 2)
    path = tmp_path / "graph.pt"
    torch.save(checkpoint_payload(model, config, "graph", epoch=1, score=0.1), path)
    original = checkpoint_identity(path, config, stage="graph")
    verifier = tmp_path / "verifier.pt"
    torch.save(
        checkpoint_payload(
            model, config, "verifier", epoch=1, score=0.1, graph_dependency=original
        ),
        verifier,
    )
    checkpoint_identity(verifier, config, stage="verifier", graph_dependency=original)
    with torch.no_grad():
        model.weight.add_(1)
    torch.save(checkpoint_payload(model, config, "graph", epoch=1, score=0.1), path)
    changed = checkpoint_identity(path, config, stage="graph")
    with pytest.raises(ValueError, match="dependency"):
        checkpoint_identity(verifier, config, stage="verifier", graph_dependency=changed)


def prediction_fixture(correct=True):
    return [
        {
            "sample_id": f"s{i}",
            "label_id": i,
            "probabilities": [
                0.8 if c == (i if correct else (i + 1) % 3) else 0.1 for c in range(3)
            ],
            "predicted_label_id": i if correct else (i + 1) % 3,
        }
        for i in range(3)
    ]


def test_metrics_use_sklearn_classification_report_and_require_valid_ids_argmax():
    rows = prediction_fixture()
    report = classification_metrics(rows, 3)
    assert report["classification_report"] == classification_report(
        [0, 1, 2], [0, 1, 2], labels=[0, 1, 2], output_dict=True, zero_division=0
    )
    assert (
        report["macro_f1"] == report["accuracy"] == 1
        and report["confusion_matrix"] == np.eye(3, dtype=int).tolist()
    )
    with pytest.raises(ValueError, match="IDs"):
        validate_predictions(rows + rows[:1], classes=3)
    rows[0]["predicted_label_id"] = 2
    with pytest.raises(ValueError, match="argmax"):
        validate_predictions(rows, classes=3)


def test_five_seed_mean_sample_std_paired_effects_and_failed_seed_rejection():
    values = dict(zip(SEEDS, [1.0, 2.0, 3.0, 4.0, 5.0]))
    summary = seed_summary(values)
    assert summary["mean"] == 3 and np.isclose(summary["sample_std"], np.sqrt(2.5))
    paired = paired_seed_difference(values, {s: v - 0.2 for s, v in values.items()})
    assert np.isclose(paired["mean"], 0.2)
    with pytest.raises(ValueError, match="seed"):
        seed_summary({13: 1})


def test_factorial_conditional_marginal_and_interaction_are_not_conflated():
    cells = {
        k: dict.fromkeys(SEEDS, v) for k, v in [("11", 0.8), ("10", 0.6), ("01", 0.5), ("00", 0.4)]
    }
    effects = factorial(cells)
    assert np.isclose(effects["weighting_at_pooling_on"]["mean"], 0.3)
    assert np.isclose(effects["pooling_at_weighting_on"]["mean"], 0.2)
    assert np.isclose(effects["interaction"]["mean"], 0.1)
    assert np.isclose(effects["weighting_marginal"]["mean"], 0.25)
    assert np.isclose(effects["pooling_marginal"]["mean"], 0.15)


def test_paired_instance_group_bootstrap_keeps_seeds_and_models_paired():
    left, right = (
        {s: prediction_fixture(correct=correct) for s in SEEDS} for correct in (True, False)
    )
    result = paired_bootstrap(
        left, right, classes=3, repetitions=20, groups={"s0": "g0", "s1": "g0", "s2": "g1"}
    )
    assert (
        result["estimate"] == 1 and result["n_instances"] == 3 and result["n_resampling_units"] == 2
    )
    assert result == paired_bootstrap(
        left, right, classes=3, repetitions=20, groups={"s0": "g0", "s1": "g0", "s2": "g1"}
    )
    right[13][0]["sample_id"] = "mispaired"
    with pytest.raises(ValueError, match="IDs"):
        paired_bootstrap(left, right, classes=3, repetitions=2)


def test_deletion_rebuilds_without_replacement_keeps_original_class_and_averages_random_instances():
    hits = [{"atom_id": str(i), "text": "e" + str(i), "score_fused": i / 10} for i in range(4)]
    seen = []

    def predict(s, retained):
        assert not s.evidence
        ids = [h["atom_id"] for h in retained]
        assert set(ids).issubset({"0", "1", "2", "3"})
        seen.append(ids)
        p = 0.2 + 0.15 * len(ids)
        return {
            "probabilities": [p, 1 - p],
            "evidence_ids": ids,
            "beta": [1 / len(ids)] * len(ids) if ids else [],
        }

    result = deletion_sample(sample(), hits, predict, random_permutations=5)
    for strategy in result["rankings"].values():
        assert np.isclose(strategy["metrics"]["top1_drop"], 0.15)
        assert np.isclose(strategy["metrics"]["top3_drop"], 0.45)
        assert np.isclose(strategy["metrics"]["normalized_deletion_auc"], 0.5)
        assert strategy["metrics"]["flip3"] == 1
    assert [] in seen and result["rankings"]["beta"]["curves"][0]["order"] == ["0", "1", "2", "3"]
    assert len(hits) == 4 and result["original_predicted_class"] == 0
    summary = summarize_deletion([result], repetitions=10)
    assert summary["strategies"]["random"]["top1_drop"]["n"] == 1
    assert summary["n_original_instances"] == 1
    bad = copy.deepcopy(result)
    with pytest.raises(ValueError, match="independent"):
        summarize_deletion([result, bad])


def test_deletion_empty_short_sets_and_beta_misalignment_are_explicit():
    def predict(s, hits):
        return {
            "probabilities": [0.7, 0.3],
            "evidence_ids": [h["atom_id"] for h in hits],
            "beta": [1.0] if hits else [],
        }

    assert deletion_sample(sample(), [], predict)["status"] == "UNAVAILABLE_EMPTY_EVIDENCE"
    result = deletion_sample(sample(), [{"atom_id": "x"}], predict)
    assert result["rankings"]["beta"]["metrics"]["top3_drop"] == 0

    def wrong(s, hits):
        return {"probabilities": [0.7, 0.3], "evidence_ids": ["wrong"], "beta": [1.0]}

    with pytest.raises(ValueError, match="Beta"):
        deletion_sample(sample(), [{"atom_id": "x"}], wrong)


def test_annotation_is_stratified_blinded_blank_and_pending_without_human_labels():
    samples = [sample(str(i), label=i % 3, language="en" if i % 2 else "zh") for i in range(12)]
    selected = stratified_sample(samples, size=6)
    assert len({(s.language, s.label_id) for s in selected}) == 6
    retrieval = {
        channel: {s.sample_id: [{"atom_id": "e", "text": "Observed evidence"}] for s in samples}
        for channel in ("bm25", "bge_m3", "clip", "hybrid")
    }
    annotation = blinded_annotation(samples, retrieval, size=6)
    assert annotation == blinded_annotation(samples, retrieval, size=6)
    for row in annotation["public_items"]:
        assert row["semantic_relevance"] is None and row["stance"] is None
        assert "channel" not in row and "label_id" not in row and "rank" not in row
    assert (
        retrieval_metrics(
            annotation["private_key"], [], selected_sample_ids=annotation["selected_sample_ids"]
        )["status"]
        == "PENDING_HUMAN_ANNOTATION"
    )


def test_independent_annotator_agreement_and_retrieval_metrics_known_reference():
    def label(aid, relevance):
        return {
            "annotation_id": aid,
            "annotator_id": "a",
            "human_annotation": True,
            "semantic_relevance": relevance,
            "verification_utility": relevance,
            "stance": "supporting" if relevance else "insufficient",
            "near_duplicate": False,
        }

    first = [label("a", True), label("b", False)]
    second = [{**r, "annotator_id": "b"} for r in first]
    assert agreement(first, second)["fields"]["semantic_relevance"]["cohen_kappa"] == 1
    private = [
        {"annotation_id": "a", "sample_id": "s", "atom_id": "e1", "channel": "bm25", "rank": 1},
        {"annotation_id": "b", "sample_id": "s", "atom_id": "e2", "channel": "bm25", "rank": 2},
    ]
    metrics = retrieval_metrics(private, first, selected_sample_ids=["s"])["channels"]["bm25"]
    assert metrics["precision_at_24"] == 1 / 24 and metrics["evidence_coverage_at_24"] == 1
    assert metrics["verification_useful_rate"] == metrics["irrelevant_rate"] == 0.5
    with pytest.raises(ValueError, match="Independent"):
        agreement(first, first)


def test_filtered_tests_use_criterion_components_event_definition_and_coverage():
    samples = [sample("train", split="train"), sample("test"), sample("independent")]
    for s in samples:
        s.metadata["scientific_contract"] = {"event_id": "ev_" + s.sample_id}
    audit = {
        "samples": 3,
        "semantic_status": "EXECUTED",
        "edges": [{"left": "train", "right": "test", "signal": "exact_image_sha256"}],
    }
    output = filtered_subsets(samples, audit, threshold_provenance={"selection_partition": "val"})
    assert output["image_deduplicated"]["retained_ids"] == ["independent"]
    assert output["semantic_deduplicated"]["remaining_count"] == 2
    assert (
        output["event_disjoint"]["status"] == "BLOCKED"
        and output["combined_overlap_excluded"]["status"] == "BLOCKED"
    )
    output = filtered_subsets(
        samples,
        audit,
        threshold_provenance={"selection_partition": "train"},
        event_definition={"justification": "independently annotated event IDs"},
    )
    assert output["combined_overlap_excluded"]["coverage"] == 0.5


def test_integrity_interventions_preserve_originals_and_disclose_missing_event_coverage():
    s = sample()
    hits = [
        {
            "atom_id": "a",
            "text": s.claim_text,
            "source_id": "https://a.org/x",
            "url": "https://a.org/x",
        },
        {
            "atom_id": "b",
            "text": "Different text",
            "source_id": "https://b.org/y",
            "url": "https://b.org/y",
        },
    ]
    _, filtered = intervene(s, hits, "duplicate_filtered")
    assert len(filtered) == 1 and len(hits) == 2
    _, masked = intervene(s, hits, "source_identity_masked")
    assert (
        all("masked.invalid" in h["url"] for h in masked)
        and hits[0]["source_id"] == "https://a.org/x"
    )
    assert len({h["source_id"] for h in masked}) == 2
    with pytest.raises(ValueError, match="BLOCKED"):
        intervene(s, hits, "same_event_excluded")


def make_result(directory, eid="A06", seed=13, *, subset=False):
    config = config_fixture(eid, seed)
    if subset:
        config = seal_config(config, {"data_scope": "subset"})
    directory.mkdir(parents=True)
    model = nn.Linear(1, 1)
    (directory / "graph").mkdir()
    (directory / "verifier").mkdir()
    torch.save(
        checkpoint_payload(model, config, "graph", epoch=1, score=1), directory / "graph/best.pt"
    )
    graph = checkpoint_identity(directory / "graph/best.pt", config, stage="graph")
    torch.save(
        checkpoint_payload(model, config, "verifier", epoch=1, score=1, graph_dependency=graph),
        directory / "verifier/best.pt",
    )
    rows = prediction_fixture()
    for name in (
        "system_predictions.jsonl",
        "graph_predictions.jsonl",
        "verifier_predictions.jsonl",
    ):
        write_jsonl(directory / name, rows)
    return finalize_result(
        directory,
        config,
        expected_ids=["s0", "s1", "s2"],
        graph_dependency=graph,
        fixture=not subset,
    )


def test_results_recompute_metrics_reject_fixtures_in_canonical_and_detect_tampering(tmp_path):
    path = tmp_path / "fixture_result"
    make_result(path)
    assert validate_result(path, allow_fixture=True)["metrics"]["full_system"]["macro_f1"] == 1
    with pytest.raises(ValueError, match="Fixture"):
        validate_result(path)
    with (path / "system_predictions.jsonl").open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(ValueError, match="tampered"):
        validate_result(path, allow_fixture=True)


def test_subset_results_cannot_certify_complete_benchmark_tables(tmp_path):
    path = tmp_path / "subset"
    result = make_result(path, subset=True)
    assert result["category"] == "debug_subset"
    assert validate_result(path, allow_subset=True) == result
    with pytest.raises(ValueError, match="canonical"):
        validate_result(path)


def test_table_exports_all_formats_from_validated_fixture_artifacts_and_keeps_missing_failed_seeds(
    tmp_path,
):
    registry = build_registry()
    for seed in SEEDS:
        make_result(tmp_path / "runs" / f"A06_seed{seed}", seed=seed)
    registry["runs"][
        next(i for i, r in enumerate(registry["runs"]) if r["run_id"] == "A01_seed13")
    ]["status"] = "FAILED"
    output = tmp_path / "fixture_tables"
    report = generate_tables(registry, tmp_path, output, allow_fixture=True)
    assert report["validated_completed_runs"] == 5
    assert all(
        (output / f"T{i}.{ext}").is_file() for i in range(1, 12) for ext in ("csv", "json", "tex")
    )
    table = json.loads((output / "T4.json").read_text())
    full = next(
        r
        for r in table["rows"]
        if r["experiment"] == "A06" and r["level"] == "full_system" and r["metric"] == "macro_f1"
    )
    assert full["status"] == "COMPLETED" and full["mean"] == 1
    assert next(r for r in table["rows"] if r["experiment"] == "A01")["status"] == "FAILED"
    pending = json.loads((output / "T7.json").read_text())
    assert pending["rows"][0]["status"] == "PENDING"
    results = [
        validate_result(tmp_path / "runs" / f"A06_seed{s}", allow_fixture=True) for s in SEEDS
    ]
    with pytest.raises(ValueError, match="seed"):
        aggregate_experiment({"experiment_id": "A06"}, results[:-1], level="full_system")
    different = copy.deepcopy(results)
    different[0]["graph_dependency"]["runtime_fingerprint"] = "different-graph-precision"
    with pytest.raises(ValueError, match="runtime"):
        aggregate_experiment({"experiment_id": "A06"}, different, level="full_system")
    results[0]["runtime_fingerprint"] = "different-resolved-precision"
    with pytest.raises(ValueError, match="runtime"):
        aggregate_experiment({"experiment_id": "A06"}, results, level="full_system")


def test_synthetic_fit_accumulation_weights_unequal_microbatches_and_never_receives_test():
    def execute(batch_size, accumulation):
        torch.manual_seed(13)
        model = nn.Linear(1, 1, bias=False)
        seen = []
        rows = [torch.tensor([[float(i)]]) for i in (1, 2, 3)]

        def loss(chunk):
            return model(torch.cat(chunk)).square().mean()

        def evaluate(chunk):
            seen.extend(chunk)
            return {"macro_f1": 0.5}

        fit(
            model,
            rows,
            ["validation_only"],
            loss_fn=loss,
            predict_fn=evaluate,
            epochs=1,
            batch_size=batch_size,
            accumulation=accumulation,
            patience=2,
            lr=0.01,
            weight_decay=0,
            gradient_clip=100,
            seed=13,
            checkpoint_fn=lambda epoch, score: None,
        )
        assert seen == ["validation_only"]
        return model.weight.detach()

    assert torch.allclose(execute(2, 2), execute(3, 1), atol=1e-7)


def test_canonical_policy_graph_free_independence_and_local_training_guard():
    config = config_fixture("D01")
    assert config["graph_checkpoint_dependency"] is None
    assert fused_probabilities(config, [0.2, 0.3, 0.5], None) == [0.2, 0.3, 0.5]
    from protograph_fc.runtime import resolve_runtime

    assert resolve_runtime({"device": "cpu"}).device == "cpu"


def test_language_slices_keep_instance_identity_without_claiming_unaligned_improvement():
    rows = prediction_fixture()
    samples = [sample("s" + str(i), label=i, language="en" if i else "zh") for i in range(3)]
    slices = language_slices(samples, rows, 3)
    assert slices["zh"]["sample_ids"] == ["s0"] and slices["en"]["sample_ids"] == ["s1", "s2"]


def fixture_system(classes=3):
    from types import SimpleNamespace
    from protograph_fc.models.verifier import EncoderFusionCollator, FusionEncoderVerifier
    from protograph_fc.models.encoders import AtomEncoder
    from protograph_fc.science.protocol import load_protocol
    from protograph_fc.experiments.runtime import RebuildingSystem

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8)
            self.embedding = nn.Embedding(32, 8)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(projection_dim=8, hidden_size=8)
            self.linear = nn.Linear(3, 8)

        def forward(self, pixel_values):
            return SimpleNamespace(image_embeds=self.linear(pixel_values.mean((-1, -2))))

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            tokens = [[ord(char) % 32 for char in text[: kwargs["max_length"]]] for text in texts]
            width = max(map(len, tokens))
            values = torch.tensor([row + [0] * (width - len(row)) for row in tokens])
            return {
                "input_ids": values,
                "attention_mask": torch.tensor(
                    [[1] * len(row) + [0] * (width - len(row)) for row in tokens]
                ),
            }

    config = config_fixture("F03" if classes == 2 else "A06")
    protocol = load_protocol("configs/common.yaml", "M4FC" if classes == 2 else "MR2-Bi")
    graph = build_encoder(
        "evigraph_semantic_v2",
        input_dim=1040,
        hidden_dim=384,
        num_layers=3,
        num_heads=4,
        num_labels=classes,
        dropout=0.25,
    ).eval()
    verifier = FusionEncoderVerifier(
        graph_feature_dim=1536 + classes,
        fusion_hidden_dim=512,
        num_labels=classes,
        text_encoder=Text(),
        vision_encoder=Vision(),
        dropout=0.2,
    ).eval()
    collator = EncoderFusionCollator(
        Tokenizer(),
        None,
        max_length=512,
        graph_feature_dim=1536 + classes,
        max_images_per_sample=0,
        strict_graph_features=True,
    )
    return RebuildingSystem(
        config,
        protocol,
        graph,
        verifier,
        collator,
        AtomEncoder(backend="hashing", dimension=1024),
        device="cpu",
    )


def test_actual_rebuilding_system_removes_source_nodes_text_and_features_and_preserves_fusion():
    torch.manual_seed(13)
    system = fixture_system()
    hits = [
        {
            "atom_id": "a",
            "text": "MARKER_A unique",
            "source_id": "https://a.org/x",
            "score_fused": 0.2,
            "retrieval_mode": "dense",
        },
        {
            "atom_id": "b",
            "text": "MARKER_B unique",
            "source_id": "https://b.org/y",
            "score_fused": 0.8,
            "retrieval_mode": "dense",
        },
    ]
    original, deleted = system(sample(), hits), system(sample(), hits[:1])
    assert set(original["evidence_ids"]) == {"a", "b"} and deleted["evidence_ids"] == ["a"]
    assert "MARKER_B" in original["verifier_text"] and "MARKER_B" not in deleted["verifier_text"]
    assert (
        original["graph_summary"]["node_counts"]["source"] == 2
        and deleted["graph_summary"]["node_counts"]["source"] == 1
    )
    assert original["rebuilt_graph_evidence_ids"] == ["a", "b"] and deleted[
        "rebuilt_graph_evidence_ids"
    ] == ["a"]
    assert np.allclose(
        original["probabilities"],
        0.3 * np.array(original["graph_probabilities"])
        + 0.7 * np.array(original["verifier_probabilities"]),
    )
    assert system(sample(), [])["graph_summary"]["node_counts"].get("source", 0) == 0
    metadata = system(sample(), hits, metadata_only=True)
    assert (
        "MARKER_A" not in metadata["verifier_text"]
        and sample().claim_text not in metadata["verifier_text"]
    )
    renamed, permuted = intervene(sample(), hits, "identifier_permutation")
    assert np.allclose(
        original["probabilities"], system(renamed, permuted)["probabilities"], atol=1e-6
    )


def test_real_baseline_parameter_counts_are_recordable_without_allocating_large_weights():
    counts = {}
    with torch.device("meta"):
        for family in FAMILIES:
            model = build_encoder(
                family,
                input_dim=1040,
                hidden_dim=384,
                num_layers=3,
                num_heads=4,
                num_labels=3,
                dropout=0.25,
            )
            counts[family] = parameter_counts(model)
    assert len({row["total"] for row in counts.values()}) == 6
    assert counts["pooling_matched_v3"]["total"] < counts["gcn_v3"]["total"]
    assert counts["matched_hgt_v3"]["total"] > counts["evigraph_semantic_v2"]["total"]


def test_resource_binding_checks_train_only_index_and_independent_prepare_fingerprints(
    tmp_path, monkeypatch, capsys
):
    from protograph_fc.science.protocol import load_protocol
    from protograph_fc.science.datasets import (
        publish_manifests,
        load_manifest_bundle,
        validate_manifests,
    )
    from protograph_fc.science.retrieval import build_index
    from protograph_fc.science.retrieval import retrieve_bundle
    from protograph_fc.schemas import EvidenceAtom
    from protograph_fc.models.encoders import HashingTextEncoder
    from protograph_fc.models.encoders import AtomEncoder
    from protograph_fc.experiments.artifacts import validate_resources
    from protograph_fc.experiments.orchestration import bind_registry
    from protograph_fc.experiments.runtime import prepare_data, load_data
    from protograph_fc.experiments import runtime
    from protograph_fc.config import training_budget
    from protograph_fc.runtime import Runtime, use_runtime

    protocol = load_protocol("configs/common.yaml", "MR2-E")
    splits = {}
    for split in ("train", "val", "test"):
        s = sample(split, split=split)
        s.metadata["scientific_contract"] = {
            "task": "rumor_verification",
            "feature_schema": "evigraph-predictive-v1",
            "source_split": split,
            "original_sample_id": split,
            "fact_check_document": None,
        }
        s.evidence = [
            EvidenceAtom(
                atom_id=split + "-doc",
                dataset="MR2-E",
                sample_id=s.sample_id,
                split=split,
                modality="text",
                source_type="retrieved",
                text="Observed water details " + split,
                source_id="https://example.org/" + split,
                metadata={"evidence_origin": "training_associated_document"},
            )
        ]
        s = UnifiedSample.model_validate(s.model_dump(mode="json"))
        splits[split] = [s]
    manifest = publish_manifests(
        protocol,
        splits,
        {"coverage_scope": "smoke", "counts": validate_manifests(splits, protocol)},
        artifact_root=tmp_path / "m",
        source_fingerprints={"synthetic": "phase03"},
    )
    protocol, splits = load_manifest_bundle(manifest, permit_smoke=True)
    index = build_index(
        [s for rows in splits.values() for s in rows],
        protocol,
        artifact_root=tmp_path / "i",
        encoder=HashingTextEncoder(32),
        permit_smoke=True,
    )
    retrieval = retrieve_bundle(
        manifest,
        index,
        artifact_root=tmp_path / "r",
        encoder=HashingTextEncoder(32),
        permit_smoke=True,
    )
    entry = dict(manifests=str(manifest), indexes=str(index), retrieval=str(retrieval))
    _, _, binding = validate_resources(
        entry, benchmark="MR2-E", split_protocol="source_partitions", permit_fixture=True
    )
    bound = bind_registry(
        build_registry(
            mr2_split_protocol="source_partitions",
            budget={
                **training_budget(),
                "graph_epochs": 1,
                "graph_batch_size": 2,
                "verifier_epochs": 1,
                "verifier_batch_size": 1,
                "verifier_accumulation": 1,
            },
        ),
        {"MR2-E/source_partitions": entry},
        experiments=["F01"],
        permit_fixture=True,
    )
    config = next(r for r in bound["runs"] if r["run_id"] == "F01_seed13")
    assert config["dataset_fingerprint"] == binding["dataset_fingerprint"]
    prepare_data(
        tmp_path / "runtime",
        config,
        entry,
        encoder=AtomEncoder(backend="hashing", dimension=1024),
        permit_fixture=True,
    )
    data, _, identity = load_data(tmp_path / "runtime", config)
    assert data["test"][0]["tensor"]["x"].shape[1] == 1040 and len(identity) == 64
    assert all(h["split"] == "train" for h in data["test"][0]["hits"])
    assert all(h["atom_id"] != "test-doc" for h in data["test"][0]["hits"])

    # Lightweight encoders exercise CPU optimization, lineage, and publication
    # without downloading pretrained weights. Outputs are test fixtures.

    def components(*args):
        template = fixture_system()
        return template.verifier, template.collator

    monkeypatch.setattr(runtime, "verifier_components", components)
    root = tmp_path / "runtime"
    directory = root / "runs" / config["run_id"]
    with use_runtime(Runtime("cpu", "fp32", progress=True)):
        graph_identity = runtime.train_graph(root, config)
        runtime.export_features(root, config)
        verifier_identity = runtime.train_verifier(root, config)
        assert runtime.infer(root, config) == graph_identity
        result = finalize_result(
            directory,
            config,
            expected_ids=["test"],
            graph_dependency=graph_identity,
            fixture=True,
        )
        assert result["category"] == "synthetic_fixture"
        assert result["metrics"]["full_system"]["n"] == 1
        assert result["runtime_fingerprint"] == verifier_identity["runtime_fingerprint"]
        from protograph_fc.experiments.paper import export_paper_tables

        context = {
            "benchmark": "MR2-E",
            "registry": bound,
            "root": root,
            "catalog": {"MR2-E/source_partitions": entry},
            "allow_fixture": True,
        }
        paper = export_paper_tables([context], tmp_path / "fixture_paper")
        primary = json.loads((paper / "paper_tables.json").read_text(encoding="utf-8"))
        assert primary["category"] == "synthetic_fixture"
        assert primary["tables"]["Table1"][0]["train"] == 1
        assert primary["tables"]["TableA3"][0]["total_documents"] == 1
        assert any(
            r["run_id"] == "F01_seed13" and r["status"] == "VALIDATED"
            for r in primary["tables"]["Table2"]
        )
        assert not primary["invalid_results"]
        assert all(
            r["result_category"] == "synthetic_fixture" and not r["publication_eligible"]
            for r in primary["tables"]["Table2"]
            if r["status"] == "VALIDATED"
        )
        assert export_paper_tables([context], tmp_path / "fixture_paper") == paper
        before = {p: p.read_bytes() for p in (root / "recovery").rglob("events.jsonl")}

        def redundant_training(*args, **kwargs):
            raise AssertionError("Completed stages must not train again")

        monkeypatch.setattr(runtime, "graph_model", redundant_training)
        monkeypatch.setattr(runtime, "verifier_components", redundant_training)
        assert runtime.train_graph(root, config) == graph_identity
        assert runtime.train_verifier(root, config) == verifier_identity
        assert all(p.read_bytes() == content for p, content in before.items())
        validate_result(directory, allow_fixture=True)
    output = capsys.readouterr()
    assert output.out.count("precision") == 2
    assert all(
        name in output.out for name in ("supported", "refuted", "not_enough_evidence", "support")
    )
    assert "Epoch" in output.err
    # A distinct protocol cannot point at the original training index.
    with pytest.raises(ValueError, match="split"):
        validate_resources(
            entry, benchmark="MR2-E", split_protocol="semantic_group_disjoint", permit_fixture=True
        )


def test_multiseed_attribution_keeps_repeated_instances_paired_and_rejects_curve_tampering():
    from protograph_fc.experiments.attribution import multiseed_deletion

    def predict(s, hits):
        p = 0.3 + 0.2 * len(hits)
        return {
            "probabilities": [p, 1 - p],
            "evidence_ids": [h["atom_id"] for h in hits],
            "beta": [1 / len(hits)] * len(hits) if hits else [],
        }

    row = deletion_sample(
        sample(), [{"atom_id": "a"}, {"atom_id": "b"}], predict, random_permutations=2
    )
    summary = multiseed_deletion({seed: [row] for seed in SEEDS}, repetitions=10)
    assert summary["n_original_instances"] == 1 and summary["n_seeds"] == 5
    assert (
        summary["strategies"]["random"]["top1_drop"]["conditional_instance_uncertainty"]["n"] == 1
    )
    assert summary["strategies"]["random"]["top1_drop"]["seed_variability"]["sample_std"] == 0
    bad = copy.deepcopy(row)
    bad["rankings"]["beta"]["metrics"]["top1_drop"] += 0.2
    with pytest.raises(ValueError, match="aggregated"):
        summarize_deletion([bad], repetitions=2)
    with pytest.raises(ValueError, match="Five"):
        multiseed_deletion({13: [row]}, repetitions=2)


def test_supplemental_tables_are_recomputed_from_primary_curves_and_hashes(tmp_path):
    from protograph_fc.experiments.analysis import publish_analysis
    from protograph_fc.experiments.reporting import supplement_rows

    def predict(s, hits):
        return {
            "probabilities": [0.8, 0.2],
            "evidence_ids": [h["atom_id"] for h in hits],
            "beta": [1.0] if hits else [],
        }

    row = deletion_sample(sample(), [{"atom_id": "a"}], predict, random_permutations=1)
    path = publish_analysis(
        tmp_path / "fixture_analysis",
        "attribution",
        {"run_id": "A06_seed13", "instances": [row], "bootstrap_repetitions": 10},
        sources=[{"kind": "synthetic_fixture"}],
        fixture=True,
    )
    rows = supplement_rows("attribution", path, allow_fixture=True)
    assert len(rows) == 16 and all(r["status"] == "COMPLETED" for r in rows)
    primary = json.loads(path.read_text())["primary"]
    with open(primary, "a", encoding="utf-8") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="changed"):
        supplement_rows("attribution", path, allow_fixture=True)


def test_clip_eligibility_counts_empty_results_in_coverage_denominator():
    annotations = [
        {
            "annotation_id": "a",
            "human_annotation": True,
            "annotator_id": "human_1",
            "semantic_relevance": True,
            "verification_utility": True,
            "stance": "supporting",
            "near_duplicate": False,
        }
    ]
    key = [{"annotation_id": "a", "sample_id": "s1", "atom_id": "a", "channel": "clip", "rank": 1}]
    eligible = {c: ["s1", "s2"] for c in ("bm25", "bge_m3", "clip", "hybrid")}
    output = retrieval_metrics(
        key, annotations, selected_sample_ids=["s1", "s2"], eligible_claims_by_channel=eligible
    )
    assert output["channels"]["clip"]["evidence_coverage_at_24"] == 0.5
    assert output["channels"]["clip"]["precision_at_24"] == 1 / 48


def test_k24_channel_annotation_and_deletion_share_the_registered_evidence_budget():
    from protograph_fc.config import evidence_budget
    from protograph_fc.experiments.retrieval_evaluation import retrieve_channels

    hits = [
        {"atom_id": str(i), "channels": {"sparse": 1, "dense": 1, "visual": 1}} for i in range(30)
    ]

    class Retriever:
        def __init__(self):
            self.policy = {}

        def search_sample(self, sample, *, top_k):
            return hits[:top_k]

    s = sample()
    k = evidence_budget()
    assert k == 24
    channels = retrieve_channels(Retriever, [s])
    assert len(channels["hybrid"][s.sample_id]) == k
    annotation = blinded_annotation([s], channels, size=1)
    assert annotation["top_k"] == k
    assert max(row["rank"] for row in annotation["private_key"]) == k

    def predict(current, retained):
        p = 0.1 + 0.8 * len(retained) / k
        return {
            "probabilities": [p, (1 - p) / 2, (1 - p) / 2],
            "evidence_ids": [r["atom_id"] for r in retained],
            "beta": [1 / len(retained)] * len(retained) if retained else [],
        }

    row = deletion_sample(s, hits[:k], predict, random_permutations=1)
    assert row["evidence_count"] == row["top_k"] == k
    for result in row["rankings"].values():
        assert np.isclose(result["metrics"]["top3_drop"], 0.1)
    with pytest.raises(ValueError, match="evidence K"):
        deletion_sample(s, hits[: k + 1], predict)


def test_independent_graph_free_examples_need_no_graph_artifacts_and_apply_availability_before_text(
    tmp_path,
):
    from protograph_fc.experiments.runtime import examples

    s = sample()
    s.claim_image_paths = ["private_label_path/image.jpg"]
    data = {
        split: [
            {
                "sample": s.model_dump(mode="json"),
                "hits": [{"atom_id": "a", "text": "EVIDENCE_MARKER"}],
                "graph_summary": {"num_nodes": 9999},
            }
        ]
        for split in ("train", "val", "test")
    }
    d1, dependency = examples(tmp_path, config_fixture("D01"), data)
    assert dependency is None and d1["test"][0]["graph_features"] == []
    assert d1["test"][0]["image_paths"] == [] and "EVIDENCE_MARKER" not in d1["test"][0]["text"]
    assert "9999" not in d1["test"][0]["text"]
    d3, dependency = examples(tmp_path, config_fixture("D03"), data)
    assert dependency is None and "EVIDENCE_MARKER" in d3["test"][0]["text"]


def test_wilson_bounds_match_independent_score_test_inversion():
    from scipy.optimize import brentq
    from protograph_fc.experiments.statistics import wilson_score_interval

    p, n, z = 0.4, 100, 1.96

    def score(q):
        return (p - q) / math.sqrt(q * (1 - q) / n)

    expected = [
        brentq(lambda q: score(q) - z, 1e-12, p),
        brentq(lambda q: score(q) + z, p, 1 - 1e-12),
    ]
    assert np.allclose(wilson_score_interval(p, n)["ci95"], expected, atol=1e-11)
    assert wilson_score_interval(0, 10)["ci95"][0] == 0
    assert wilson_score_interval(1, 10)["ci95"][1] == 1
    assert wilson_score_interval(0, 0)["status"] == "UNAVAILABLE"
    with pytest.raises(ValueError):
        wilson_score_interval(0.5, 100.5)


def test_deletion_wilson_counts_claims_not_random_permutations():
    from protograph_fc.experiments.attribution import deletion_confidence_intervals

    def predict(s, hits):
        p = 0.7 if any(h["atom_id"] == "critical" for h in hits) else 0.3
        return {
            "probabilities": [p, 1 - p],
            "evidence_ids": [h["atom_id"] for h in hits],
            "beta": [1 / len(hits)] * len(hits) if hits else [],
        }

    hits = [{"atom_id": sid} for sid in ("critical", "b", "c", "d")]
    rows = [
        deletion_sample(sample(str(i)), hits, predict, random_permutations=10) for i in range(2)
    ]
    intervals = deletion_confidence_intervals(rows)
    random = intervals["random"]
    assert random["n"] == 2 and random["permutations_per_claim"] == 10
    assert len(random["per_permutation_intervals"]) == 10
    assert all(r["n"] == 2 for r in random["per_permutation_intervals"])
    assert random["effective_successes"] == pytest.approx(
        sum(r["rankings"]["random"]["metrics"]["flip3"] for r in rows)
    )
    assert "approximation" in random["interpretation"]


def test_graph_masked_inference_skips_graph_and_restores_projection_hooks(monkeypatch):
    system = fixture_system()
    hits = [{"atom_id": "a", "text": "EVIDENCE_MARKER", "score_fused": 0.4}]

    def forbidden(*args, **kwargs):
        raise AssertionError("Masked inference must not execute the graph encoder")

    monkeypatch.setattr(system.graph, "forward", forbidden)
    output = system(sample(), hits, graph_masked=True)
    assert output["graph_probabilities"] is None and output["graph_summary"] == {}
    assert output["probabilities"] == output["verifier_probabilities"]
    assert output["confidence"] == max(output["probabilities"])
    assert "graph conditioning disabled" in output["verifier_text"]
    assert "EVIDENCE_MARKER" in output["verifier_text"]
    assert not system.verifier.graph_projection._forward_hooks
    monkeypatch.setattr(
        system.verifier,
        "forward",
        lambda **kwargs: (_ for _ in ()).throw(ValueError("fixture failure")),
    )
    with pytest.raises(ValueError, match="fixture failure"):
        system(sample(), hits, graph_masked=True)
    assert not system.verifier.graph_projection._forward_hooks


def test_majority_control_uses_training_labels_and_retains_test_ids():
    from protograph_fc.experiments.analysis import inference_control_results

    s = sample("heldout", label=1)
    data = {
        "train": [{"label_id": i} for i in (0, 0, 1)],
        "test": [{"sample": s.model_dump(mode="json")}],
    }
    records = [
        {
            "sample_id": s.sample_id,
            "interventions": {
                "graph_masked_verifier": {"status": "COMPLETED", "probabilities": [0.1, 0.8, 0.1]}
            },
        }
    ]
    controls = inference_control_results(data, records, 3)
    assert controls["majority_class"]["selected_label"] == 0
    assert controls["majority_class"]["metrics"]["accuracy"] == 0
    assert controls["graph_masked_verifier"]["metrics"]["accuracy"] == 1
    assert controls["majority_class"]["predictions"][0]["sample_id"] == "heldout"


def test_five_seed_class_f1_matches_independent_sklearn_statistics():
    configs = [config_fixture(seed=seed) for seed in SEEDS]
    values = []
    reports = []
    for i, config in enumerate(configs):
        predictions = prediction_fixture(correct=i % 2 == 0)
        metrics = classification_metrics(predictions, 3)
        reports.append(metrics["classification_report"])
        values.append(
            {
                "run_id": config["run_id"],
                "seed": config["seed"],
                "runtime_fingerprint": "fixture",
                "graph_dependency": None,
                "configuration": config,
                "test_ids_fingerprint": "paired",
                "metrics": {"full_system": metrics},
            }
        )
    aggregate = aggregate_experiment(configs[0], values, level="full_system")
    for c in range(3):
        expected = [r[str(c)]["f1-score"] for r in reports]
        assert aggregate["f1_class_" + str(c)]["mean"] == np.mean(expected)
        assert aggregate["f1_class_" + str(c)]["sample_std"] == np.std(expected, ddof=1)


def test_review_updates_version_filtered_analysis_without_changing_model_identity(
    tmp_path, monkeypatch
):
    from protograph_fc.experiments import orchestration

    registry = build_registry()
    run = next(r for r in registry["runs"] if r["run_id"] == "A06_seed13")
    binding = {
        key: value
        for key, value in config_fixture().items()
        if key
        in {
            "dataset_fingerprint",
            "retrieval_fingerprint",
            "protocol_fingerprint",
            "data_scope",
            "source_manifest_hashes",
            "resource_paths",
        }
    }
    monkeypatch.setattr(
        orchestration,
        "validate_resources",
        lambda *args, **kwargs: ({"task": run["task"]}, {}, binding),
    )
    audit = tmp_path / "audit.json"
    audit.write_text('{"reviewed_pairs": 0}', encoding="utf-8")
    catalog = {run["resource_key"]: {"overlap_audit": str(audit)}}
    first = orchestration.bind_registry(registry, catalog, experiments=["A06"])
    audit.write_text('{"reviewed_pairs": 10}', encoding="utf-8")
    second = orchestration.bind_registry(registry, catalog, experiments=["A06"])
    before = {j["kind"]: j for j in first["jobs"] if j.get("run_id") == run["run_id"]}
    after = {j["kind"]: j for j in second["jobs"] if j.get("run_id") == run["run_id"]}
    for kind in (
        "graph_training",
        "graph_feature_export",
        "verifier_training",
        "inference",
        "result_validation",
    ):
        assert orchestration.job_identity(first, before[kind]) == orchestration.job_identity(
            second, after[kind]
        )
    assert before["filtered_test_inference"]["id"] != after["filtered_test_inference"]["id"]


def test_manuscript_combined_filter_uses_three_declared_criteria_only():
    samples = [sample("train", split="train"), sample("visual"), sample("shared")]
    audit = {
        "samples": 3,
        "semantic_status": "EXECUTED",
        "edges": [
            {"left": "train", "right": "visual", "signal": "exact_image_sha256"},
            {"left": "train", "right": "shared", "signal": "shared_fact_check_document"},
        ],
        "equivalence_validation": {
            "semantic": {"status": "VERIFIED"},
            "event": {"status": "VERIFIED"},
        },
        "threshold_validation": {
            "registered_thresholds": {"cosine_threshold": {"status": "VERIFIED"}},
            "event_validation": {"status": "VERIFIED"},
        },
    }
    reports = filtered_subsets(
        samples,
        audit,
        threshold_provenance={"selection_partition": "development"},
        require_human_validation=True,
    )
    assert reports["combined_overlap_excluded"]["removed_ids"] == ["visual"]
    assert reports["shared_document_excluded"]["removed_ids"] == ["shared"]
    assert len(reports["combined_overlap_excluded"]["combined_criteria"]) == 3
    audit["equivalence_validation"]["event"]["status"] = "UNVERIFIED"
    blocked = filtered_subsets(
        samples,
        audit,
        threshold_provenance={"selection_partition": "development"},
        require_human_validation=True,
    )
    assert (
        blocked["event_disjoint"]["status"]
        == blocked["combined_overlap_excluded"]["status"]
        == "BLOCKED"
    )
