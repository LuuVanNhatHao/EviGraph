"""Immutable experimental intentions, explicit reuse and single-GPU job DAG."""

from __future__ import annotations

import copy
from pathlib import Path

from protograph_fc.config import training_budget, mr2_split_options

from protograph_fc.science.architecture import (
    architecture_fingerprint,
    prediction_policy,
    resolve_mechanisms,
)
from protograph_fc.science.artifacts import file_fingerprint, fingerprint

SEEDS = (13, 44, 123, 256, 2024)
FROZEN = "519c57dd5d18e1380c2bad404d4df4a591b085faac230aa94cc51a573430b47c"
STATUSES = {"PENDING", "RUNNING", "COMPLETED", "FAILED", "BLOCKED"}


def implementation_hash():
    from protograph_fc.science.protocol import implementation_fingerprint

    return implementation_fingerprint()


def architecture_id(family, switches):
    if family in {"evigraph_semantic_v2", "graph_free_verifier_v2"}:
        return architecture_fingerprint(switches, model_family=family)
    return fingerprint(
        {
            "frozen_evigraph": FROZEN,
            "family": family,
            "mechanisms": switches,
            "independent_source": file_fingerprint(
                Path(__file__).resolve().parents[1] / "models/baselines.py"
            ),
        }
    )


def configurations(*, budget=None, mr2_split_protocol=None):
    budget = training_budget(budget)
    mr2_split_protocol = (
        mr2_split_options()["mode"] if mr2_split_protocol is None else mr2_split_protocol
    )
    if mr2_split_protocol not in {"source_partitions", "legacy_caption_grouped"}:
        raise ValueError("Invalid MR2 split protocol")
    specs = [
        (
            "A01",
            "pooling_matched_v3",
            {},
            "C2",
            "Relational reasoning beyond matched non-message pooling",
        ),
        ("A02", "gcn_v3", {}, "C2", "Directed homogeneous GCN control"),
        ("A03", "gat_v3", {}, "C2", "Homogeneous additive-attention GAT control"),
        ("A04", "rgcn_v3", {}, "C2", "Relation-specific linear aggregation control"),
        ("A05", "matched_hgt_v3", {}, "C2", "Independent edge-augmented HGT control"),
        ("A06", "evigraph_semantic_v2", {}, "C1,C2,C3", "Full canonical EviGraph"),
        ("B01", "evigraph_semantic_v2", {"retrieval_edge_weighting": False}, "C2", "W=0,P=1"),
        ("B02", "evigraph_semantic_v2", {"claim_aware_pooling": False}, "C3", "W=1,P=0"),
        (
            "B03",
            "evigraph_semantic_v2",
            {"retrieval_edge_weighting": False, "claim_aware_pooling": False},
            "C2,C3",
            "W=0,P=0",
        ),
        (
            "C01",
            "evigraph_semantic_v2",
            {"relation_typing": False},
            "C1,C2",
            "Coarsen all relation labels, retain multiedges",
        ),
        (
            "C02",
            "evigraph_semantic_v2",
            {"claim_evidence_relations": False},
            "C1,C2",
            "Coarsen claim-evidence relation labels",
        ),
        (
            "C03",
            "evigraph_semantic_v2",
            {"same_source_relations": False},
            "C1",
            "Remove same-source evidence pathway",
        ),
        (
            "C04",
            "evigraph_semantic_v2",
            {"source_readout": False},
            "C3",
            "Zero provenance readout only",
        ),
        (
            "D01",
            "graph_free_verifier_v2",
            {"graph_conditioning": False, "retrieved_evidence": False, "claim_images": False},
            "C3",
            "Independently trained claim-text-only",
        ),
        (
            "D02",
            "graph_free_verifier_v2",
            {"graph_conditioning": False, "retrieved_evidence": False},
            "C3",
            "Independently trained claim-and-image",
        ),
        (
            "D03",
            "graph_free_verifier_v2",
            {"graph_conditioning": False},
            "C3",
            "Independently trained graph-free multimodal evidence verifier",
        ),
        (
            "D04",
            "evigraph_semantic_v2",
            {"retrieved_evidence": False},
            "C1,C3",
            "Full architecture under empty-evidence policy",
        ),
        ("E01", "pooling_matched_v3", {}, "C2", "Group-disjoint non-message pooling"),
        ("E02", "matched_hgt_v3", {}, "C2", "Group-disjoint independent matched HGT"),
        ("E03", "evigraph_semantic_v2", {}, "C1,C2,C3", "Group-disjoint EviGraph"),
        ("F01", "evigraph_semantic_v2", {}, "C1,C2,C3", "Independent English evaluation"),
        ("F02", "evigraph_semantic_v2", {}, "C1,C2,C3", "Independent Chinese evaluation"),
        (
            "F03",
            "evigraph_semantic_v2",
            {},
            "C1,C2,C3",
            "M4FC English imbalanced training, balanced temporal evaluation, train-only published RIS",
        ),
        ("F04", "evigraph_semantic_v2", {}, "C1,C2,C3", "Independent MCFEND evaluation"),
        ("G01", "RumorCone", {}, "external", "Faithful prior-work reproduction on MR2-E"),
        ("G02", "RumorCone", {}, "external", "Faithful prior-work reproduction on MR2-C"),
        ("G03", "SparseMoE-MFN", {}, "external", "Faithful prior-work reproduction on MR2-Bi"),
    ]
    out = []
    for eid, family, changes, contribution, question in specs:
        benchmark = {
            "F01": "MR2-E",
            "F02": "MR2-C",
            "F03": "M4FC",
            "F04": "MCFEND",
            "G01": "MR2-E",
            "G02": "MR2-C",
        }.get(eid, "MR2-Bi")
        switches = resolve_mechanisms(changes)
        external = eid.startswith("G")
        out.append(
            {
                "experiment_id": eid,
                "scientific_question": question,
                "contributions": contribution.split(","),
                "benchmark": benchmark,
                "task": {
                    "M4FC": "verdict_prediction",
                    "MCFEND": "binary_misinformation_verification",
                }.get(benchmark, "rumor_verification"),
                "split_protocol": "semantic_group_disjoint"
                if eid.startswith("E")
                else mr2_split_protocol
                if benchmark.startswith("MR2-")
                else "source_partitions",
                "model_family": family,
                "mechanisms": switches,
                "architecture_fingerprint": None if external else architecture_id(family, switches),
                "mechanism_scope": "canonical_reference_only_not_verified_external_mechanisms"
                if external
                else "implemented_model",
                "seeds": list(SEEDS),
                "level": "system_level_external" if external else "independently_trained_control",
                "prediction_levels": ["prior_work"]
                if external
                else (
                    ["graph_only", "full_system"]
                    if switches["graph_conditioning"]
                    else ["graph_free"]
                ),
                "status": "BLOCKED" if external else "PENDING",
                "block_reason": "Official source/commit, code license, faithful implementation and benchmark adaptation not verified"
                if external
                else None,
                "classes": 2 if benchmark in {"M4FC", "MCFEND"} else 3,
                "prediction_policy": prediction_policy(
                    2 if benchmark in {"M4FC", "MCFEND"} else 3,
                    graph_enabled=switches["graph_conditioning"],
                ),
                "graph": {
                    "input_dim": 1040,
                    "hidden_dim": 384,
                    "num_layers": 0 if family == "pooling_matched_v3" else 3,
                    "num_heads": 4,
                    "dropout": 0.25,
                    "num_node_types": 16,
                    "num_edge_types": 32,
                },
                "budget": copy.deepcopy(budget),
                "stacking": {
                    "method": "sequential_in_sample_train_unseen_val_test",
                    "cross_fitting": False,
                    "extra_fits": 0,
                    "diagnostic": "train/validation graph confidence, entropy, loss and accuracy before verifier training",
                    "interpretation": "validation estimates deployed stacking; no guaranteed unbiased training features; no test-driven method changes",
                },
                "resource_key": benchmark
                + "/"
                + (
                    "semantic_group_disjoint"
                    if eid.startswith("E")
                    else mr2_split_protocol
                    if benchmark.startswith("MR2-")
                    else "source_partitions"
                ),
            }
        )
    return out


def run_intent(config, seed, *, implementation=None):
    c = copy.deepcopy(config)
    c.pop("seeds")
    c.update(
        run_id=f"{c['experiment_id']}_seed{seed}",
        seed=seed,
        frozen_architecture_fingerprint=FROZEN,
        implementation_fingerprint=implementation or implementation_hash(),
        dataset_fingerprint=None,
        retrieval_fingerprint=None,
        protocol_fingerprint=None,
        graph_checkpoint_dependency=None
        if not c["mechanisms"]["graph_conditioning"]
        else "own_run/graph/best.pt",
        verifier_checkpoint_dependency="own_run/verifier/best.pt",
        binding_status="UNBOUND_SERVER_RESOURCES_REQUIRED",
        expected_artifacts=[
            "result.json",
            "system_predictions.jsonl",
            "metrics.json",
            "verifier/best.pt",
        ]
        + (
            [
                "graph_predictions.jsonl",
                "graph/best.pt",
                "features/train.pt",
                "features/val.pt",
                "features/test.pt",
            ]
            if c["mechanisms"]["graph_conditioning"]
            else []
        ),
    )
    if c["experiment_id"].startswith("G"):
        c.update(
            graph_checkpoint_dependency=None,
            verifier_checkpoint_dependency=None,
            expected_artifacts=[
                "official_reproduction_manifest.json",
                "prior_work_predictions.jsonl",
            ],
            architecture_status="BLOCKED_OFFICIAL_IMPLEMENTATION_UNKNOWN",
            official_training_recipe=None,
            physical_training_cost_verified=False,
        )
    c["configuration_fingerprint"] = fingerprint(
        {k: v for k, v in c.items() if k not in {"status", "block_reason"}}
    )
    return c


def build_registry(*, budget=None, mr2_split_protocol=None):
    if architecture_fingerprint() != FROZEN:
        raise ValueError("Frozen architecture changed; explicit defect/revision record required")
    budget = training_budget(budget)
    configs = configurations(budget=budget, mr2_split_protocol=mr2_split_protocol)
    mr2_split_protocol = next(c["split_protocol"] for c in configs if c["experiment_id"] == "A06")
    implementation = implementation_hash()
    runs = [run_intent(c, seed, implementation=implementation) for c in configs for seed in SEEDS]
    jobs = []
    resources = sorted({c["resource_key"] for c in configs if c["status"] != "BLOCKED"})
    for key in resources:
        jobs.append(
            {
                "id": "resources:" + key,
                "kind": "shared_preprocessing",
                "dependencies": [],
                "status": "PENDING",
                "action": "validate prepared Phase 01 manifests/train-only indexes/retrieval; never silently build missing assets",
            }
        )
    prepared = set()
    for c in configs:
        if c["status"] == "BLOCKED":
            continue
        key = preparation_id(c)
        if key not in prepared:
            jobs.append(
                {
                    "id": key,
                    "kind": "shared_preprocessing",
                    "experiment_id": c["experiment_id"],
                    "dependencies": ["resources:" + c["resource_key"]],
                    "status": "PENDING",
                }
            )
            prepared.add(key)
    for run in runs:
        rid = run["run_id"]
        if run["status"] == "BLOCKED":
            jobs.append(
                {
                    "id": rid + ":prior_train",
                    "kind": "prior_work_training",
                    "run_id": rid,
                    "dependencies": [],
                    "status": "BLOCKED",
                }
            )
            continue
        parent = preparation_id(run)
        stages = (
            [("graph", "graph_training"), ("features", "graph_feature_export")]
            if run["mechanisms"]["graph_conditioning"]
            else []
        )
        stages += [
            ("verifier", "verifier_training"),
            ("infer", "inference"),
            ("finalize", "result_validation"),
        ]
        for stage, kind in stages:
            jid = rid + ":" + stage
            jobs.append(
                {
                    "id": jid,
                    "run_id": rid,
                    "kind": kind,
                    "dependencies": [parent],
                    "status": "PENDING",
                }
            )
            parent = jid
    # Additional inference/analysis jobs add no physical model fits.
    for seed in SEEDS:
        for kind in ("deletion_evaluation", "filtered_test_inference", "integrity_inference"):
            jobs.append(
                {
                    "id": f"A06_seed{seed}:" + kind,
                    "run_id": f"A06_seed{seed}",
                    "kind": kind,
                    "dependencies": [f"A06_seed{seed}:finalize"],
                    "status": "PENDING",
                }
            )
    jobs += [
        {
            "id": "retrieval_quality",
            "kind": "retrieval_evaluation",
            "dependencies": ["resources:MR2-Bi/" + mr2_split_protocol],
            "status": "PENDING",
        }
    ]
    for job in jobs:
        job["entrypoint"] = "python script/train.py BENCHMARK.yaml"
    return {
        "schema_version": "evigraph-experiments-v4",
        "mr2_main_split_protocol": mr2_split_protocol,
        "training_budget": budget,
        "training_budget_fingerprint": fingerprint(budget),
        "frozen_architecture_fingerprint": FROZEN,
        "implementation_fingerprint": implementation,
        "configurations": configs,
        "runs": runs,
        "jobs": jobs,
        "aliases": {
            "B04": {"reuse": "A06", "condition": "all bound fingerprints and budgets equal"},
            "F_MR2_Bi": {"reuse": "A06"},
            "C_reference": {"reuse": "A06"},
        },
        "execution": {
            "single_gpu": True,
            "local_training_permitted": True,
            "cross_fitting": False,
            "configuration_freeze": "bind immutable source dependencies before any training/test evaluation",
        },
        "configuration_seed_runs": len(runs),
        "actual_completed_runs": 0,
    }


def accounting(registry):
    from collections import Counter

    counts = Counter(j["kind"] for j in registry["jobs"])
    blocked = Counter(j["kind"] for j in registry["jobs"] if j["status"] == "BLOCKED")
    return {
        "base_configurations": len(registry["configurations"]),
        "planned_configuration_seed_runs": len(registry["runs"]),
        "blocked_configuration_seed_runs": sum(r["status"] == "BLOCKED" for r in registry["runs"]),
        "planned_jobs_by_kind": dict(counts),
        "blocked_jobs_by_kind": dict(blocked),
        "planned_trainable_graph_fits": counts["graph_training"],
        "planned_trainable_verifier_fits": counts["verifier_training"],
        "planned_blocked_prior_work_fits": counts["prior_work_training"],
        "physical_fits_unblocked": counts["graph_training"] + counts["verifier_training"],
        "physical_fits_including_blocked": counts["graph_training"]
        + counts["verifier_training"]
        + counts["prior_work_training"],
        "blocked_prior_cost_assumption": "15 nominal one-fit prior-work workflows; exact internal physical cost unverified until official recipes are recovered",
        "optional_cross_fitting_fits": 0,
        "historical_reproduction_fits": 0,
        "actual_training_jobs_executed": 0,
        "reused_configuration_seed_runs": 0 if registry.get("diagnostic_execution") else 5,
        "reuse": "B04 aliases A06 only after full bound-identity equality",
        "shared_preprocessing_note": "6 provided source-bundle validations + 17 unique mechanism/resource preparations; source preparation/index construction uses script/prepare.py BENCHMARK.yaml",
        "extra_inference_jobs": "five deletion, five filtered-test, five integrity; one retrieval evaluation; no additional training",
        "failed_seed_policy": "block complete aggregate; report all statuses; never silently omit",
    }


def preparation_id(config):
    return (
        "prepare:"
        + fingerprint({"resource": config["resource_key"], "mechanisms": config["mechanisms"]})[:16]
    )


def pilot_runs(registry, seed=13):
    """Choose existing registered runs covering each selected family/resource/modality."""
    if seed not in SEEDS:
        raise ValueError("Pilot seed must be one of the five official seeds")
    selected = {}
    for config in registry["configurations"]:
        if config["status"] == "BLOCKED":
            continue
        switches = config["mechanisms"]
        key = (
            config["resource_key"],
            config["model_family"],
            switches["graph_conditioning"],
            switches["retrieved_evidence"],
            switches["claim_images"],
        )
        selected.setdefault(key, config["experiment_id"] + "_seed" + str(seed))
    return tuple(selected.values())
