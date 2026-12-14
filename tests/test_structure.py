"""Regression coverage for the shared CLI, source layout and scientific kernel preservation."""

from __future__ import annotations
import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import pytest
import yaml
from protograph_fc.config import ROOT, load_config, read_yaml
from protograph_fc.workflows import WORKFLOWS, scope_registry
from protograph_fc.experiments.registry import build_registry, SEEDS
from protograph_fc.experiments.orchestration import validate_registry
from protograph_fc.experiments.registry import pilot_runs
from protograph_fc.workflows import scope_id
from protograph_fc.science.artifacts import fingerprint

# Kernel snapshots originate from phase04-deployment-v1.
# Documentation-only updates preserve executable AST; the release records those updates.
# Exception-message wording is normalized; all scientific operations must match.
# deletion_sample includes the authorized K=24 guard and recorded evidence budget;
# its ranking, reconstruction and metric operators are unchanged.
SCIENTIFIC_KERNELS = {
    "SemanticHGTGraphEncoder": "76276deae9abfa38b37480aba92214d9d873b132b7d0400654e1dec37c1b5153",
    "_SemanticHGTLayer": "d7f59f54a8b3a0ba8314c8211fc09f997515e5f2e8650768f1a0ca0654b7643e",
    "_edge_softmax": "868591a2dd973829d416238c18dd4a8a04f71b9d3d20b7e22946cc1b4ad85382",
    "_masked_mean": "80f88f709a7643f735e11c9525e8604fa079024233a5c36690ffe471c5b0b846",
    "encoder_record": "7f31ddcf1a2a0d8130d4a4a99d100ec8b316126fdc69514a5ccf7d7e43fef376",
    "graph_feature_vector": "8692eaec42bbfa43a817e23e9abd0112073fe071447a6c6b569d8223cbf838ff",
    "EncoderFusionCollator": "4325572397e2bc9f4c966411cec5cc8401869fe6486ed7dfe6f5dd6a31eddb2c",
    "FusionEncoderVerifier": "e577f0b5ed194c9c477c944ec994cba20a4f3a1f27fb68c2b1fa0beb4f5c09af",
    "existing_image_paths": "2b5bcad2b8b8643154439ace0eac2df8ad5a2d405c8668571979e766ae998a96",
    "_pool_text": "c5dc67beaefc14fb08e93bca5216c6569b08fb987577334a4efdc38ebfdd4fdc",
    "_load_rgb_image": "39593ee224760f00b72ad7bcd4f922a87c1eef81a562de79c412ec2554edb5bd",
    "_as_float_list": "83b3fda919be7b2f55be0e393d9dd7f34187afb93dc9b447ac6da10f6baf5d67",
    "_require_torch": "229c75709a3f9b37590493fa6b0722526fa6beba31f317bfcf3d6fd236ed6ea9",
    "weighted_cross_entropy": "0a89d3f61d85276a72ad02c175e3b38bccbd0e990b452158acd1e75955c48091",
    "training_class_weights": "444e59af523a3eed03019c68f5c1ca9749c144c7d814706c5e574cb7a57d3437",
    "claim_evidence_consistency": "2881b0610b509852be57e8a67b715cf24e654aa584b4b7ffca90ac3922fefb20",
    "validate_canonical_objectives": "b758bd713a99778dada622edc56f44a0ddb478976bc0721ed72f971194eb29d0",
    "destination_softmax": "b7f9bd3c76d14bc3f55632dbbbce5b925965d125613e967c446d8b66cc3cc3d4",
    "edges": "41fb55e9c941b29c6b125cdcacd7e8301bad3b7c812793a40e4be10bafa8b734",
    "GCNLayer": "b158866696749a812e09dc44db0d1479378e2793578398f3e18f630ab03e3616",
    "GATLayer": "87f1a551c57a6b392e04f19e76523b00213cee6bf0289b1247e099244a1f38cc",
    "RGCNLayer": "b3fa6415069ed7833637b831e45527c6ccb16b0fb1ae48122b0e875ab9c6fa96",
    "MatchedHGTLayer": "e771ad347fce72a8fdfb5dfd0ec5b37801d5d35fc2e8d3e3b0c24904dcb6d1b7",
    "MatchedReadoutEncoder": "02635cb7eb7fee4e8eaa00d482a15223e5cc541a6d1158bffdff96bfee759a02",
    "NoGraphPoolingEncoder": "9523a3ff4f5ecb730fba1da395afd4010428da1a4b6431dc23fe9a47a5ec2188",
    "GCNEncoder": "5fc147d49b73abe0b24d7931d37d298dc8a2756c28b080f5af7a96d06a6bbcb5",
    "GATEncoder": "1621e23548d56bc21a86713f42c91bd5abd939a08299fe7e08dc8234d19c1291",
    "RGCNEncoder": "10166efabb1e375d7069c12eeec4568fd2915a9551c92559bcec7b0065ff3620",
    "MatchedHGTEncoder": "077452a4436d34c9145ae526af7cf06544074c5e3c6457d46b5eb225535ab871",
    "build_encoder": "4016e9c6209a237609792c67fc574e061ec1cc95a70dd4689ba51f8cbac9e967",
    "parameter_counts": "d34418088efa2b030d12bda89bc0c56e4f2f9bc972557d897bb4f68e4ce9bbb4",
    "TrainingInterrupted": "389ba523cd877a4f719a0186af61794c154b4c3ac1000b09fa5e1d3339cc726d",
    "process_lock": "5e8acf7dd5816f5fef289f7e8694f6dc723f6938d8820293e9d207742aa98aca",
    "atomic_checkpoint": "f6f74d1c3e157d9a72904317465d12147b2abc5e26ea5d9e69f98a52d5d302b8",
    "append_event": "f8441c78c78833cd6c60dda7fa0ce6a596a302b0aa57b1a9c35a243dfcf354d6",
    "stop_signals": "39c0242fe43f12c8fbc46fb16cdd63541a700bfc6f153f04a6053fe88f0a3fc6",
    "resumable_artifact": "104162c562937a868f8132be1261d15271a75f76856cd00215dc96e5dff3175d",
    "publish_json_once": "0b8d21e66fea3904ff8f2b60fd3e16fa7f035b57a29d28b80dd06674661643e2",
    "publish_jsonl_once": "482dd22e1830230fe94f23246cb15624b4777cb687ce33828149f06393bb9f34",
    "fit_resumable": "b40c542d9b8e6003a3ca2f46f2c039be271f8b656e773976ffc9b4bc2147aa68",
    "validate_predictions": "7f09f13fde1f2e6b03ecffe1c7b44bd9f44fc9b5d0bd3f713562981e4d26cfcc",
    "classification_metrics": "d598ecf33d2c31ef61f7616f450625b9ed07a2674698633b5574bb533ba9eb44",
    "seed_summary": "9472da62b2da7c979ca76fed8397ccc1e0a4f0083d377ce64a1dcdff5ead7cbc",
    "paired_seed_difference": "19f3a57051bc33fc5d37c8c9ca332889e8cb38da46711dd883749bdecf3a2a23",
    "factorial": "529a183f2f447c313fdcd4a75b80763551b16f1c75d816104b52dd458a50ca5d",
    "paired_bootstrap": "047c26de47d7cba306ffa8de6919fceaef86a27ec3b3fa2717bd2309de6c837a",
    "mean_bootstrap": "90b0c79a0d9a99bd62c7ccb00beb470420c8641ef5041b47a80089a25b9c9e34",
    "evidence_id": "8489dcf344bfa104b7711812665d94683cfa76d5b243ae6e98a04baaa9c2c11f",
    "clean_sample": "251a36986057780d6acb07918d8d76b3750aacfc00d0d09d386183e4548ecbe3",
    "_probabilities": "aa39f25f786a2a46a8c8cf376ffa14a25f51c39e22bc67daee42d69b6ab289be",
    "deletion_sample": "b4404e6035fa1ac79f847d4bf3a23b4194afcf0ad314323c3c449b8bb31add5f",
    "summarize_deletion": "9416c3795643e616d8815512a35b967d958d66a25ebc6fa9c8aa1fd6440eb65f",
    "validate_deletion_curves": "3de47756b5fd18c823c395045aac1e527abe81867ab072f7b74cdc412ba00e5b",
    "multiseed_deletion": "7bee6875864b693e6c3b3c90c79582769c566ec38e672e700747a0e05ef88595",
    "_add_node": "cf447c1583b2004d7af3ce8ed2cd16f4cbe826a4a3b8c608f4d512d83a12b4b3",
    "_add_atom_subgraph": "002e8104e43ded623481d546d48dfdf40dd8c73ceb522e5542dcd51bf435bfa5",
    "build_graph_for_sample": "c14e0ef6a1a9f1020e31277740af0ab0fc3fc54e54565b113e5f718cbf779f0b",
    "_semantic_edge_type": "4e0a8511f1e08abcc8a5ca3c3f75b5be444ecca7e869031ba2a27307203ee976",
    "_add_same_source_edges": "30175c969e28620848aab0ee7d6a80ffdce071e98bddf1ef69bfba4f912af741",
    "_is_visual_retrieval_hit": "5afeeb1146bf1fa3c0ec99e7fe76891c3beca0fad2f43dc9b29f29a1eb10b511",
    "_collapse_edge_types": "b5cab1dd853d1f97516085cc75485953b8d20f5398f68b1e8b1fca47193a9453",
    "_retrieval_weight": "24181d487cf1fbeb51e0cb84be0bf8c76e0abf9f81a1c51b6e99206ac250efab",
    "_later_than": "64a4aed4ec706cc83365b32c804fc5c0e2dc0a907459d919ffcc3787a42f27fe",
    "require_torch": "07f3c2fa6e0374db742f523bf3305ff318236600f950e970433b2bdd356c32b6",
    "tensorize_graph": "890c275876c671bc03a904169d8fdc46b8702f13402ad8051816548ec83d45ff",
    "_node_feature_matrix": "425f0da3adfd1e58e74bf7ed17565f94ed01315885e5672b124d771b3e3d6332",
    "_make_node_encoder": "6fbc23f451da11cefca4009bd58ce9c34da203313dcc366d3ea42739cf475ec9",
    "_is_semantic_backend": "610d009d414cee0d3856cefb8fc95b3ee6fd14dfa1aff35e0e3308b8a1a48ae6",
    "_EmbeddingCache": "7b143e6f685c80545c62a1896dbb4aa9032447aca513e4c5b5b1f98d042c6a24",
    "_semantic_node_embeddings": "7036d1610afb816f39083f2a5e169444e1d3b7f53c0e259315e850748503f96a",
    "_embedding_cache_key": "6f3460f007d75f5248f998ba37f5fc674d0fa0e259fa2371f8532d77eae3a7e6",
    "claim_node": "432f4cecef6e36214b322b0510f1da5a5b51f25f75efe1dda286785a80779260",
    "claim_image_node": "d283c2f1220fd79ff37bf28bf4eb375ca19ee083d0038cd4c66e8717c8add545",
    "evidence_node": "e0124a573ddb10c1af32920fbfc534cad19996b533735da9d53c23240bc4d529",
    "entity_node": "f0d214140f863b1e16626f7ff0abf61c2c8b09a4889573b0549915ede2fe7de1",
    "source_node": "88a8702f17066132911b90f94bce0ffbaad20174ddc7fd38f9f914a0ae6dee23",
    "time_node": "80c48e19139c74a92fe06beeb24f93c73aa6825f2d931c0c27bff66e6595c084",
    "node_feature_vector": "b024041c91696e72bb191ebe42091d17d2c5e703e62f15f86baff194fff32db7",
    "_fill_hash_features": "97cf962f8bbd3f64d0896d6bb1e57cda041653953aefe83c0eb9e8a055796751",
    "_decision_payload": "cd9db63981b076717ca1aad8c1ef4fd80287903bf19cbceb0a870999380470bc",
    "_argmax": "0e3e3bab5ecb869356e234d9a86688b4a3fb21befbeea78da109c5b3dbcbe6bd",
    "_margin": "4987fa03b0c68902dbed62816b0e54e5884c20d998edced5c60cce23eb474b57",
    "canonical_fuse_decision": "defc32eefaa6e2cd1d2fad597b2543a64976239637ac173bb935808c22ae978c",
}


def test_a06_seed42_diagnostic_is_isolated_without_modifying_official_matrix():
    from protograph_fc.workflows import Train
    from protograph_fc.experiments.artifacts import seal_config, validate_config
    from protograph_fc.experiments.reporting import generate_tables

    config = load_config(ROOT / "configs/benchmarks/mr2_bi_e2e.yaml")
    workflow = Train(config)
    assert workflow.selected() == ["A06_seed42:finalize"]
    assert workflow.registry["diagnostic_execution"]["publication_eligible"] is False
    assert workflow.plan()["selection"]["physical_fits_unblocked"] == 2
    assert (
        config["train"]["budget"]
        == load_config(ROOT / "configs/benchmarks/mr2_bi.yaml")["train"]["budget"]
    )
    assert "diagnostics" in workflow.root.parts and workflow.root.name == "seed42"
    assert workflow.catalog_path == workflow.resource_root / "catalog.json"
    assert len(build_registry()["configurations"]) == 27 and len(build_registry()["runs"]) == 135
    assert list(SEEDS) == [13, 44, 123, 256, 2024]
    with pytest.raises(ValueError, match="Diagnostic"):
        generate_tables(workflow.registry, workflow.root, workflow.root / "should-not-write")
    sealed = seal_config(workflow.registry["runs"][0], {"data_scope": "subset"})
    validate_config(sealed)
    unmarked = copy.deepcopy(sealed)
    unmarked.pop("execution_category")
    unmarked = seal_config(unmarked, {"data_scope": "subset"})
    with pytest.raises(ValueError, match="seed"):
        validate_config(unmarked)


@pytest.mark.parametrize(
    "override",
    [
        {"execution": {"stage": "full", "seeds": [42]}},
        {"execution": {"seeds": [42, 13]}},
        {"execution": {"experiments": ["A01"]}},
        {"benchmark": "MR2-C"},
    ],
)
def test_diagnostic_seed_scope_cannot_replace_canonical_protocol(tmp_path, override):
    path = tmp_path / "invalid-diagnostic.yaml"
    path.write_text(
        yaml.safe_dump({"extends": str(ROOT / "configs/benchmarks/mr2_bi_e2e.yaml"), **override})
    )
    with pytest.raises(ValueError, match="execution"):
        load_config(path)


def test_m4fc_missing_image_subset_evaluation_stays_out_of_canonical_tables(tmp_path, monkeypatch):
    from protograph_fc.workflows import Evaluate
    import protograph_fc.workflows as module
    import protograph_fc.experiments.reporting as reporting

    workflow = object.__new__(Evaluate)
    workflow.root = tmp_path
    workflow.execution = {"stage": "full", "seeds": [13], "limit_per_split": None}
    workflow.config = {"evaluate": {"action": "tables"}}
    workflow.export_paper = lambda: {"status": "synthetic_fixture"}
    workflow.bound = lambda: {
        "runs": [
            {"run_id": "F03_seed13", "status": "COMPLETED", "seed": 13, "data_scope": "subset"}
        ]
    }
    output = tmp_path / "runs/F03_seed13/result.json"
    output.parent.mkdir(parents=True)
    output.write_text("{}")
    calls = []
    monkeypatch.setattr(
        module,
        "validate_result",
        lambda path, allow_subset: (
            calls.append(allow_subset) or {"run_id": "F03_seed13", "metrics": {}}
        ),
    )
    monkeypatch.setattr(
        reporting,
        "generate_tables",
        lambda *args, **kwargs: pytest.fail("Subset entered canonical tables"),
    )
    result = workflow.run()
    assert result["category"] == "debug_subset" and result["publication_eligible"] is False
    assert calls == [True] and len(result["runs"]) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_pages_per_image", 21),
        ("timeout_seconds", 0),
        ("download_images", "yes"),
        ("metadata_git_blob", "main"),
    ],
)
def test_invalid_RIS_configuration_is_rejected_before_downloads(tmp_path, field, value):
    path = tmp_path / "invalid-ris.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "extends": str(ROOT / "configs/benchmarks/m4fc.yaml"),
                "dataset": {"m4fc_ris": {field: value}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="RIS|m4fc_ris"):
        load_config(path)


@pytest.mark.parametrize(
    "override",
    [
        {"dataset": {"mr2_split": {"seed": 13}}},
        {"dataset": {"mr2_split": {"mode": "random"}}},
        {"dataset": {"mr2_split": {"ratios": {"train": 0.7}}}},
        {"prepare": {"split_protocols": ["source_partitions"]}},
    ],
)
def test_invalid_restored_split_policy_fails_before_data_or_model_access(tmp_path, override):
    path = tmp_path / "invalid-split.yaml"
    path.write_text(
        yaml.safe_dump({"extends": str(ROOT / "configs/benchmarks/mr2_bi.yaml"), **override}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split"):
        load_config(path)


def test_MR2_defaults_and_all_main_registrations_restore_caption_protocol():
    for name in ("mr2_e", "mr2_c", "mr2_bi", "mr2_bi_e2e"):
        config = load_config(ROOT / ("configs/benchmarks/" + name + ".yaml"))
        assert config["dataset"]["mr2_split"] == {
            "mode": "legacy_caption_grouped",
            "seed": 42,
            "ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        }
        assert (
            config["protocol"]["benchmarks"][config["benchmark"]]["main_split_protocol"]
            == "legacy_caption_grouped"
        )
    registry = build_registry()
    assert len(registry["configurations"]) == 27
    assert SEEDS == (13, 44, 123, 256, 2024)
    for spec in registry["configurations"]:
        expected = (
            "semantic_group_disjoint"
            if spec["experiment_id"].startswith("E")
            else "legacy_caption_grouped"
            if spec["benchmark"].startswith("MR2-")
            else "source_partitions"
        )
        assert spec["split_protocol"] == expected
        assert spec["resource_key"] == spec["benchmark"] + "/" + expected
    validate_registry(registry)


@pytest.fixture(scope="module")
def registry():
    return build_registry()


def test_frozen_scientific_kernels_match_pre_refactor_bodies():
    actual = {}
    for path in (ROOT / "src/protograph_fc").rglob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                for child in ast.walk(node):
                    # Python 3.12 adds empty type_params fields to unchanged
                    # definitions. Normalize that syntax metadata for the
                    # Python 3.10 baseline digest; keep all operator bodies.
                    if hasattr(child, "type_params") and not child.type_params:
                        delattr(child, "type_params")
                    if (
                        isinstance(child, ast.Raise)
                        and isinstance(child.exc, ast.Call)
                        and child.exc.args
                        and isinstance(child.exc.args[0], ast.Constant)
                        and isinstance(child.exc.args[0].value, str)
                    ):
                        child.exc.args[0].value = "<execution diagnostic>"
                actual[node.name] = hashlib.sha256(
                    ast.dump(node, include_attributes=False).encode()
                ).hexdigest()
    # Portable execution/AMP and the documented Windows lock-release fix have
    # independent optimizer, accumulation and exact interruption/resume tests.
    execution = {"fit_resumable", "process_lock"}
    assert {name: actual[name] for name in SCIENTIFIC_KERNELS if name not in execution} == {
        k: v for k, v in SCIENTIFIC_KERNELS.items() if k not in execution
    }


@pytest.mark.parametrize("name", ["mr2_e", "mr2_c", "mr2_bi", "m4fc", "mcfend", "mr2_bi_e2e"])
def test_all_workflows_share_each_benchmark_yaml(name, registry, monkeypatch, tmp_path):
    import protograph_fc.workflows as module

    monkeypatch.setattr(module, "build_registry", lambda **kwargs: copy.deepcopy(registry))
    config = load_config(ROOT / "configs/benchmarks" / (name + ".yaml"))
    config["paths"]["run"] = str(tmp_path / "uncreated")
    for cls in WORKFLOWS.values():
        instance = cls(copy.deepcopy(config))
        plan = instance.plan()
        assert plan["benchmark"] == config["benchmark"] and plan["dry_run"]
        assert plan["model_loads"] == plan["downloads"] == 0
        validate_registry(instance.registry)
        assert all(r["benchmark"] == config["benchmark"] for r in instance.registry["runs"])
        assert all(c["seeds"] == list(SEEDS) for c in instance.registry["configurations"])
    assert not (tmp_path / "uncreated").exists()


@pytest.mark.parametrize("name", ["prepare", "train", "evaluate", "analyze", "predict", "deploy"])
@pytest.mark.parametrize("working_directory", ["repository", "script"])
def test_real_entrypoints_accept_only_the_positional_yaml(name, working_directory, tmp_path):
    import shutil

    checkout = tmp_path / "fresh-checkout"
    shutil.copytree(ROOT / "src", checkout / "src")
    shutil.copytree(ROOT / "configs", checkout / "configs")
    shutil.copytree(ROOT / "script", checkout / "script")
    command = (
        [sys.executable, "script/" + name + ".py", "configs/benchmarks/mr2_bi.yaml"]
        if working_directory == "repository"
        else [sys.executable, name + ".py", "../configs/benchmarks/mr2_bi.yaml"]
    )
    process = subprocess.run(
        command,
        cwd=checkout if working_directory == "repository" else checkout / "script",
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if name == "deploy":
        assert process.returncode == 0, process.stderr
        assert "PREFLIGHT_PASSED" in process.stdout and '"device": "cpu"' in process.stdout
    else:
        assert process.returncode == 2, process.stdout + process.stderr
        assert any(
            text in process.stderr
            for text in ["Dataset inputs are missing", "Prepared resources are absent"]
        ), process.stdout + process.stderr
    assert "48 GB" not in process.stderr and "execution.server" not in process.stderr


def test_yaml_inheritance_environment_paths_cycles_and_frozen_science(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIGRAPH_DATA_ROOT", str(tmp_path / "data with spaces"))
    config = load_config(ROOT / "configs/benchmarks/mr2_c.yaml")
    assert config["dataset"]["inputs"]["MR2-C"] == str((ROOT / "data/MR2-C").resolve())
    profile = tmp_path / "experiment.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "extends": str(ROOT / "configs/benchmarks/mr2_e.yaml"),
                "execution": {"experiments": "full_model", "stage": "full"},
                "dataset": {"inputs": {"MR2-E": "${EVIGRAPH_DATA_ROOT}/MR2-E"}},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(profile)
    assert loaded["execution"]["resume"] is True and loaded["execution"]["stage"] == "full"
    assert loaded["dataset"]["inputs"]["MR2-E"] == str(
        (tmp_path / "data with spaces/MR2-E").resolve()
    )
    profile.write_text("extends: experiment.yaml", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular"):
        read_yaml(profile)
    profile.write_text(
        yaml.safe_dump(
            {
                "extends": str(ROOT / "configs/benchmarks/mr2_e.yaml"),
                "protocol": {"retrieval": {"top_k": 8}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="frozen"):
        load_config(profile)


def test_scope_and_pilot_gates_do_not_require_unrelated_benchmarks(registry):
    for benchmark in ("MR2-E", "MR2-C", "MR2-Bi", "M4FC", "MCFEND"):
        scoped = scope_registry(registry, benchmark, "full_model")
        assert len(scoped["configurations"]) == 1 and len(scoped["runs"]) == 5
        assert len(pilot_runs(scoped)) == 1
        assert all(c["benchmark"] == benchmark for c in scoped["configurations"])
        assert len(scope_id(scoped)) == 16
    with pytest.raises(ValueError, match="belong"):
        scope_registry(registry, "MR2-E", ["F02"])
    assert scope_id(scope_registry(registry, "MR2-E")) != scope_id(
        scope_registry(registry, "MR2-C")
    )


def test_registry_rejects_modified_scientific_subset(registry):
    scoped = scope_registry(registry, "MR2-E")
    scoped["configurations"][0]["budget"]["graph_epochs"] = 1
    with pytest.raises(ValueError, match="canonical"):
        validate_registry(scoped)


def test_freeze_rejects_content_mutation_and_excludes_python_caches(tmp_path, monkeypatch):
    from protograph_fc.deployment import freeze
    from protograph_fc.experiments.registry import FROZEN

    metadata = tmp_path / "src/protograph_fc.egg-info/SOURCES.txt"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("generated by editable installation")
    assert metadata not in freeze.source_files(tmp_path)

    source = tmp_path / "script/prepare.py"
    source.parent.mkdir()
    source.write_text("x = 1\n")
    assert source in freeze.source_files(tmp_path)
    cache = source.parent / "__pycache__/cached.py"
    cache.parent.mkdir()
    cache.write_text("generated = True\n")
    assert cache not in freeze.source_files(tmp_path)
    monkeypatch.setattr(freeze, "source_files", lambda root: [source])
    record = {
        "architecture_fingerprint": FROZEN,
        "content_id": fingerprint({"script/prepare.py": freeze.sha(source)}),
        "files": {"script/prepare.py": freeze.sha(source)},
        "frozen_architecture_sources": {},
    }
    manifest = tmp_path / "freeze.json"
    manifest.write_text(json.dumps(record))
    freeze.verify_freeze(tmp_path, manifest)
    source.write_text("x = 2\n")
    with pytest.raises(ValueError, match="changed"):
        freeze.verify_freeze(tmp_path, manifest)


def test_portable_preflight_checks_only_actual_or_explicit_resources(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import shutil
    from protograph_fc.runtime import preflight

    config = load_config(ROOT / "configs/benchmarks/mr2_e.yaml")
    config["paths"] = {k: str(tmp_path / k) for k in config["paths"]}
    config["runtime"]["device"] = "cpu"
    runtime = preflight(config)
    assert runtime.device == "cpu" and runtime.precision == "fp32"
    assert all(Path(p).is_dir() for p in config["paths"].values())
    config["runtime"]["min_free_disk_gb"] = 1
    monkeypatch.setattr(shutil, "disk_usage", lambda root: SimpleNamespace(free=1))
    with pytest.raises(ValueError, match="disk requirement"):
        preflight(config)


def test_runtime_resolves_gpu_workers_and_explicit_vector_cpu_without_allocating_models(
    monkeypatch,
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    import protograph_fc.runtime as module

    monkeypatch.setattr(module, "effective_cpu_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(
            name="mock GPU", total_memory=72 * 1024**3, major=12, minor=0
        ),
    )
    runtime = module.resolve_runtime(
        {"device": "cuda:1", "precision": "fp32", "index_backend": "numpy"}
    )
    assert runtime.vector_search_device == "cuda:1" and runtime.num_workers == 2
    assert runtime.retrieval_batch_size == 32 and runtime.image_batch_size == 16
    assert runtime.text_batch_size == 64 and runtime.text_batch_tokens == 16384
    assert runtime.preparation()["embedding_precision"] == "fp32"
    override = module.resolve_runtime(
        {
            "device": "cuda:1",
            "precision": "fp32",
            "index_backend": "numpy",
            "vector_device": "cpu",
            "num_workers": 0,
            "retrieval_batch_size": 7,
            "text_batch_size": 5,
            "text_batch_tokens": 4096,
        }
    )
    assert override.vector_search_device == "cpu" and override.num_workers == 0
    assert override.retrieval_batch_size == 7
    assert override.text_encoding()["text_batch_size"] == 5
    assert override.text_encoding()["text_batch_tokens"] == 4096


@pytest.mark.parametrize(
    "field,value",
    [
        ("retrieval_batch_size", 0),
        ("retrieval_batch_size", True),
        ("num_workers", -1),
        ("num_workers", True),
        ("vector_device", "invalid"),
        ("text_batch_size", 0),
        ("text_batch_size", True),
        ("text_batch_tokens", -1),
        ("text_batch_tokens", 1.5),
    ],
)
def test_invalid_preparation_runtime_options_fail_before_models(tmp_path, field, value):
    path = tmp_path / "runtime.yaml"
    path.write_text(
        yaml.safe_dump(
            {"extends": str(ROOT / "configs/benchmarks/mr2_c.yaml"), "runtime": {field: value}}
        )
    )
    with pytest.raises(ValueError, match="runtime." + field):
        load_config(path)


def test_interrupted_cache_keeps_exact_pinned_revisions(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from protograph_fc.runtime import initialize_models

    resolved, downloads = [], []

    class API:
        def model_info(self, name, revision=None):
            resolved.append(revision)
            return SimpleNamespace(
                sha="a" * 40 if revision is None else "b" * 40,
                siblings=[
                    SimpleNamespace(rfilename=n)
                    for n in [
                        "config.json",
                        "tokenizer.json",
                        "model.safetensors",
                        "pytorch_model.bin",
                    ]
                ],
            )

    def download(name, revision, **kwargs):
        if kwargs.get("local_files_only"):
            raise OSError("fixture no snapshot yet")
        downloads.append(revision)
        if len(downloads) == 1:
            raise OSError("fixture interrupted weight transfer")
        assert "pytorch_model.bin" not in kwargs["allow_patterns"]
        snapshot = tmp_path / name.replace("/", "_")
        snapshot.mkdir(exist_ok=True)
        for n in ["config.json", "tokenizer.json", "model.safetensors"]:
            (snapshot / n).write_text("{}")
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(HfApi=API, snapshot_download=download)
    )
    config = load_config(ROOT / "configs/benchmarks/mr2_e.yaml")
    config["paths"]["model_cache"] = str(tmp_path / "cache")
    with pytest.raises(ValueError, match="incomplete or unavailable"):
        initialize_models(config)
    pins = (tmp_path / "cache/revisions.json").read_bytes()
    initialize_models(config)
    assert (tmp_path / "cache/revisions.json").read_bytes() == pins
    assert set(downloads) == {"a" * 40} and resolved.count(None) == 3


def test_backup_preserves_finished_command_log_and_all_hashes(tmp_path, monkeypatch, registry):
    import protograph_fc.workflows as module

    config_path = tmp_path / "benchmark.yaml"
    run_root = tmp_path / "fixture-runs"
    backup = tmp_path / "fixture-backup"
    run_root.mkdir()
    config_path.write_text(
        yaml.safe_dump(
            {
                "extends": str(ROOT / "configs/benchmarks/mr2_e.yaml"),
                "paths": {
                    "run": str(run_root),
                    "artifacts": str(tmp_path / "artifacts"),
                    "model_cache": str(tmp_path / "cache"),
                },
                "execution": {"dry_run": False},
                "deploy": {"action": "backup", "backup": str(backup)},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "build_registry", lambda **kwargs: copy.deepcopy(registry))
    execution_root = module.Deploy(load_config(config_path)).root
    execution_root.mkdir(parents=True)
    (execution_root / "preserved.txt").write_text("fixture execution output")
    monkeypatch.setattr(sys, "argv", ["script/deploy.py", str(config_path)])
    module.main("deploy")
    manifest = json.loads((backup / "backup_manifest.json").read_text())
    for relative, sha in manifest["files"].items():
        assert hashlib.sha256((backup / relative).read_bytes()).hexdigest() == sha
    command_log = next((backup / "logs/commands").glob("*.log"))
    assert "COPIED_HASH_VALIDATED" in command_log.read_text()


def test_runtime_selection_reuses_scientific_identity_and_pilot_outputs(registry, monkeypatch):
    import protograph_fc.workflows as module
    from protograph_fc.science.protocol import implementation_fingerprint

    monkeypatch.setattr(module, "build_registry", lambda **kwargs: copy.deepcopy(registry))
    config = load_config(ROOT / "configs/benchmarks/mr2_bi.yaml")
    original = module.Train(config)
    science = implementation_fingerprint()
    config["runtime"].update(device="cpu", precision="fp32", progress=False, offline=True)
    config["execution"].update(stage="pilot", seeds=[44], experiments="full_model")
    config["train"]["until"] = "graph"
    pilot = module.Train(config)
    assert pilot.selected() == ["A06_seed44:graph"]
    assert pilot.root == original.root and implementation_fingerprint() == science
    pilot_config = next(r for r in pilot.registry["runs"] if r["run_id"] == "A06_seed44")
    full_config = next(r for r in original.registry["runs"] if r["run_id"] == "A06_seed44")
    assert pilot_config == full_config
    config["execution"].update(stage="full", seeds=SEEDS)
    assert len(module.Train(config).selected()) == 5


def test_partial_prepare_seals_subset_without_models_or_optional_image_catalog(
    tmp_path, monkeypatch, registry
):
    import protograph_fc.workflows as module
    from protograph_fc.runtime import MODELS
    from protograph_fc.science.datasets import load_manifest_bundle

    records = [
        {
            "source_index": i,
            "split": split,
            "claim": "Observable " + split,
            "task_verdict_prediction": True,
            "verdict_coarse": "true",
            "fc_pub_date": date,
        }
        for i, (split, date) in enumerate(
            [("train", "2020-01-01"), ("val", "2021-01-01"), ("test", "2022-01-01")]
        )
    ]
    raw = tmp_path / "data with spaces.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    profile = tmp_path / "partial.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "extends": str(ROOT / "configs/benchmarks/m4fc.yaml"),
                "dataset": {
                    "inputs": {"M4FC": str(raw), "M4FC_images": None},
                    "m4fc_ris": {"enabled": False},
                },
                "paths": {
                    "artifacts": str(tmp_path / "artifacts"),
                    "run": str(tmp_path / "runs"),
                    "model_cache": str(tmp_path / "cache"),
                },
                "execution": {"limit_per_split": 1, "experiments": "full_model"},
                "runtime": {"device": "cpu", "progress": False},
            }
        ),
        encoding="utf-8",
    )
    requested = []

    def models(config, *, names):
        requested.extend(names)
        return {name: "a" * 40 for name in MODELS}

    monkeypatch.setattr(module, "initialize_models", models)
    monkeypatch.setattr(module, "build_registry", lambda **kwargs: copy.deepcopy(registry))
    workflow = module.Prepare(load_config(profile))
    assert workflow.run()["status"] == "PREPARED_VALIDATED"
    entry = workflow.catalog()["M4FC/source_partitions"]
    protocol, splits = load_manifest_bundle(entry["manifests"])
    assert protocol["scope"] == "subset" and all(len(rows) == 1 for rows in splits.values())
    bound = workflow.bound()
    assert all(r["data_scope"] == "subset" for r in bound["runs"])
    assert requested == []


@pytest.mark.parametrize("name", ["mr2_c", "mr2_bi", "mcfend"])
@pytest.mark.parametrize("progress", [False, True])
def test_prepare_profiles_complete_and_reuse_fixture_resources(
    tmp_path, monkeypatch, registry, name, progress, capsys
):
    import numpy as np
    from PIL import Image
    import protograph_fc.models.encoders as encoders
    import protograph_fc.science.retrieval as retrieval
    import protograph_fc.workflows as module
    from protograph_fc.runtime import MODELS, use_runtime
    from protograph_fc.science.datasets import load_manifest_bundle
    from protograph_fc.science.artifacts import validate_artifact

    config = load_config(ROOT / ("configs/benchmarks/" + name + ".yaml"))
    assert config["prepare"]["action"] == "build"
    assert config["runtime"]["image_batch_size"] == 16
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["runtime"].update(
        device="cpu", precision="fp32", progress=progress, offline=True, image_batch_size=2
    )
    config["execution"]["limit_per_split"] = 20
    config["dataset"]["audit"]["upstream_evidence"] = str(tmp_path / "upstream/provenance.json")
    metadata = tmp_path / "upstream/bge_metadata.json"
    metadata.parent.mkdir()
    metadata.write_text(json.dumps({"model": "BAAI/bge-m3", "revision": "a" * 40}))
    inputs = {}
    for source_name in config["dataset"]["inputs"]:
        source = tmp_path / source_name
        source.mkdir()
        inputs[source_name] = str(source)
        if source_name.startswith("MR2-"):
            evidence = source / "direct"
            evidence.mkdir()
            Image.new("RGB", (8, 8), color="blue").save(evidence / "observation.png")
            (evidence / "direct_annotation.json").write_text(
                json.dumps(
                    {
                        "images_with_captions": [
                            {
                                "image_path": "observation.png",
                                "page_title": "Observation " + source_name,
                                "page_link": "https://publisher.example/" + source_name,
                            }
                        ]
                    }
                )
            )
        for split, size in (("train", 6), ("val", 2), ("test", 2)):
            rows = [
                {
                    "caption": source_name + " distinct " + split + " claim " + str(i),
                    "label": 0,
                    "direct_path": "direct",
                }
                if source_name.startswith("MR2-")
                else {
                    "sample_id": split + str(i),
                    "split": split,
                    "claim_text": "Claim " + split + str(i),
                    "label_id": i % 2,
                    "all_text": "content: Observed context " + split + str(i),
                }
                for i in range(size)
            ]
            if source_name.startswith("MR2-"):
                (source / ("dataset_items_" + split + ".json")).write_text(
                    json.dumps(dict(enumerate(rows)))
                )
            else:
                (source / (split + ".jsonl")).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
    config["dataset"]["inputs"] = inputs
    calls = {"text": 0, "images": 0}

    class TextEncoder(encoders.HashingTextEncoder):
        def __init__(self):
            super().__init__(dimension=1024)

        def encode(self, texts, **kwargs):
            calls["text"] += 1
            return super().encode(texts, **kwargs)

    class AtomEncoder:
        def __init__(self, **kwargs):
            self.text_encoder = TextEncoder()

    class ImageExtractor:
        def __init__(self, **kwargs):
            pass

        def extract_batch(self, paths, **kwargs):
            calls["images"] += 1
            assert len(paths) <= 2
            return [{"vector": np.ones(768, dtype=np.float32).tolist()} for path in paths]

    monkeypatch.setattr(encoders, "AtomEncoder", AtomEncoder)
    monkeypatch.setattr(encoders, "ImageFeatureExtractor", ImageExtractor)
    monkeypatch.setattr(retrieval, "build_text_encoder", lambda config: TextEncoder())
    monkeypatch.setattr(
        module, "initialize_models", lambda config, **kwargs: {model: "a" * 40 for model in MODELS}
    )
    monkeypatch.setattr(module, "build_registry", lambda **kwargs: copy.deepcopy(registry))
    workflow = module.Prepare(config)
    with use_runtime(workflow.runtime):
        result = workflow.run()
        assert result["status"] == "PREPARED_VALIDATED"
        display = capsys.readouterr()
        if progress:
            for split in ("train", "val", "test"):
                assert f"Retrieving {workflow.benchmark} {split}:" in display.err
            for label in (
                "Sealing indexes:",
                "Validating indexes:",
                "Sealing retrieval:",
                "Loading text index:",
            ):
                assert label in display.err
            assert "100%" in display.err and "sample/s" in display.err and "\r" in display.err
            if name.startswith("mr2_"):
                assert "Saving image index:" in display.err
        else:
            assert display.err == ""
        assert set(result["resources"]) == {
            workflow.benchmark + "/" + split for split in workflow.split_protocols()
        }
        for entry in workflow.catalog().values():
            protocol, splits = load_manifest_bundle(entry["manifests"])
            assert protocol["scope"] == "subset"
            validate_artifact(entry["indexes"], kind="indexes")
            validate_artifact(entry["retrieval"], kind="retrieval")
            for split, samples in splits.items():
                with (
                    Path(entry["retrieval"]) / workflow.benchmark / (split + ".jsonl")
                ).open() as handle:
                    rows = [json.loads(line) for line in handle]
                assert [row["sample_id"] for row in rows] == [
                    sample.sample_id for sample in samples
                ]
        completed_calls = copy.deepcopy(calls)
        assert workflow.run()["status"] == "PREPARED_VALIDATED"
        assert calls == completed_calls
        assert f"Retrieving {workflow.benchmark}" not in capsys.readouterr().err


def test_mr2_reviewer_audit_exports_partial_evidence_without_models_training_or_split_changes(
    tmp_path, monkeypatch, registry
):
    import protograph_fc.workflows as module
    from PIL import Image

    config = load_config(ROOT / "configs/benchmarks/mr2_bi.yaml")
    assert config["prepare"]["action"] == "build"
    config["prepare"]["action"] = "audit"
    original_budget = copy.deepcopy(config["train"]["budget"])
    inputs = {}
    for source_index, name in enumerate(("MR2-E", "MR2-C")):
        folder = tmp_path / name
        folder.mkdir()
        inputs[name] = str(folder)
        mapping = {}
        for split in ("train", "val", "test"):
            text = ("Observable " if source_index == 0 else "中文 ") + split
            Image.new("RGB", (8, 8), color="green").save(folder / (split + ".png"))
            (folder / ("dataset_items_" + split + ".json")).write_text(
                json.dumps(
                    {"0": {"caption": text, "label": 0, "image_path": split + ".png"}},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            mapping[split] = [
                {
                    "new_id": 0,
                    "source_id": str(source_index + 1),
                    "source_split": split,
                    "caption": text,
                    "label": 0,
                }
            ]
        (folder / "source_index_map.json").write_text(json.dumps(mapping), encoding="utf-8")
    config["dataset"]["inputs"] = inputs
    config["dataset"]["audit"].update(
        semantic="off",
        official_root=str(tmp_path / "missing-official"),
        upstream_evidence=str(tmp_path / "missing-upstream.json"),
    )
    config["paths"] = {name: str(tmp_path / name) for name in config["paths"]}
    config["runtime"].update(device="cpu", precision="fp32", progress=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Data audit must not initialize models or execute experimental jobs")

    monkeypatch.setattr(module, "initialize_models", forbidden)
    monkeypatch.setattr(module, "execute_job", forbidden)
    monkeypatch.setattr(module, "build_registry", lambda **kwargs: copy.deepcopy(registry))
    before = {
        path: path.read_bytes() for name in inputs.values() for path in Path(name).glob("*.json")
    }
    workflow = module.Prepare(config)
    result = workflow.run()
    assert result["status"] == "PARTIAL" and result["training_started"] is False
    target = Path(result["reports"])
    expected = [
        "official_split_correspondence.json",
        "sample_discrepancies.jsonl",
        "split_class_distribution.json",
        "cross_partition_overlap.json",
        "overlap_groups.jsonl",
        "group_disjoint_split_manifest.json",
        "r1_r4_verification.json",
        "r1_r4_verification.md",
    ]
    assert all((target / name).is_file() for name in expected)
    manifest = json.loads(
        (target / "group_disjoint_split_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "UNVERIFIED" and manifest["assignments"] is None
    verification = json.loads((target / "r1_r4_verification.json").read_text(encoding="utf-8"))
    assert verification["full_reviewer_resolution"] is False
    assert verification["registered_configurations"] == 27 and verification[
        "official_seeds"
    ] == list(SEEDS)
    assert not workflow.catalog_path.exists()
    assert all(path.read_bytes() == content for path, content in before.items())
    assert config["train"]["budget"] == original_budget
    assert workflow.run()["reports"] == result["reports"]


def test_semantic_preparation_uses_text_encoder_api_and_reuses_validated_cache(
    tmp_path, monkeypatch, registry
):
    from types import SimpleNamespace
    import numpy as np
    import protograph_fc.models.encoders as encoders
    import protograph_fc.workflows as module
    from protograph_fc.runtime import resolve_runtime

    config = load_config(ROOT / "configs/benchmarks/mr2_bi.yaml")
    config["paths"] = {name: str(tmp_path / name) for name in config["paths"]}
    config["runtime"].update(device="cpu", precision="fp32", offline=True, progress=False)
    config["dataset"]["audit"]["upstream_evidence"] = str(tmp_path / "upstream/provenance.json")
    metadata = tmp_path / "upstream/bge_metadata.json"
    metadata.parent.mkdir()
    metadata.write_text(json.dumps({"model": "BAAI/bge-m3", "revision": "a" * 40}))
    samples = [
        SimpleNamespace(sample_id="MR2-E::train::one", claim_text="Original\u0085English claim"),
        SimpleNamespace(
            sample_id="MR2-C::test::two", claim_text="\u539f\u59cb\u4e2d\u6587\u58f0\u660e"
        ),
    ]
    calls = []

    class TextEncoder:
        def encode(self, texts, *, show_progress):
            calls.append((texts, show_progress))
            return np.eye(len(texts), 1024, dtype=np.float32)

    class AtomEncoder:
        def __init__(self, **kwargs):
            assert kwargs["model_name"] == "BAAI/bge-m3"
            assert kwargs["revision"] == "a" * 40
            self.text_encoder = TextEncoder()

    monkeypatch.setattr(encoders, "AtomEncoder", AtomEncoder)
    monkeypatch.setattr(
        module, "initialize_models", lambda config, **kwargs: {"BAAI/bge-m3": "a" * 40}
    )
    workflow = object.__new__(module.Prepare)
    workflow.config, workflow.registry = config, registry
    workflow.runtime = resolve_runtime(config["runtime"])
    rules = copy.deepcopy(config["dataset"]["overlap"])
    vectors, provenance = workflow.semantic_vectors(samples, rules)
    assert calls == [([sample.claim_text for sample in samples], False)]
    assert vectors.shape == (2, 1024) and provenance["status"] == "EXECUTED"
    restored, cached = workflow.semantic_vectors(samples, rules)
    np.testing.assert_array_equal(restored, vectors)
    assert cached == provenance and len(calls) == 1


def test_mr2_auto_semantic_audit_reports_actual_memory_shortfall_without_loading_models(
    tmp_path, monkeypatch, registry
):
    from types import SimpleNamespace
    import psutil
    import protograph_fc.workflows as module

    config = load_config(ROOT / "configs/benchmarks/mr2_bi.yaml")
    config["paths"] = {name: str(tmp_path / name) for name in config["paths"]}
    config["runtime"].update(device="cpu", precision="fp32", progress=False)
    config["dataset"]["audit"]["upstream_evidence"] = str(tmp_path / "upstream/provenance.json")
    model_metadata = tmp_path / "upstream/bge_metadata.json"
    model_metadata.parent.mkdir()
    model_metadata.write_text(
        json.dumps(
            {
                "model": "BAAI/bge-m3",
                "revision": "a" * 40,
                "weight_files": [{"file": "pytorch_model.bin", "bytes": 2000}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=1000))
    monkeypatch.setattr(module, "build_registry", lambda **kwargs: copy.deepcopy(registry))

    def forbidden(*args, **kwargs):
        raise AssertionError("Insufficient-memory audit must not download or substitute a model")

    monkeypatch.setattr(module, "initialize_models", forbidden)
    workflow = module.Prepare(config)
    vectors, evidence = workflow.semantic_vectors(
        [], copy.deepcopy(config["dataset"]["overlap"]), allow_partial=True
    )
    assert vectors is None and evidence["status"] == "UNVERIFIED"
    assert evidence["available_memory_bytes"] == 1000 and evidence["fp32_checkpoint_bytes"] == 2000
    assert evidence["weights_downloaded"] is False


def budget_yaml(tmp_path, overrides):
    path = tmp_path / "benchmark.yaml"
    path.write_text(
        yaml.safe_dump(
            {"extends": str(ROOT / "configs/benchmarks/mr2_e.yaml"), "train": {"budget": overrides}}
        ),
        encoding="utf-8",
    )
    return path


def test_yaml_budget_override_changes_registry_identity_and_rejects_old_checkpoint(
    tmp_path, registry
):
    from protograph_fc.workflows import Train
    from protograph_fc.experiments.artifacts import seal_config, validate_config

    configuration = load_config(budget_yaml(tmp_path, {"graph_epochs": 3, "graph_batch_size": 2}))
    workflow = Train(configuration)
    changed = next(r for r in workflow.registry["runs"] if r["run_id"] == "F01_seed13")
    original = next(r for r in registry["runs"] if r["run_id"] == changed["run_id"])
    assert changed["budget"]["graph_epochs"] == 3 and changed["budget"]["graph_batch_size"] == 2
    assert changed["budget"]["verifier_epochs"] == original["budget"]["verifier_epochs"]
    assert changed["configuration_fingerprint"] != original["configuration_fingerprint"]
    assert workflow.plan()["training_budget"] == changed["budget"]
    assert workflow.registry["training_budget_fingerprint"] == fingerprint(changed["budget"])
    validate_registry(workflow.registry)
    sealed = seal_config(
        changed, {"data_scope": "smoke", "dataset_fingerprint": "synthetic-fixture"}
    )
    validate_config(sealed)
    sealed["budget"]["graph_batch_size"] = 64
    with pytest.raises(ValueError, match="changed after freeze"):
        validate_config(sealed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("graph_epochs", 0),
        ("verifier_batch_size", -1),
        ("graph_batch_size", True),
        ("verifier_accumulation", 1.5),
        ("verifier_lr", float("nan")),
        ("weight_decay", -1),
        ("selection", "test_accuracy"),
        ("unknown_field", 2),
    ],
)
def test_invalid_yaml_training_budget_fails_before_initialization(tmp_path, field, value):
    with pytest.raises(ValueError, match="train.budget"):
        load_config(budget_yaml(tmp_path, {field: value}))


@pytest.mark.parametrize("stage", ["graph", "verifier"])
def test_actual_training_entrypoints_receive_resolved_yaml_budget(tmp_path, monkeypatch, stage):
    from types import SimpleNamespace
    from protograph_fc.workflows import Train
    from protograph_fc.experiments import runtime
    from protograph_fc.experiments.artifacts import seal_config

    config = load_config(
        budget_yaml(
            tmp_path,
            {
                "graph_epochs": 3,
                "graph_batch_size": 2,
                "verifier_epochs": 4,
                "verifier_batch_size": 1,
                "verifier_accumulation": 2,
            },
        )
    )
    registered = Train(config).registry
    run = seal_config(
        next(r for r in registered["runs"] if r["run_id"] == "F01_seed13"),
        {"data_scope": "smoke", "dataset_fingerprint": "synthetic-fixture"},
    )

    class FixtureModel:
        text_encoder = SimpleNamespace()

        def to(self, device):
            return self

    captured = {}

    class StopBeforeTraining(RuntimeError):
        pass

    def observe_fit(*args, **kwargs):
        captured.update(kwargs)
        raise StopBeforeTraining("fixture checks arguments without any optimizer execution")

    monkeypatch.setattr(
        runtime,
        "load_data",
        lambda *args: ({"train": [{"sample": {"label_id": 0}}], "val": []}, {}, "fixture-data"),
    )
    monkeypatch.setattr(runtime, "graph_model", lambda *args: FixtureModel())
    monkeypatch.setattr(runtime, "training_class_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime, "verifier_components", lambda *args: (FixtureModel(), None))
    monkeypatch.setattr(
        runtime, "examples", lambda *args: ({"train": [{"label_id": 0}], "val": []}, None)
    )
    monkeypatch.setattr(runtime, "fit", observe_fit)
    with pytest.raises(StopBeforeTraining):
        {"graph": runtime.train_graph, "verifier": runtime.train_verifier}[stage](
            tmp_path / "fixture-run", run
        )
    assert captured["epochs"] == (3 if stage == "graph" else 4)
    assert captured["batch_size"] == (2 if stage == "graph" else 1)
    assert captured["accumulation"] == (1 if stage == "graph" else 2)
