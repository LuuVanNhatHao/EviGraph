"""Shared YAML workflows. Scientific operators live in the models/experiments packages."""

from __future__ import annotations

import argparse
import copy
import contextlib
import json
import sys
import time
import traceback
from pathlib import Path

from .config import (
    ROOT,
    absolute,
    configure_environment,
    load_config,
    portable_path,
    repository_directory,
)
from .runtime import encode_texts, initialize_models, preflight, resource_error, use_runtime
from .science.artifacts import (
    artifact_writer,
    atomic_json,
    file_fingerprint,
    fingerprint,
    validate_artifact,
    write_jsonl,
)
from .science.datasets import load_manifest_bundle, prepare_from_paths, read_records
from .science.protocol import load_protocol
from .experiments.artifacts import read_json, validate_result, validate_resources
from .experiments.orchestration import _Tee, bind_registry, dry_run, execute_job, validate_registry
from .experiments.registry import accounting, build_registry

FULL_MODEL = {"MR2-Bi": "A06", "MR2-E": "F01", "MR2-C": "F02", "M4FC": "F03", "MCFEND": "F04"}


def preparation_request(config):
    """Data choices that must match resources, independent of transfer/runtime policy."""
    if config["benchmark"].startswith("MR2-"):
        return {"MR2_split": config["dataset"]["mr2_split"]}
    if config["benchmark"] != "M4FC":
        return None
    dataset = config["dataset"]
    source = dataset.get("m4fc_source", {})
    ris = dataset.get("m4fc_ris", {})
    return {
        "evaluation_setting": dataset["evaluation_setting"],
        "source": {
            key: source.get(key)
            for key in ("restore_export", "metadata_git_blob", "missing_images")
        },
        "RIS": {
            key: ris.get(key)
            for key in ("enabled", "metadata_git_blob", "max_pages_per_image", "download_images")
        }
        if ris.get("enabled")
        else {"enabled": False},
    }


def scope_registry(registry, benchmark, selection="all"):
    """Select the registered configurations for the requested benchmark."""
    result = copy.deepcopy(registry)
    available = {
        c["experiment_id"] for c in registry["configurations"] if c["benchmark"] == benchmark
    }
    ids = (
        available
        if selection == "all"
        else ({FULL_MODEL[benchmark]} if selection == "full_model" else set(selection))
    )
    if not ids or not ids.issubset(available):
        raise ValueError(
            "Experiment IDs must belong to the selected benchmark: " + str(sorted(available))
        )
    result["configurations"] = [c for c in result["configurations"] if c["experiment_id"] in ids]
    result["runs"] = [r for r in result["runs"] if r["experiment_id"] in ids]
    from .experiments.registry import preparation_id

    resources = {
        "resources:" + c["resource_key"]
        for c in result["configurations"]
        if c["status"] != "BLOCKED"
    }
    preparations = {preparation_id(c) for c in result["configurations"] if c["status"] != "BLOCKED"}
    runs = {r["run_id"] for r in result["runs"]}
    result["jobs"] = [
        j
        for j in result["jobs"]
        if j.get("run_id") in runs
        or j["id"] in resources | preparations
        or (j["id"] == "retrieval_quality" and "A06" in ids)
    ]
    result["scope"] = {"benchmark": benchmark, "experiments": sorted(ids)}
    result["configuration_seed_runs"] = len(result["runs"])
    validate_registry(result)
    return result


def scope_id(registry):
    return fingerprint(sorted(c["experiment_id"] for c in registry["configurations"]))[:16]


def diagnostic_registry(registry, seed):
    """Execute one unchanged A06 intention outside the publication seed matrix."""
    from .experiments.registry import SEEDS

    validate_registry(registry)
    if [c["experiment_id"] for c in registry["configurations"]] != ["A06"]:
        raise ValueError("Diagnostic end-to-end execution is scoped to MR2-Bi A06")
    result = copy.deepcopy(registry)
    source = next(r for r in result["runs"] if r["seed"] == SEEDS[0])
    old_id, new_id = source["run_id"], "A06_seed" + str(seed)
    source.update(
        run_id=new_id, seed=seed, execution_category="diagnostic_e2e", publication_eligible=False
    )
    result["runs"] = [source]
    result["jobs"] = [
        job for job in result["jobs"] if not job.get("run_id") or job["run_id"] == old_id
    ]
    for job in result["jobs"]:
        job["id"] = job["id"].replace(old_id, new_id)
        job["dependencies"] = [key.replace(old_id, new_id) for key in job["dependencies"]]
        if job.get("run_id"):
            job["run_id"] = new_id
    result["diagnostic_execution"] = {
        "category": "diagnostic_e2e",
        "seed": seed,
        "publication_eligible": False,
        "official_seeds": list(SEEDS),
    }
    result["configuration_seed_runs"] = 1
    result["aliases"] = {}
    validate_registry(result)
    return result


class Workflow:
    def __init__(self, config):
        self.config = config
        self.benchmark = config["benchmark"]
        self.execution = config["execution"]
        # Excluding selection fields permits completed-stage reuse when a run is extended.

        profile = fingerprint(
            {
                "budget": config["train"]["budget"],
                "limit_per_split": self.execution["limit_per_split"],
            }
        )[:16]
        self.root = Path(config["paths"]["run"]) / self.benchmark / profile
        self.resource_root = self.root
        self.runtime = preflight(config, create=False)
        self.registry = scope_registry(
            build_registry(
                budget=config["train"]["budget"],
                mr2_split_protocol=config["dataset"]["mr2_split"]["mode"],
            ),
            self.benchmark,
            self.execution["experiments"],
        )
        self.catalog_path = self.resource_root / "catalog.json"
        if (self.benchmark == "M4FC" and config["dataset"].get("m4fc_ris", {}).get("enabled")) or (
            self.benchmark.startswith("MR2-")
            and config["dataset"]["mr2_split"]["mode"] == "legacy_caption_grouped"
        ):
            version = fingerprint(preparation_request(config))[:16]
            self.root = self.resource_root / "protocols" / version
        if self.execution["stage"] == "e2e":
            self.registry = diagnostic_registry(self.registry, self.execution["seeds"][0])
            self.root = self.root / "diagnostics" / ("seed" + str(self.execution["seeds"][0]))

    def catalog(self):
        catalog = read_json(self.catalog_path) if self.catalog_path.exists() else {}
        selected = {
            key: value for key, value in catalog.items() if key.split("/")[0] == self.benchmark
        }
        if self.benchmark == "M4FC" or (
            self.benchmark.startswith("MR2-")
            and self.config["dataset"]["mr2_split"]["mode"] == "legacy_caption_grouped"
        ):
            expected = preparation_request(self.config)
            selected = {
                key: value
                for key, value in selected.items()
                if (Path(value["manifests"]) / "protocol.json").is_file()
                and read_json(Path(value["manifests"]) / "protocol.json").get("data_request")
                == expected
            }
        return selected

    def bound(self):
        if not self.catalog_path.exists():
            raise ValueError(
                "Prepared resources are absent. Run python script/prepare.py "
                + self.config["_config_path"]
            )
        catalog = self.catalog()
        needed = {
            c["resource_key"] for c in self.registry["configurations"] if c["status"] != "BLOCKED"
        }
        if not needed.issubset(catalog):
            raise ValueError(
                "Prepared resources are absent or do not match the YAML data/RIS selection. "
                "Run python script/prepare.py " + self.config["_config_path"]
            )
        self.registry = bind_registry(self.registry, catalog)
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_json(
            self.root / "registries" / (scope_id(self.registry) + ".json"),
            self.registry,
            replace=True,
        )
        return self.registry

    def export_paper(self, *, data_only=False, collect=False):
        from .experiments.paper import export_paper_tables, manuscript_contract

        instances = [self]
        if collect:
            for benchmark, path in manuscript_contract()["benchmark_configs"].items():
                if benchmark == self.benchmark:
                    continue
                config = load_config(ROOT / path)
                config["paths"] = copy.deepcopy(self.config["paths"])
                instances.append(Workflow(config))
        contexts = [
            {
                "benchmark": instance.benchmark,
                "registry": instance.registry,
                "root": instance.root,
                "catalog": instance.catalog(),
                "overlap_rules": instance.config["dataset"]["overlap"],
            }
            for instance in instances
        ]
        output = Path(self.config["paths"]["run"]) / "paper" if collect else self.root / "paper"
        target = export_paper_tables(contexts, output, data_only=data_only)
        return {
            "path": portable_path(target),
            "manifest": portable_path(target / "paper_manifest.json"),
        }

    def initialize(self):
        self.runtime = preflight(self.config)
        self.root.mkdir(parents=True, exist_ok=True)

    def check_inputs(self):
        missing = [
            f"{name}: {path}"
            for name, path in self.config["dataset"]["inputs"].items()
            if path and not Path(path).exists()
        ]
        if missing:
            raise ValueError(
                "Dataset inputs are missing. Place the original datasets at dataset.inputs paths:\n"
                + "\n".join(missing)
            )

    def ensure_resources(self):
        needed = {
            c["resource_key"] for c in self.registry["configurations"] if c["status"] != "BLOCKED"
        }
        if not needed.issubset(self.catalog()):
            config = copy.deepcopy(self.config)
            config["prepare"]["action"] = "build"
            prepare = Prepare(config)
            prepare.run()

    def run_jobs(self, selected, *, allow_training=True):
        if not selected:
            return {"jobs": [], "scope": self.registry["scope"]}
        self.initialize()
        if allow_training:
            self.ensure_resources()
        registry = self.bound()
        plan = dry_run(registry, self.root, selected=selected)
        if not allow_training and any(
            j["status"] != "COMPLETED" and j["kind"] in {"graph_training", "verifier_training"}
            for j in plan["jobs"]
        ):
            raise ValueError(
                "Analysis needs completed model stages. Run python script/train.py "
                + self.config["_config_path"]
            )
        names = set()
        for job in plan["jobs"]:
            if job["status"] in {"BLOCKED", "COMPLETED"}:
                continue
            config = next((r for r in registry["runs"] if r["run_id"] == job.get("run_id")), None)
            if job["id"].startswith("prepare:"):
                from .experiments.registry import preparation_id

                config = next(r for r in registry["runs"] if preparation_id(r) == job["id"])
                if config["mechanisms"]["graph_conditioning"]:
                    names.add("BAAI/bge-m3")
            if job["kind"] in {
                "verifier_training",
                "inference",
                "deletion_evaluation",
                "integrity_inference",
            }:
                names.add("FacebookAI/xlm-roberta-large")
                if config["mechanisms"]["graph_conditioning"] and job["kind"] in {
                    "deletion_evaluation",
                    "integrity_inference",
                }:
                    names.add("BAAI/bge-m3")
                if config["mechanisms"]["claim_images"]:
                    names.add("openai/clip-vit-large-patch14")
        if names:
            initialize_models(self.config, names=sorted(names))
        completed = []
        for job in plan["jobs"]:
            if job["status"] == "BLOCKED":
                continue
            state = execute_job(
                registry,
                self.catalog(),
                self.root,
                job["id"],
                resume=self.execution["resume"],
            )
            completed.append({"job": job["id"], "status": state["status"]})
        return {"jobs": completed, "scope": registry["scope"]}

    def plan(self):
        return {
            "workflow": type(self).__name__.lower(),
            "benchmark": self.benchmark,
            "dry_run": True,
            "scope": self.registry["scope"],
            "global_registration": {"configurations": 27, "seeds": [13, 44, 123, 256, 2024]},
            "selection": accounting(self.registry),
            "paths": self.config["paths"],
            "execution_root": str(self.root),
            "runtime": self.runtime.record(),
            "selected_seeds": self.execution["seeds"],
            "settings": self.config.get(type(self).__name__.lower(), {}),
            "dataset_inputs": self.config["dataset"]["inputs"],
            "training_budget": self.registry["training_budget"],
            "model_loads": 0,
            "downloads": 0,
            "training_started": False,
        }


class Prepare(Workflow):
    def semantic_vectors(self, samples, rules, *, allow_partial=False):
        """Use the existing pinned BGE encoder; partial audit coverage is explicit."""
        import numpy as np
        from .science.protocol import require_immutable_revision

        model = rules["semantic"]["encoder"]
        settings = self.config["dataset"]
        mode = settings["audit"]["semantic"] if allow_partial else "required"
        if mode == "off":
            return None, {
                "status": "UNVERIFIED",
                "reason": "Disabled explicitly in dataset.audit.semantic; no substitute encoder used.",
            }
        supplied = settings.get("semantic_embeddings")
        if supplied:
            document = read_json(supplied)
            if (
                document["sample_ids"] != [s.sample_id for s in samples]
                or document["model"] != model
            ):
                raise ValueError("Semantic embeddings must align with sorted sample IDs and BGE-M3")
            require_immutable_revision(document["revision"])
            expected = rules["semantic"]["revision"]
            if expected != "SERVER_REQUIRED_PIN" and document["revision"] != expected:
                raise ValueError("Semantic embedding revision differs from the pinned model")
            rules["semantic"]["revision"] = document["revision"]
            vectors = np.asarray(document["vectors"], dtype=np.float32)
            if vectors.shape != (len(samples), 1024) or not np.isfinite(vectors).all():
                raise ValueError(
                    "BGE-M3 vectors must have shape [audited samples, 1024] and finite values"
                )
            return vectors, {
                "model": model,
                "revision": document["revision"],
                "source": "supplied_embeddings",
                "file_sha256": file_fingerprint(supplied),
                "status": "EXECUTED",
                "encoder_execution_independently_verified": False,
            }
        metadata = {}
        cached = Path(settings["audit"]["upstream_evidence"]).parent / "bge_metadata.json"
        if cached.is_file():
            metadata = read_json(cached)
        requested = self.config["runtime"]["model_revisions"].get(model)
        pins = Path(self.config["paths"]["model_cache"]) / "revisions.json"
        if pins.is_file():
            requested = requested or read_json(pins).get(model)
        if not metadata or (requested and metadata.get("revision") != requested):
            try:
                if self.config["runtime"]["offline"]:
                    raise ValueError("Model metadata is unavailable offline")
                from huggingface_hub import HfApi

                info = HfApi().model_info(model, revision=requested, files_metadata=True)
                metadata = {
                    "model": model,
                    "revision": info.sha,
                    "weight_files": [
                        {"file": f.rfilename, "bytes": f.size}
                        for f in info.siblings
                        if f.rfilename in {"model.safetensors", "pytorch_model.bin"}
                    ],
                }
            except Exception as exc:
                if mode == "auto":
                    return None, {
                        "status": "UNVERIFIED",
                        "model": model,
                        "reason": "Cannot verify model metadata/cache: " + str(exc),
                    }
        revision = requested or metadata.get("revision") or rules["semantic"]["revision"]
        if revision != "SERVER_REQUIRED_PIN":
            require_immutable_revision(revision)
        cache_key = fingerprint(
            {
                "samples": [(s.sample_id, s.claim_text) for s in samples],
                "model": model,
                "revision": revision,
                "implementation": self.registry["implementation_fingerprint"],
                "text_inference": self.runtime.text_encoding(),
            }
        )
        cache = (
            Path(self.config["paths"]["artifacts"])
            / "reviewer_audit/semantic_cache"
            / (cache_key + ".npz")
        )
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as data:
                provenance = json.loads(str(data["provenance"].item()))
                vectors = data["vectors"]
            if (
                provenance["sample_ids"] != [s.sample_id for s in samples]
                or provenance["revision"] != revision
            ):
                raise ValueError("Cached BGE vectors have incompatible sample/model identity")
            if vectors.shape != (len(samples), 1024) or not np.isfinite(vectors).all():
                raise ValueError("Cached BGE vectors have invalid dimensions or nonfinite values")
            rules["semantic"]["revision"] = revision
            print("Reusing validated BGE-M3 vector cache: " + portable_path(cache), flush=True)
            return vectors, {
                **provenance,
                "file_sha256": file_fingerprint(cache),
            }
        if mode == "auto":
            import psutil
            import torch

            available = (
                torch.cuda.mem_get_info(self.runtime.device)[0]
                if self.runtime.device_type == "cuda"
                else psutil.virtual_memory().available
            )
            sizes = [f["bytes"] for f in metadata.get("weight_files", []) if f.get("bytes")]
            minimum = min(sizes) if sizes else None
            if minimum is None or available < minimum:
                return None, {
                    "status": "UNVERIFIED",
                    "model": model,
                    "revision": revision,
                    "reason": "Available memory is below the fp32 checkpoint size, or the actual model size is unknown. Use adequate hardware, cached/supplied BGE vectors, or explicit semantic: required; thresholds/model are unchanged.",
                    "device": self.runtime.device,
                    "available_memory_bytes": available,
                    "fp32_checkpoint_bytes": minimum,
                    "weights_downloaded": False,
                }
        try:
            from .models.encoders import AtomEncoder

            revisions = initialize_models(self.config, names=(model,))
            revision = revisions[model]
            rules["semantic"]["revision"] = revision
            encoder = AtomEncoder(
                model_name=model, revision=revision, dimension=1024, device=self.runtime.device
            )
            vectors = np.asarray(
                encode_texts(
                    encoder.text_encoder,
                    [s.claim_text for s in samples],
                    show_progress=self.runtime.progress,
                    desc="Encoding overlap claims",
                    runtime=self.runtime,
                ),
                dtype=np.float32,
            )
            if vectors.shape != (len(samples), 1024) or not np.isfinite(vectors).all():
                raise ValueError("BGE-M3 vectors must be finite and have shape [samples, 1024]")
            provenance = {
                "status": "EXECUTED",
                "source": "BGE-M3",
                "model": model,
                "revision": revision,
                "sample_ids": [s.sample_id for s in samples],
                "runtime": self.runtime.record(),
                "embedding_precision": "fp32",
                "text_encoding": getattr(encoder.text_encoder, "encoding_stats", None),
                "encoder_execution_independently_verified": True,
            }
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".partial")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, vectors=vectors, provenance=json.dumps(provenance))
            temporary.replace(cache)
            return vectors, {**provenance, "file_sha256": file_fingerprint(cache)}
        except Exception as exc:
            if not allow_partial:
                raise
            return None, {
                "status": "UNVERIFIED",
                "model": model,
                "revision": revision,
                "reason": resource_error(exc),
            }

    def audit(self):
        from .science.datasets import (
            mr2_audit_inputs,
            audit_mr2_correspondence,
            mr2_distributions,
            mr2_upstream_evidence,
        )
        from .science.overlap import (
            audit_overlap,
            group_disjoint_splits,
            retrieved_document_overlap,
            verify_overlap_thresholds,
        )
        from .science.protocol import implementation_fingerprint
        from .experiments.recovery import process_lock

        if not self.benchmark.startswith("MR2-"):
            raise ValueError(
                "prepare.action: audit is the MR2 R1/R4 audit; choose a MR2 benchmark YAML"
            )
        dataset = self.config["dataset"]
        settings = dataset["audit"]
        with process_lock(self.resource_root / "control/preparation.lock"):
            inputs, input_provenance = mr2_audit_inputs(
                dataset["inputs"],
                archive=settings.get("archive"),
                artifact_root=self.config["paths"]["artifacts"],
                progress=self.runtime.progress,
            )
            protocol = load_protocol(
                self.config["protocol"], self.benchmark, evaluation_variant="source_partitions"
            )
            samples, ledger, correspondence = audit_mr2_correspondence(
                protocol,
                inputs,
                official_root=settings.get("official_root"),
                progress=self.runtime.progress,
            )
            samples.sort(key=lambda s: s.sample_id)
            print(
                json.dumps(
                    {
                        "observed_MR2_records": len(ledger),
                        "retained_for_overlap": len(samples),
                        "official_snapshot_available": bool(
                            correspondence["official_snapshot_files"]
                        ),
                    }
                ),
                flush=True,
            )
            rules = copy.deepcopy(dataset["overlap"])
            vectors, semantic = (
                self.semantic_vectors(samples, rules, allow_partial=True)
                if samples
                else (None, {"status": "UNVERIFIED", "reason": "No local MR2 inputs"})
            )
            annotations = (
                read_records(dataset["overlap_annotations"])
                if dataset.get("overlap_annotations")
                else []
            )
            groups, overlap = audit_overlap(
                samples, rules, embeddings=vectors, annotations=annotations
            )
            overlap["semantic_provenance"] = semantic
            overlap["retrieved_document_diagnostic"] = retrieved_document_overlap(ledger)
            pairs = (
                read_records(dataset["calibration_pairs"])
                if dataset.get("calibration_pairs")
                else None
            )
            thresholds = verify_overlap_thresholds(pairs, samples, vectors, rules)
            disjoint = {
                "status": "UNVERIFIED",
                "assignments": None,
                "reason": "A complete BGE-M3 semantic scan is required before publishing semantic-group-disjoint assignments.",
                "source_partitions_modified": False,
                "independent_training_required": True,
            }
            if samples and vectors is not None:
                assigned, assignment = group_disjoint_splits(samples, groups, rules)
                disjoint = {
                    **assignment,
                    "status": "VERIFIED",
                    "protocol": "semantic_group_disjoint",
                    "source_partitions_modified": False,
                    "independent_training_required": True,
                    "verified_event_disjoint": False,
                    "counts": {split: len(rows) for split, rows in assigned.items()},
                    "semantic_provenance": semantic,
                }
            upstream = mr2_upstream_evidence(settings.get("upstream_evidence"))
            correspondence["input_provenance"] = input_provenance
            correspondence["upstream_evidence"] = upstream
            correspondence["historical_count_discrepancy"] = {
                "reported_in_literature": 14700,
                "observed_local": len(ledger) if inputs else None,
                "difference": 14700 - len(ledger) if inputs else None,
                "attributed_to_verified_missing_or_excluded_official_IDs": None,
                "status": "PARTIAL" if inputs else "UNVERIFIED",
                "explanation": "The local count is measured; causal allocation of a historical count difference requires full official release IDs. Numeric index holes and the CJK/Latin export rule do not prove which records differ or why.",
            }
            data_status = (
                "VERIFIED"
                if samples and len(samples) == len(ledger)
                else ("PARTIAL" if ledger else "UNVERIFIED")
            )
            image_status = data_status if not overlap["missing_image_ids"] else "PARTIAL"
            requirements = [
                (
                    "R1.official_sample_ID_split_label_correspondence",
                    "PARTIAL" if correspondence["official_snapshot_files"] else "UNVERIFIED",
                    "Full official release snapshot/origin must be established independently; available comparisons are in the sample ledger.",
                ),
                (
                    "R1.local_identity_and_split_map",
                    data_status if not correspondence["local_issue_counts"] else "PARTIAL",
                    "Original/local IDs, exclusions, duplicates and declared reassignment are traced per sample.",
                ),
                (
                    "R1.language_assignment",
                    "PARTIAL" if ledger else "UNVERIFIED",
                    "CJK/Latin-rule adherence is measured; it does not authenticate official Twitter/Weibo language membership.",
                ),
                (
                    "R1.split_class_distributions",
                    data_status,
                    "Counts are measured on the observed local corpus, not copied from published tables.",
                ),
                (
                    "R1.14700_vs_local_count_explanation",
                    "PARTIAL" if ledger else "UNVERIFIED",
                    "The measured difference is known; missing official IDs prevent causal attribution.",
                ),
                (
                    "R1.main_official_partitions",
                    "PARTIAL" if ledger else "UNVERIFIED",
                    "Local source partitions remain unchanged; official origin is not inferred from a reconstructed map.",
                ),
                (
                    "R1.prior_work_comparability",
                    "PARTIAL" if upstream.get("prior_work") else "UNVERIFIED",
                    "Published protocols/inputs differ or exact ID alignment is unknown; no published scores are imported.",
                ),
                (
                    "R4.exact_normalized_text",
                    data_status,
                    "All direct duplicate pairs are counted once; pair and affected-sample denominators are explicit.",
                ),
                (
                    "R4.image_SHA256",
                    image_status,
                    "Actual available claim images are hashed; missing coverage is retained.",
                ),
                (
                    "R4.perceptual_images",
                    image_status if not overlap["invalid_images"] else "PARTIAL",
                    "64-bit DCT pHash uses the resolved YAML distance cutoff; counts remain observed-data measurements.",
                ),
                (
                    "R4.semantic_paraphrases",
                    "PARTIAL" if vectors is not None else "UNVERIFIED",
                    "BGE cosine matches are candidate paraphrases, not independently verified duplicate/event labels.",
                ),
                (
                    "R4.cross_lingual_duplicates",
                    "PARTIAL" if vectors is not None else "UNVERIFIED",
                    "Cross-lingual semantic candidates require independent validation; language heuristics are disclosed.",
                ),
                (
                    "R4.verified_repeated_events",
                    "UNVERIFIED",
                    "Provided IDs and operational overlap components are not authenticated event identities.",
                ),
                (
                    "R4.shared_fact_checking_documents",
                    "PARTIAL"
                    if overlap["signals"].get("shared_fact_check_document")
                    else "UNVERIFIED",
                    "Declared fact-check sources are separate from shared retrieved URLs; absence of provenance is not zero leakage.",
                ),
                (
                    "R4.independent_threshold_validation",
                    thresholds["status"],
                    "Only independent human development pairs qualify; test IDs and auto-generated labels are rejected.",
                ),
                (
                    "R4.semantic_group_disjoint_manifest",
                    disjoint["status"],
                    disjoint.get(
                        "reason",
                        "Separate operational-group protocol; main partitions unchanged; no event-disjoint claim.",
                    ),
                ),
            ]
            verification = {
                "schema_version": "mr2-r1-r4-audit-v1",
                "category": "reviewer_data_audit_only",
                "status": "PARTIAL" if ledger else "UNVERIFIED",
                "full_reviewer_resolution": False,
                "model_training_started": False,
                "main_partitions_modified": False,
                "official_seeds": [13, 44, 123, 256, 2024],
                "registered_configurations": 27,
                "requirements": [
                    {"requirement": name, "status": status, "evidence": evidence}
                    for name, status, evidence in requirements
                ],
                "semantic_execution": semantic,
                "threshold_validation": thresholds,
                "prior_work": upstream.get("prior_work", []),
                "rules": rules,
                "implementation_fingerprint": implementation_fingerprint(),
            }
            import hashlib

            semantic_identity = {
                k: semantic.get(k) for k in ("status", "model", "revision", "source", "file_sha256")
            }
            semantic_identity["vectors_sha256"] = (
                hashlib.sha256(vectors.tobytes()).hexdigest() if vectors is not None else None
            )
            identity = fingerprint(
                {
                    "correspondence": correspondence,
                    "rules": rules,
                    "semantic": semantic_identity,
                    "implementation": verification["implementation_fingerprint"],
                    "calibration_pairs": pairs,
                }
            )
            target = (
                Path(self.config["paths"]["artifacts"])
                / "reviewer_audit"
                / self.benchmark
                / identity[:24]
            )
            if target.exists():
                validate_artifact(target, kind="mr2_reviewer_audit", identity=identity)
            else:
                with artifact_writer(
                    target,
                    kind="mr2_reviewer_audit",
                    identity=identity,
                    dependencies={
                        "input": fingerprint(correspondence),
                        "implementation": verification["implementation_fingerprint"],
                    },
                ) as stage:
                    atomic_json(stage / "official_split_correspondence.json", correspondence)
                    write_jsonl(
                        stage / "sample_discrepancies.jsonl",
                        [*ledger, *(correspondence["official_missing_samples"] or [])],
                    )
                    atomic_json(
                        stage / "split_class_distribution.json",
                        {
                            "status": data_status,
                            "populations": mr2_distributions(ledger) if ledger else None,
                        },
                    )
                    atomic_json(stage / "cross_partition_overlap.json", overlap)
                    write_jsonl(
                        stage / "overlap_groups.jsonl",
                        [
                            {
                                **group,
                                "semantic_complete": vectors is not None,
                                "verified_event_identity": False,
                            }
                            for group in groups
                        ],
                    )
                    atomic_json(stage / "group_disjoint_split_manifest.json", disjoint)
                    atomic_json(stage / "r1_r4_verification.json", verification)
                    lines = [
                        "# MR2 R1/R4 verification",
                        "",
                        "Overall: **"
                        + verification["status"]
                        + "**. Full reviewer resolution: **not established**.",
                        "No model training was started. Main source partitions are unchanged.",
                        "",
                        "## R1: observed corpus",
                        "",
                        "| Population | Train | Val | Test | Total |",
                        "|---|---:|---:|---:|---:|",
                    ]
                    distributions = mr2_distributions(ledger)
                    for name, counts in distributions.items():
                        lines.append(
                            "| "
                            + name
                            + " | "
                            + " | ".join(
                                str(counts[s]["observed"]) for s in ("train", "val", "test", "all")
                            )
                            + " |"
                        )
                    gap = correspondence["historical_count_discrepancy"]
                    lines.extend(
                        [
                            "",
                            f"Literature reference: {gap['reported_in_literature']}; measured local records: {gap['observed_local']}; difference: {gap['difference']}.",
                            "This arithmetic is not a verified explanation for missing official sample IDs. Index-map holes are candidates only.",
                            "Language subsets use the disclosed CJK/Latin export heuristic; official platform membership remains unverified.",
                            "",
                            "## R4: direct cross-partition overlaps",
                            "",
                            "Counts below are unique sample pairs per signal, not inferred event identities.",
                            "",
                            "| Partition pair | Exact text | SHA-256 image | pHash candidate | Semantic | Cross-lingual |",
                            "|---|---:|---:|---:|---:|---:|",
                        ]
                    )
                    for pair, details in overlap["cross_partition"].items():
                        values = [
                            details["signals"][s]["pair_count"]
                            for s in (
                                "exact_normalized_text",
                                "exact_image_sha256",
                                "perceptual_image",
                                "semantic_near_duplicate",
                                "cross_lingual_semantic_candidate",
                            )
                        ]
                        lines.append(
                            "| "
                            + pair
                            + " | "
                            + " | ".join("UNVERIFIED" if v is None else str(v) for v in values)
                            + " |"
                        )
                    lines.extend(
                        [
                            "",
                            "See cross_partition_overlap.json for pair denominators, affected-sample ratios and missing coverage.",
                            "Semantic status: "
                            + semantic["status"]
                            + ". "
                            + semantic.get("reason", ""),
                            "",
                            "## Requirement evidence",
                            "",
                            "| Requirement | Status | Evidence |",
                            "|---|---|---|",
                        ]
                    )
                    lines.extend(
                        "| " + r["requirement"] + " | " + r["status"] + " | " + r["evidence"] + " |"
                        for r in verification["requirements"]
                    )
                    lines.extend(["", "## Prior-work protocol compatibility", ""])
                    lines.extend(
                        "- "
                        + p["name"]
                        + ": "
                        + p["comparison_status"]
                        + ". "
                        + p["reason"]
                        + " [Source]("
                        + p["source"]
                        + ")."
                        for p in verification["prior_work"]
                    )
                    (stage / "r1_r4_verification.md").write_text(
                        "\n".join(lines) + "\n", encoding="utf-8"
                    )
            atomic_json(
                self.root / "reviewer_audit.json",
                {
                    "path": portable_path(target),
                    "identity": identity,
                    "status": verification["status"],
                },
                replace=True,
            )
            return {
                "status": verification["status"],
                "reports": portable_path(target),
                "samples": len(ledger),
                "semantic_status": semantic["status"],
                "full_reviewer_resolution": False,
                "training_started": False,
            }

    def split_protocols(self):
        declared = self.config["prepare"]["split_protocols"]
        return (
            sorted(
                {
                    c["split_protocol"]
                    for c in self.registry["configurations"]
                    if c["status"] != "BLOCKED"
                }
            )
            if declared == "auto"
            else declared
        )

    def run(self):
        self.initialize()
        from .experiments.recovery import process_lock
        from .science.retrieval import build_index, retrieve_bundle, training_corpus

        action = self.config["prepare"]["action"]
        if action == "audit":
            return self.audit()
        if action == "validate":
            catalog = self.catalog()
            for split in self.split_protocols():
                if self.benchmark + "/" + split not in catalog:
                    raise ValueError(
                        "Prepared resources do not match the YAML; run python script/prepare.py "
                        + self.config["_config_path"]
                    )
                validate_resources(
                    catalog[self.benchmark + "/" + split],
                    benchmark=self.benchmark,
                    split_protocol=split,
                )
            return {"status": "VALIDATED", "benchmark": self.benchmark}
        if action == "calibrate":
            from .science.overlap import calibrate_semantic_threshold

            result = calibrate_semantic_threshold(
                read_records(self.config["dataset"]["calibration_pairs"])
            )
            result["selection_partition"] = "development"
            atomic_json(self.root / "overlap_calibration.json", result)
            return result
        self.check_inputs()
        revisions = initialize_models(self.config, names=())
        protocol = copy.deepcopy(self.config["protocol"])
        if self.benchmark == "M4FC" or self.benchmark.startswith("MR2-"):
            protocol["benchmarks"][self.benchmark]["data_request"] = preparation_request(
                self.config
            )
        for encoder in protocol["encoders"].values():
            encoder["revision"] = revisions[encoder["model"]]
        for role in ("dense_encoder", "image_encoder"):
            encoder = protocol["retrieval"][role]
            encoder["revision"] = revisions[encoder["model"]]
        protocol = load_protocol(protocol, self.benchmark)
        dataset = self.config["dataset"]
        inputs = dict(dataset["inputs"])
        if dataset.get("correspondence"):
            inputs["correspondence"] = dataset["correspondence"]
        action = self.config["prepare"]["action"]
        if action not in {"build", "validate", "overlap", "calibrate"}:
            raise ValueError("prepare.action must be build, validate, overlap, or calibrate")
        artifacts = self.config["paths"]["artifacts"]
        self.root.mkdir(parents=True, exist_ok=True)
        with process_lock(self.resource_root / "control/preparation.lock"):
            catalog = read_json(self.catalog_path) if self.catalog_path.exists() else {}
            main_split = protocol["evaluation_variant"]
            key = self.benchmark + "/" + main_split
            # Manifests are rebuilt deterministically from raw inputs; existing
            # identical sealed stages are validated and reused by their writers.
            manifests = prepare_from_paths(
                protocol,
                inputs,
                artifact_root=artifacts,
                evaluation_setting=dataset["evaluation_setting"],
                limit_per_split=self.execution["limit_per_split"],
                scope="subset" if self.execution["limit_per_split"] is not None else "full",
                m4fc_source=dataset.get("m4fc_source"),
                m4fc_ris=dataset.get("m4fc_ris"),
                offline=self.config["runtime"]["offline"],
                progress=self.runtime.progress,
                workers=self.runtime.num_workers,
            )
            bound_protocol, splits = load_manifest_bundle(manifests)
            entries = {main_split: (manifests, bound_protocol, splits)}
            if (
                (self.benchmark.startswith("MR2-") and bound_protocol["scope"] == "full")
                or action == "overlap"
                or "semantic_group_disjoint" in self.split_protocols()
            ):
                from .science.overlap import publish_overlap

                rules = copy.deepcopy(dataset["overlap"])
                rules["semantic"]["revision"] = revisions[rules["semantic"]["encoder"]]
                samples = sorted(
                    [s for rows in splits.values() for s in rows], key=lambda s: s.sample_id
                )
                embeddings, provenance = self.semantic_vectors(samples, rules)
                audit, disjoint = publish_overlap(
                    bound_protocol,
                    samples,
                    rules,
                    artifact_root=artifacts,
                    embeddings=embeddings,
                    embedding_provenance=provenance,
                    regroup="semantic_group_disjoint" in self.split_protocols(),
                    annotations=read_records(dataset["overlap_annotations"])
                    if dataset.get("overlap_annotations")
                    else [],
                    calibration_pairs=read_records(dataset["calibration_pairs"])
                    if dataset.get("calibration_pairs")
                    else [],
                )
                catalog.setdefault(key, {})["overlap_audit"] = portable_path(
                    audit / "audit_report.json"
                )
                from .experiments.paper import manuscript_contract

                catalog[key]["threshold_provenance"] = dataset.get("threshold_provenance") or {
                    "selection_partition": "predeclared_manuscript",
                    "manuscript_sha256": manuscript_contract()["manuscript_sha256"],
                    "rules_fingerprint": fingerprint(rules),
                    "empirical_validation": "see threshold_validation in the sealed overlap report",
                }
                catalog[key]["event_definition"] = dataset.get("event_definition")
                if disjoint:
                    p, s = load_manifest_bundle(disjoint)
                    entries["semantic_group_disjoint"] = (disjoint, p, s)
            for split in self.split_protocols():
                manifests, bound_protocol, splits = entries[split]
                documents = training_corpus(
                    [s for rows in splits.values() for s in rows], bound_protocol
                )
                names = set()
                if any(d["text"] for d in documents):
                    names.add("BAAI/bge-m3")
                if any(d["image_path"] for d in documents):
                    names.add("openai/clip-vit-large-patch14")
                if names:
                    initialize_models(self.config, names=sorted(names))
                indexes = build_index(
                    [s for rows in splits.values() for s in rows],
                    bound_protocol,
                    artifact_root=artifacts,
                    image_batch_size=self.config["runtime"]["image_batch_size"],
                )
                retrieval = retrieve_bundle(manifests, indexes, artifact_root=artifacts)
                key = self.benchmark + "/" + split
                catalog[key] = {
                    **catalog.get(key, {}),
                    "manifests": portable_path(manifests),
                    "indexes": portable_path(indexes),
                    "retrieval": portable_path(retrieval),
                    "data_scope": bound_protocol["scope"],
                    "source_coverage": bound_protocol.get("source_coverage"),
                    "RIS": bound_protocol.get("RIS"),
                }
                validate_resources(catalog[key], benchmark=self.benchmark, split_protocol=split)
            atomic_json(self.catalog_path, catalog, replace=True)
            return {
                "status": "PREPARED_VALIDATED",
                "resources": [self.benchmark + "/" + split for split in self.split_protocols()],
                "data_scopes": {
                    self.benchmark + "/" + name: value[1]["scope"]
                    for name, value in entries.items()
                    if name in self.split_protocols()
                },
                "source_coverage": bound_protocol.get("source_coverage"),
                "RIS": bound_protocol.get("RIS"),
                "paper_data": self.export_paper(data_only=True),
            }


class Train(Workflow):
    def selected(self):
        from .experiments.registry import pilot_runs

        runs = (
            set(pilot_runs(self.registry, seed=self.execution["seeds"][0]))
            if self.execution["stage"] == "pilot"
            else {
                r["run_id"]
                for r in self.registry["runs"]
                if r["status"] != "BLOCKED" and r["seed"] in self.execution["seeds"]
            }
        )
        stage = self.config["train"]["until"]
        return [
            r + ":" + stage
            for r in sorted(runs)
            if stage not in {"graph", "features"}
            or next(c for c in self.registry["runs"] if c["run_id"] == r)["mechanisms"][
                "graph_conditioning"
            ]
        ]

    def run(self):
        selected = self.selected()
        if not selected:
            return {"status": "BLOCKED_NO_IMPLEMENTED_RUNS", "scope": self.registry["scope"]}
        return self.run_jobs(selected)

    def plan(self):
        return {
            **super().plan(),
            "execution_plan": dry_run(self.registry, self.root, selected=self.selected()),
        }


class Evaluate(Workflow):
    def run(self):
        from .experiments.reporting import compare_results, generate_tables

        settings = self.config["evaluate"]
        if settings["action"] == "paper":
            return {"status": "PAPER_EXPORT", **self.export_paper(collect=True)}
        registry = self.bound()
        if self.execution["stage"] == "e2e":
            if settings["action"] not in {"tables", "validate"}:
                raise ValueError(
                    "Diagnostic end-to-end evaluation reports one run; paired comparisons require official runs"
                )
            results = [
                validate_result(
                    self.root / "runs" / run["run_id"],
                    allow_subset=self.execution["limit_per_split"] is not None,
                    allow_diagnostic=True,
                )
                for run in registry["runs"]
            ]
            summary = {
                "category": "diagnostic_e2e",
                "publication_eligible": False,
                "seed": self.execution["seeds"][0],
                "runs": [
                    {"run_id": result["run_id"], "metrics": result["metrics"]} for result in results
                ],
                "statistics": "single-run metrics only; no five-seed aggregates or confidence intervals",
            }
            from .experiments.recovery import publish_json_once

            publish_json_once(
                self.root / "statistics" / ("e2e-" + fingerprint(summary)[:16] + ".json"), summary
            )
            return {**summary, "paper_tables": self.export_paper()}
        subset = self.execution["limit_per_split"] is not None or any(
            run.get("data_scope") == "subset"
            for run in registry["runs"]
            if run["status"] != "BLOCKED"
        )
        if subset and settings["action"] in {"tables", "validate"}:
            results = [
                validate_result(self.root / "runs" / r["run_id"], allow_subset=True)
                for r in registry["runs"]
                if r["status"] != "BLOCKED"
                and r["seed"] in self.execution["seeds"]
                and (self.root / "runs" / r["run_id"] / "result.json").exists()
            ]
            if not results:
                raise ValueError(
                    "No completed debug-subset results; run the selected train stages through finalize first."
                )
            summary = {
                "category": "debug_subset",
                "publication_eligible": False,
                "runs": [{"run_id": r["run_id"], "metrics": r["metrics"]} for r in results],
            }
            from .experiments.recovery import publish_json_once

            publish_json_once(
                self.root / "statistics" / ("subset-" + fingerprint(summary)[:16] + ".json"),
                summary,
            )
            return {**summary, "paper_tables": self.export_paper()}
        if settings["action"] == "tables":
            sources = {
                r["run_id"]: file_fingerprint(self.root / "runs" / r["run_id"] / "result.json")
                for r in registry["runs"]
                if (self.root / "runs" / r["run_id"] / "result.json").exists()
            }
            identity = fingerprint({"registry": registry, "results": sources})
            target = self.root / "statistics" / scope_id(registry) / identity[:24]
            if target.exists():
                validate_artifact(target, kind="statistics", identity=identity)
                return {**read_json(target / "summary.json"), "paper_tables": self.export_paper()}
            with artifact_writer(
                target, kind="statistics", identity=identity, dependencies=sources
            ) as stage:
                result = generate_tables(registry, self.root, stage / "tables")
                atomic_json(stage / "summary.json", result)
            return {**result, "path": str(target), "paper_tables": self.export_paper()}
        if settings["action"] == "validate":
            return {
                "validated": [
                    validate_result(self.root / "runs" / r["run_id"])["run_id"]
                    for r in registry["runs"]
                    if r["status"] != "BLOCKED" and r["seed"] in self.execution["seeds"]
                ]
            }
        if settings["action"] == "compare":

            def paths(eid):
                return [
                    self.root / "runs" / r["run_id"]
                    for r in registry["runs"]
                    if r["experiment_id"] == eid
                ]

            result = compare_results(
                paths(settings["left"]),
                paths(settings["right"]),
                level=settings["level"],
                repetitions=settings["repetitions"],
                groups=read_json(self.config["dataset"]["groups"])
                if self.config["dataset"].get("groups")
                else None,
            )
            atomic_json(
                self.root / "statistics" / (settings["left"] + "_" + settings["right"] + ".json"),
                result,
            )
            return result
        raise ValueError("evaluate.action must be tables, validate, compare, or paper")


class Analyze(Workflow):
    def run(self):
        settings = self.config["analyze"]
        action = settings["action"]
        if action == "registered":
            selected = [
                j["id"]
                for j in self.registry["jobs"]
                if j["kind"] in settings["kinds"]
                and (
                    not j.get("run_id")
                    or next(r for r in self.registry["runs"] if r["run_id"] == j["run_id"])["seed"]
                    in self.execution["seeds"]
                )
            ]
            if not selected:
                return {"status": "NO_REGISTERED_ANALYSIS_JOBS", "scope": self.registry["scope"]}
            result = self.run_jobs(selected, allow_training=False)
            return {**result, "paper_tables": self.export_paper()}
        if action == "annotate":
            self.initialize()
            from .experiments.analysis import execute_retrieval

            self.bound()
            initialize_models(self.config, names=("BAAI/bge-m3", "openai/clip-vit-large-patch14"))
            key = (
                self.benchmark
                + "/"
                + (
                    self.config["dataset"]["mr2_split"]["mode"]
                    if self.benchmark.startswith("MR2-")
                    else "source_partitions"
                )
            )
            execute_retrieval(
                self.root / "annotations" / self.benchmark,
                self.catalog()[key],
                size=settings["annotation_size"],
                seed=settings["annotation_seed"],
                diagnostic=self.execution["stage"] == "e2e",
            )
            return {"status": "AWAITING_INDEPENDENT_HUMAN_ANNOTATIONS"}
        if action in {"agreement", "adjudicate"}:
            from .experiments.retrieval_evaluation import agreement, retrieval_metrics

            paths = {k: absolute(v, ROOT) for k, v in settings.get("files", {}).items()}
            if action == "agreement":
                result = agreement(
                    read_records(paths["annotator_a"]), read_records(paths["annotator_b"])
                )
            else:
                private = read_json(paths["private_key"])
                if "top_k" not in private:
                    raise ValueError(
                        "Annotation key lacks its recorded evidence K; regenerate the annotation package for the current protocol"
                    )
                result = retrieval_metrics(
                    private["private_key"],
                    read_records(paths["annotations"]),
                    selected_sample_ids=private["selected_sample_ids"],
                    k=private["top_k"],
                    eligible_claims_by_channel=private["eligible_claims_by_channel"],
                )
            atomic_json(paths["output"], result)
            return result
        raise ValueError("Unknown analyze.action")


class Predict(Workflow):
    def run(self):
        self.initialize()
        from .experiments.runtime import load_system
        from .science.retrieval import CanonicalRetriever
        from .schemas import UnifiedSample

        registry = self.bound()
        settings = self.config["predict"]
        run = next(r for r in registry["runs"] if r["run_id"] == settings["run_id"])
        validate_result(
            self.root / "runs" / run["run_id"], allow_subset=run["data_scope"] == "subset"
        )
        initialize_models(self.config)
        system, _, protocol = load_system(self.root, run)
        retriever = CanonicalRetriever(self.catalog()[run["resource_key"]]["indexes"], protocol)
        rows = []
        for raw in read_records(absolute(settings["input"], ROOT)):
            sample = UnifiedSample.model_validate(raw)
            if sample.dataset != self.benchmark:
                raise ValueError("Prediction sample must belong to the configured benchmark")
            hits = retriever.search_sample(sample)
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    **system(sample, hits),
                    "retained_evidence": hits,
                    "checkpoint_run": run["run_id"],
                    "configuration_fingerprint": run["configuration_fingerprint"],
                    "protocol_fingerprint": protocol["fingerprint"],
                    "trace_schema": "evigraph-decision-trace-v1",
                }
            )
        output = Path(absolute(settings["output"], ROOT))
        output.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(output, rows)
        return {"predictions": len(rows), "path": str(output), "checkpoint_run": run["run_id"]}


class Deploy(Workflow):
    def run(self):
        from .deployment.freeze import create_freeze, git_hygiene, verify_freeze

        settings = self.config["deploy"]
        action = settings["action"]
        if action == "verify":
            record = verify_freeze(ROOT)
            return {
                "status": record["status"],
                "content_id": record["content_id"],
                "git": git_hygiene(ROOT),
            }
        if action == "freeze":
            record = create_freeze(ROOT)
            atomic_json(ROOT / "phase04_freeze.json", record, replace=True)
            return {"content_id": record["content_id"], "results_prepopulated": False}
        self.initialize()
        if action == "check":
            return {
                "status": "PREFLIGHT_PASSED",
                "runtime": self.runtime.record(),
                "execution_root": str(self.root),
                "cached_model_pins": read_json(
                    Path(self.config["paths"]["model_cache"]) / "revisions.json"
                )
                if (Path(self.config["paths"]["model_cache"]) / "revisions.json").exists()
                else {},
                "training_started": False,
            }
        if action == "cache":
            return {"models": initialize_models(self.config), "training_started": False}
        if action == "backup":
            import shutil
            from .experiments.recovery import process_lock

            destination = Path(absolute(settings["backup"], ROOT))
            if (
                destination == self.root
                or destination.is_relative_to(self.root)
                or self.root.is_relative_to(destination)
            ):
                raise ValueError("Backup must be a separate, non-overlapping directory")
            with (
                process_lock(self.root / "control/execution.lock"),
                process_lock(self.root / "control/preparation.lock"),
            ):
                shutil.copytree(
                    self.root,
                    destination,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.lock"),
                )
                files = {
                    p.relative_to(self.root).as_posix(): file_fingerprint(p)
                    for p in self.root.rglob("*")
                    if p.is_file() and p.suffix != ".lock"
                }
                if any(file_fingerprint(destination / name) != sha for name, sha in files.items()):
                    raise ValueError("Backup hash validation failed")
                atomic_json(
                    destination / "backup_manifest.json",
                    {"files": files, "source": str(self.root)},
                    replace=True,
                )
            return {
                "status": "COPIED_HASH_VALIDATED",
                "path": str(destination),
                "files": len(files),
            }
        raise ValueError("Unknown deploy.action")


WORKFLOWS = {c.__name__.lower(): c for c in (Prepare, Train, Evaluate, Analyze, Predict, Deploy)}


def main(workflow):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="EviGraph " + workflow + ": python script/" + workflow + ".py BENCHMARK.yaml"
    )
    parser.add_argument("config", help="Benchmark YAML, optionally extending a shared profile")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        configure_environment(config)
        instance = WORKFLOWS[workflow](config)
        if config["execution"]["dry_run"]:
            with repository_directory():
                print(json.dumps(instance.plan(), indent=2, ensure_ascii=False, default=str))
            return
        log = instance.root / "logs" / "commands" / (workflow + "." + str(time.time_ns()) + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with (
            repository_directory(),
            use_runtime(instance.runtime),
            log.open("x", encoding="utf-8", buffering=1) as capture,
        ):
            with (
                contextlib.redirect_stdout(_Tee(sys.stdout, capture)),
                contextlib.redirect_stderr(_Tee(sys.stderr, capture)),
            ):
                try:
                    resolved = {k: v for k, v in config.items() if k != "_config_path"}
                    print(
                        json.dumps(
                            {
                                "resolved_configuration_fingerprint": fingerprint(resolved),
                                "runtime": instance.runtime.record(),
                                "execution_root": str(instance.root),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    result = instance.run()
                    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
                except BaseException:
                    traceback.print_exc()
                    raise
        if workflow == "deploy" and config["deploy"]["action"] == "backup":
            # The backup command's own log closes after the copy. Include its
            # complete final output and refresh its manifest entry afterwards.
            import shutil

            destination = Path(result["path"])
            relative = log.relative_to(instance.root).as_posix()
            shutil.copy2(log, destination / relative)
            document = read_json(destination / "backup_manifest.json")
            document["files"][relative] = file_fingerprint(log)
            if file_fingerprint(destination / relative) != document["files"][relative]:
                raise ValueError("Final backup command log differs")
            atomic_json(destination / "backup_manifest.json", document, replace=True)
    except Exception as exc:
        parser.exit(2, f"{workflow}: {resource_error(exc)}\n")
