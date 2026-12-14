"""Dependency-aware, serialized execution with retained failures and content seals."""

from __future__ import annotations

import copy
import contextlib
import json
import sys
import traceback
from pathlib import Path

from protograph_fc.config import training_budget, portable_path

from protograph_fc.science.artifacts import atomic_json, file_fingerprint, fingerprint
from .artifacts import finalize_result, read_json, seal_config, validate_config, validate_resources
from .registry import FROZEN, implementation_hash
from .registry import SEEDS, preparation_id, configurations
from .recovery import TrainingInterrupted, process_lock, publish_json_once


def validate_registry(registry):
    if (
        registry["frozen_architecture_fingerprint"] != FROZEN
        or registry["implementation_fingerprint"] != implementation_hash()
    ):
        raise ValueError("Registry implementation identity changed")
    runs = registry["runs"]
    configs = registry["configurations"]
    budget = training_budget(registry["training_budget"])
    if registry.get("training_budget_fingerprint") != fingerprint(budget):
        raise ValueError("Registered YAML training budget changed")
    canonical = {
        c["experiment_id"]: c
        for c in configurations(
            budget=budget, mr2_split_protocol=registry.get("mr2_main_split_protocol")
        )
    }
    ids = [c["experiment_id"] for c in configs]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(c != canonical.get(c["experiment_id"]) for c in configs)
    ):
        raise ValueError("Expected distinct configurations from the canonical 27-entry matrix")
    diagnostic = registry.get("diagnostic_execution")
    if diagnostic is not None and (
        diagnostic.get("category") != "diagnostic_e2e"
        or diagnostic.get("publication_eligible") is not False
        or diagnostic.get("official_seeds") != list(SEEDS)
        or type(diagnostic.get("seed")) is not int
        or not 0 <= diagnostic["seed"] < 2**32
        or ids != ["A06"]
    ):
        raise ValueError("Invalid isolated diagnostic execution")
    execution_seeds = (diagnostic["seed"],) if diagnostic is not None else SEEDS
    expected = {(c["experiment_id"], seed) for c in configs for seed in execution_seeds}
    if {(r["experiment_id"], r["seed"]) for r in runs} != expected:
        raise ValueError("Run membership differs from its registered configuration/seed expansion")
    by_id = {c["experiment_id"]: c for c in configs}
    for run in runs:
        if diagnostic is not None and (
            run.get("execution_category") != "diagnostic_e2e"
            or run.get("publication_eligible") is not False
        ):
            raise ValueError("Diagnostic runs must remain explicitly non-publication artifacts")
        if diagnostic is None and run.get("execution_category") == "diagnostic_e2e":
            raise ValueError("Diagnostic execution cannot enter the canonical seed expansion")
        scientific = by_id[run["experiment_id"]]
        if any(
            run.get(key) != value
            for key, value in scientific.items()
            if key not in {"seeds", "status", "block_reason"}
        ):
            raise ValueError("Run scientific settings differ from their canonical registration")
    for config in configs:
        actual = [r["seed"] for r in runs if r["experiment_id"] == config["experiment_id"]]
        if config["seeds"] != list(SEEDS) or sorted(actual) != sorted(execution_seeds):
            raise ValueError("Every configuration requires exactly the five canonical seeds")
    if len({r["run_id"] for r in runs}) != len(runs) or len(runs) != len(configs) * len(
        execution_seeds
    ):
        raise ValueError("Invalid base run expansion")
    jobs = {j["id"]: j for j in registry["jobs"]}
    if len(jobs) != len(registry["jobs"]):
        raise ValueError("Duplicate job IDs")
    visiting, done = set(), set()

    def visit(key):
        if key in visiting or key not in jobs:
            raise ValueError("Missing/cyclic job dependency")
        if key in done:
            return
        visiting.add(key)
        for parent in jobs[key]["dependencies"]:
            visit(parent)
        visiting.remove(key)
        done.add(key)

    for key in jobs:
        visit(key)
    return jobs


def bind_registry(registry, catalog, *, experiments=None, permit_fixture=False):
    validate_registry(registry)
    registry = copy.deepcopy(registry)
    selected = set(
        experiments
        or [c["experiment_id"] for c in registry["configurations"] if c["status"] != "BLOCKED"]
    )
    available = {c["experiment_id"] for c in registry["configurations"]}
    if not selected.issubset(available):
        raise ValueError("Unknown experiment selection")
    bindings = {}
    for c in registry["configurations"]:
        if c["experiment_id"] not in selected or c["status"] == "BLOCKED":
            continue
        key = c["resource_key"]
        if key not in bindings:
            protocol, _, bindings[key] = validate_resources(
                catalog[key],
                benchmark=c["benchmark"],
                split_protocol=c["split_protocol"],
                permit_fixture=permit_fixture,
            )
            if protocol["task"] != c["task"]:
                raise ValueError("Explicit benchmark-task identity mismatch")
    for i, run in enumerate(registry["runs"]):
        if run["resource_key"] in bindings and run["status"] != "BLOCKED":
            registry["runs"][i] = seal_config(run, bindings[run["resource_key"]])
    registry["resource_bindings"] = bindings
    for job in registry["jobs"]:
        if job["kind"] != "filtered_test_inference":
            continue
        run = next(r for r in registry["runs"] if r["run_id"] == job["run_id"])
        version = overlap_analysis_version(catalog.get(run["resource_key"], {}))
        if version:
            job["analysis_version"] = version
            job["id"] = run["run_id"] + ":" + version + ":filtered_test_inference"
    registry["binding_scope"] = (
        "synthetic_fixture"
        if permit_fixture
        else "full_sources"
        if all(b["data_scope"] == "full" for b in bindings.values())
        else "subset_sources"
    )
    return registry


def overlap_analysis_version(entry):
    """Human-review changes version analysis outputs without invalidating model fits."""
    if not entry.get("overlap_audit"):
        return None
    return fingerprint(
        {
            "audit_sha256": file_fingerprint(entry["overlap_audit"]),
            "threshold_provenance": entry.get("threshold_provenance"),
            "event_definition": entry.get("event_definition"),
        }
    )[:24]


def state_path(root, job_id):
    return Path(root) / "job_state" / (fingerprint(job_id)[:24] + ".json")


def validate_job_state(root, job, registry):
    state = read_json(state_path(root, job["id"]))
    if (
        state["status"] != "COMPLETED"
        or state["job_id"] != job["id"]
        or state.get("job_fingerprint") != job_identity(registry, job)
    ):
        raise ValueError("Dependency not completed under this exact registry")
    for path, expected in state["outputs"].items():
        if file_fingerprint(path) != expected:
            raise ValueError("Dependency output changed: " + path)
    from protograph_fc.science.artifacts import validate_artifact

    for artifact in state.get("artifacts", []):
        validate_artifact(artifact["path"], kind=artifact["kind"], identity=artifact["identity"])
    return state


def job_identity(registry, job):
    """Unrelated resource bindings can be added without retraining valid jobs."""
    if job["id"].startswith("resources:") or job["id"] == "retrieval_quality":
        key = (
            job["id"].removeprefix("resources:")
            if job["id"].startswith("resources:")
            else "MR2-Bi/" + registry.get("mr2_main_split_protocol", "source_partitions")
        )
        dependency = registry.get("resource_bindings", {}).get(key)
    elif job["id"].startswith("prepare:"):
        config = next(
            r
            for r in registry["runs"]
            if preparation_id(r) == job["id"] and r["binding_status"] == "BOUND"
        )
        dependency = {
            "binding": registry["resource_bindings"][config["resource_key"]],
            "mechanisms": config["mechanisms"],
        }
    else:
        config = next(r for r in registry["runs"] if r["run_id"] == job.get("run_id"))
        dependency = config["configuration_fingerprint"]
    return fingerprint(
        {
            "job": job,
            "dependency": dependency,
            "implementation": registry["implementation_fingerprint"],
        }
    )


def dry_run(registry, root, *, selected=None):
    jobs = validate_registry(registry)
    keys = set(selected or jobs)

    def include_parents(key):
        if key not in jobs:
            raise ValueError("Unknown job: " + key)
        for parent in jobs[key]["dependencies"]:
            if parent not in keys:
                keys.add(parent)
                include_parents(parent)

    for key in list(keys):
        include_parents(key)
    result = []
    for job in registry["jobs"]:
        if job["id"] not in keys:
            continue
        path = state_path(root, job["id"])
        status = job["status"]
        if path.exists():
            state = read_json(path)
            status = state["status"]
            if status == "COMPLETED":
                validate_job_state(root, job, registry)
        result.append(
            {
                **job,
                "status": status,
                "binding": next(
                    (
                        r["binding_status"]
                        for r in registry["runs"]
                        if r["run_id"] == job.get("run_id")
                    ),
                    None,
                ),
            }
        )
    return {"dry_run": True, "jobs": result, "launches": 0, "model_loads": 0, "downloads": 0}


class _Tee:
    def __init__(self, original, capture):
        self.original, self.capture = original, capture

    def write(self, value):
        self.original.write(value)
        self.capture.write(value)
        self.capture.flush()
        return len(value)

    def flush(self):
        self.original.flush()
        self.capture.flush()


def _dispatch_job(registry, catalog, root, job):
    from . import runtime

    job_id = job["id"]
    config = next((r for r in registry["runs"] if r["run_id"] == job.get("run_id")), None)
    if job_id.startswith("resources:"):
        key = job_id.removeprefix("resources:")
        benchmark, split = key.split("/")
        _, _, binding = validate_resources(catalog[key], benchmark=benchmark, split_protocol=split)
        if binding != registry["resource_bindings"][key]:
            raise ValueError("Catalog resources differ from the bound registry")
        publish_json_once(root / "resources" / (fingerprint(key)[:16] + ".json"), binding)
    elif job_id == "retrieval_quality":
        from .analysis import execute_retrieval

        execute_retrieval(
            root,
            catalog["MR2-Bi/" + registry.get("mr2_main_split_protocol", "source_partitions")],
            diagnostic=bool(registry.get("diagnostic_execution")),
        )
    elif job_id.startswith("prepare:"):
        config = next(
            r
            for r in registry["runs"]
            if preparation_id(r) == job_id and r["binding_status"] == "BOUND"
        )
        validate_config(config)
        runtime.prepare_data(root, config, catalog[config["resource_key"]])
    else:
        validate_config(config)
        stage = job_id.split(":")[-1]
        actions = {
            "graph": runtime.train_graph,
            "features": runtime.export_features,
            "verifier": runtime.train_verifier,
            "infer": runtime.infer,
        }
        if stage in actions:
            actions[stage](root, config)
        elif stage == "finalize":
            data, _, _ = runtime.load_data(root, config)
            _, dependency = runtime.examples(root, config, data)
            finalize_result(
                root / "runs" / config["run_id"],
                config,
                expected_ids=[r["sample"]["sample_id"] for r in data["test"]],
                graph_dependency=dependency,
            )
        else:
            from .analysis import execute_analysis

            entry = {
                **catalog[config["resource_key"]],
                "_analysis_version": job.get("analysis_version"),
            }
            execute_analysis(root, config, entry, stage)
    return config


def _job_outputs(root, job, config):
    from . import runtime
    from protograph_fc.science.artifacts import validate_artifact

    jid = job["id"]
    artifact_paths, files = [], []
    if jid.startswith("resources:"):
        files = [root / "resources" / (fingerprint(jid.removeprefix("resources:"))[:16] + ".json")]
    elif jid.startswith("prepare:"):
        artifact_paths = [(runtime.prepared_path(root, config), "experimental_data")]
    elif jid.split(":")[-1] in {"graph", "features", "verifier"}:
        stage = jid.split(":")[-1]
        artifact_paths = [
            (
                root / "runs" / config["run_id"] / stage,
                {"graph": "graph_fit", "features": "graph_features", "verifier": "verifier_fit"}[
                    stage
                ],
            )
        ]
    elif jid.endswith(":infer"):
        directory = root / "runs" / config["run_id"]
        files = [directory / "system_predictions.jsonl", directory / "verifier_predictions.jsonl"]
        if config["mechanisms"]["graph_conditioning"]:
            files.append(directory / "graph_predictions.jsonl")
    elif jid.endswith(":finalize"):
        files = [
            root / "runs" / config["run_id"] / name for name in ("result.json", "metrics.json")
        ]
    else:
        directory = (
            root / "analyses" / config["run_id"]
            if config
            else root / "analyses/retrieval_annotation"
        )
        files = [p for p in directory.rglob("*") if p.is_file()]
    artifacts = []
    for path, kind in artifact_paths:
        record = validate_artifact(path, kind=kind)
        artifacts.append(
            {"path": portable_path(path), "kind": kind, "identity": record["identity"]}
        )
        files.append(path / "_artifact.json")
    return {portable_path(p): file_fingerprint(p) for p in files}, artifacts


def execute_job(registry, catalog, root, job_id, *, resume=True):

    jobs = validate_registry(registry)
    if job_id not in jobs or jobs[job_id]["status"] == "BLOCKED":
        raise ValueError("Unknown/blocked job")
    job = jobs[job_id]
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    from protograph_fc.runtime import current_runtime

    environment = current_runtime().record()
    with process_lock(root / "control/execution.lock"):
        for parent in job["dependencies"]:
            validate_job_state(root, jobs[parent], registry)
        state_file = state_path(root, job_id)
        previous = read_json(state_file) if state_file.exists() else None
        if previous and previous["status"] == "COMPLETED":
            return validate_job_state(root, job, registry)
        if previous:
            if not resume:
                raise ValueError(
                    "An incomplete attempt exists; inspect it and rerun the same YAML with execution.resume: true"
                )
            if previous.get("job_fingerprint") != job_identity(registry, job):
                raise ValueError("Cannot resume incompatible configuration/data/code")
            publish_json_once(
                root
                / "job_state/history"
                / fingerprint(job_id)[:24]
                / f"attempt_{previous['attempt']}.json",
                previous,
            )
        attempt = previous["attempt"] + 1 if previous else 1
        state = {
            "schema_version": "evigraph-job-state-v4",
            "job_id": job_id,
            "job_fingerprint": job_identity(registry, job),
            "registry_fingerprint": fingerprint(registry),
            "attempt": attempt,
            "status": "RUNNING",
            "environment": environment,
            "execution_fingerprint": fingerprint(
                {
                    "configuration": job_identity(registry, job),
                    "runtime": environment["runtime_fingerprint"],
                }
            ),
            "outputs": {},
            "artifacts": [],
        }
        atomic_json(state_file, state, replace=True)
        log = root / "logs" / fingerprint(job_id)[:24] / f"attempt_{attempt}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            with (
                log.open("x", encoding="utf-8") as capture,
                contextlib.redirect_stdout(_Tee(sys.stdout, capture)),
                contextlib.redirect_stderr(_Tee(sys.stderr, capture)),
            ):
                print(
                    json.dumps({"job_id": job_id, "attempt": attempt, "resume": bool(previous)}),
                    flush=True,
                )
                config = _dispatch_job(registry, catalog, root, job)
                outputs, artifacts = _job_outputs(root, job, config)
                if not outputs:
                    raise ValueError("Execution produced no validated artifact")
                state.update(status="COMPLETED", outputs=outputs, artifacts=artifacts, log=str(log))
        except BaseException as exc:
            with log.open("a", encoding="utf-8") as capture:
                capture.write(traceback.format_exc())
            state.update(
                status="FAILED",
                error_type=type(exc).__name__,
                reason=str(exc),
                interrupted=isinstance(exc, (TrainingInterrupted, KeyboardInterrupt, SystemExit)),
                recovery="Use execution.resume: true under the same freeze/config/data; completed stages are validated and reused",
                log=str(log),
            )
            atomic_json(state_file, state, replace=True)
            raise
        atomic_json(state_file, state, replace=True)
        return state
