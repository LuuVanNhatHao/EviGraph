"""Manuscript tables generated from validated resources and primary run artifacts."""

from __future__ import annotations

import collections
import json
from pathlib import Path

from protograph_fc.config import ROOT, read_yaml, portable_path
from protograph_fc.science.artifacts import (
    atomic_json,
    artifact_writer,
    file_fingerprint,
    fingerprint,
    validate_artifact,
)
from protograph_fc.science.datasets import read_records
from .artifacts import validate_result, validate_resources, read_json
from .generalization import language_slices
from .reporting import _write_table, aggregate_experiment
from .statistics import SEEDS, classification_metrics


def manuscript_contract():
    return read_yaml(ROOT / "configs/paper.yaml")


def _path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _metrics(values):
    result = {k: values[k] for k in ("accuracy", "macro_f1")}
    report = values["classification_report"]
    names = ("NR", "R", "U") if "2" in report else ("class_0", "class_1")
    for c, name in enumerate(names):
        if str(c) in report:
            result["f1_" + name] = report[str(c)]["f1-score"]
    return result


def _result_scope(result):
    return {
        "data_scope": result["configuration"]["data_scope"],
        "result_category": result["category"],
        "publication_eligible": result["publication_eligible"],
    }


def _display_rows(table, rows):
    """Round presentation fields only; numeric columns retain full precision."""
    result = []
    for source in rows:
        row = dict(source)
        for metric in ("accuracy", "macro_f1", "f1_NR", "f1_R", "f1_U"):
            if metric + "_mean" in row:
                row[metric + "_display"] = (
                    f"{100 * row[metric + '_mean']:.2f} ± {100 * row[metric + '_sample_sd']:.2f}"
                )
            elif metric in row:
                row[metric + "_display"] = f"{100 * row[metric]:.2f}"
        if isinstance(row.get("delta_macro_f1"), (float, int)):
            row["delta_macro_f1_display"] = f"{100 * row['delta_macro_f1']:+.2f}"
        if table == "Table8" and isinstance(row.get("flip3"), (float, int)):
            row["top1_drop_display"] = f"{100 * row['top1_drop']:.1f}"
            row["top3_drop_display"] = f"{100 * row['top3_drop']:.1f}"
            row["flip3_display"] = (
                f"{100 * row['flip3']:.1f} [{100 * row['flip3_ci_low']:.2f}, {100 * row['flip3_ci_high']:.2f}]"
            )
            row["normalized_deletion_auc_display"] = f"{row['normalized_deletion_auc']:.3f}"
        result.append(row)
    return result


def _resource_tables(context, contract):
    benchmark, catalog = context["benchmark"], context.get("catalog", {})
    main = next(
        (
            c["resource_key"]
            for c in context["registry"]["configurations"]
            if c["benchmark"] == benchmark and not c["experiment_id"].startswith(("E", "G"))
        ),
        None,
    )
    if main not in catalog:
        return (
            {
                "Table1": [{"benchmark": benchmark, "status": "PENDING_PREPARATION"}],
                "TableA3": [{"benchmark": benchmark, "status": "PENDING_PREPARATION"}],
            },
            {},
            [],
        )
    entry = catalog[main]
    protocol, splits, _ = validate_resources(
        entry,
        benchmark=benchmark,
        split_protocol=main.split("/", 1)[1],
        permit_fixture=context.get("allow_fixture", False),
    )
    manifests = _path(entry["manifests"])
    index = _path(entry["indexes"])
    stats = read_json(index / "index_stats.json")
    counts = [len(splits[s]) for s in ("train", "val", "test")]
    distributions = {
        s: {
            "classes": dict(collections.Counter(x.label_id for x in rows)),
            "languages": dict(collections.Counter(x.language for x in rows)),
        }
        for s, rows in splits.items()
    }
    train_ids = {s.sample_id for s in splits["train"]}
    observed = collections.Counter()
    with (index / "doc_store.jsonl").open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            observed["documents"] += 1
            observed["text_documents"] += bool(doc["text"])
            observed["image_documents"] += bool(doc["image_path"])
            external = doc["provenance"]["origin"] == "independent_external_document"
            observed["external_documents"] += external
            owners = set(doc.get("sample_ids", []))
            if not owners.issubset(train_ids):
                raise ValueError("Corpus owner does not belong to the bound training manifest")
            if benchmark == "M4FC" and external and not owners:
                raise ValueError("M4FC RIS documents require retained training owners")
    for field in ("documents", "text_documents", "image_documents"):
        if observed[field] != stats[field]:
            raise ValueError("Index statistics disagree with document-store contents: " + field)
    if observed["external_documents"] != stats["independent_documents"]:
        raise ValueError("External-origin counts disagree with the document store")
    identity = {
        "resource_key": main,
        "data_scope": protocol["scope"],
        "protocol_fingerprint": protocol["fingerprint"],
        "manifest_fingerprints": protocol["manifest_fingerprints"],
        "membership_fingerprint": stats["membership_fingerprint"],
        "source_coverage": protocol.get("source_coverage"),
        "class_language_distributions": distributions,
        "encoder_revisions": protocol["encoders"],
        "retrieval_top_k": protocol["retrieval"]["top_k"],
    }
    sources = [
        {"path": portable_path(p), "sha256": file_fingerprint(p)}
        for p in (
            index / "index_stats.json",
            index / "doc_store.jsonl",
            index / "index_contract.json",
            manifests / "manifest_report.json",
        )
    ]
    return (
        {
            "Table1": [
                {
                    "benchmark": benchmark,
                    "train": counts[0],
                    "val": counts[1],
                    "test": counts[2],
                    "split_protocol": main.split("/", 1)[1],
                    "data_scope": protocol["scope"],
                    "status": "VERIFIED_CURRENT_SNAPSHOT",
                    "matches_manuscript_counts": counts
                    == contract["reference_partition_counts"][benchmark],
                    "historical_run_identity": "UNVERIFIED",
                }
            ],
            "TableA3": [
                {
                    "benchmark": benchmark,
                    "total_documents": stats["documents"],
                    "textual_documents": stats["text_documents"],
                    "visual_documents": stats["image_documents"],
                    "RIS_derived_web_documents": observed["external_documents"]
                    if benchmark == "M4FC" and protocol.get("RIS", {}).get("enabled")
                    else 0,
                    "external_origin_documents": observed["external_documents"],
                    "data_scope": protocol["scope"],
                    "status": "VERIFIED_CURRENT_SNAPSHOT",
                }
            ],
            "TableA4": [
                {
                    "benchmark": benchmark,
                    "status": "DECLARED_RULES_NOT_CALIBRATION",
                    "phash_bits": 64,
                    "phash_max_distance": context.get("overlap_rules", {})
                    .get("phash", {})
                    .get("max_hamming_distance"),
                    "semantic_cosine": context.get("overlap_rules", {})
                    .get("semantic", {})
                    .get("cosine_threshold"),
                    "cross_lingual_cosine": context.get("overlap_rules", {})
                    .get("semantic", {})
                    .get("cross_lingual_cosine_threshold"),
                    "event_candidate_cosine": context.get("overlap_rules", {})
                    .get("event", {})
                    .get("cosine_threshold"),
                    "human_validation": "see sealed overlap audit; missing annotations remain UNVERIFIED",
                }
            ],
        },
        {"protocol": protocol, "splits": splits, "identity": identity},
        sources,
    )


def _prediction_rows(context, spec, results):
    rows = []
    experiments = spec.get("experiments", [])
    for run in context["registry"]["runs"]:
        if run["benchmark"] != context["benchmark"] or run["experiment_id"] not in experiments:
            continue
        result = results.get(run["run_id"])
        base = {
            "experiment": run["experiment_id"],
            "benchmark": run["benchmark"],
            "run_id": run["run_id"],
            "seed": run["seed"],
        }
        if not result:
            rows.append(
                {**base, "status": "BLOCKED" if run["status"] == "BLOCKED" else "PENDING_RUN"}
            )
            continue
        level = spec.get("prediction_level", "full_system")
        if level not in result["metrics"]:
            rows.append({**base, "status": "UNAVAILABLE_PREDICTION_LEVEL", "level": level})
            continue
        rows.append(
            {
                **base,
                **_metrics(result["metrics"][level]),
                "level": level,
                "status": "VALIDATED",
                **_result_scope(result),
                "configured_data_complete": result["configuration"]["data_scope"] == "full",
                "official_benchmark_comparability": "UNVERIFIED"
                if result["configuration"]["data_scope"] == "full"
                else "NOT_FULL_BENCHMARK_SUBSET",
                "reported_scope": "subset_only"
                if result["configuration"]["data_scope"] == "subset"
                else "configured_protocol",
            }
        )
    return rows


def _validated_analysis(context, run_id, kind):
    path = Path(context["root"]) / "analyses" / run_id / kind / "analysis.json"
    if kind == "filtered_tests":
        from .orchestration import overlap_analysis_version

        run = next(r for r in context["registry"]["runs"] if r["run_id"] == run_id)
        version = overlap_analysis_version(context.get("catalog", {}).get(run["resource_key"], {}))
        if version:
            path = (
                Path(context["root"])
                / "analyses"
                / run_id
                / "filtered_revisions"
                / version
                / kind
                / "analysis.json"
            )
    if not path.exists():
        return None
    artifact = read_json(path)
    if artifact["status"] != "COMPLETED":
        return artifact
    allowed = {"canonical_evigraph", "debug_subset", "diagnostic_e2e"}
    if context.get("allow_fixture"):
        allowed.add("synthetic_fixture")
    if artifact["category"] not in allowed:
        raise ValueError("Analysis has an invalid execution category")
    if portable_path(_path(artifact["primary"])) not in artifact["files"]:
        raise ValueError("Analysis primary data are absent from its file manifest")
    for name, expected in artifact["files"].items():
        if file_fingerprint(_path(name)) != expected:
            raise ValueError("Primary analysis file changed")
    for source in artifact["sources"]:
        if source["kind"] == "validated_result":
            validate_result(
                _path(source["path"]),
                allow_subset=True,
                allow_diagnostic=True,
                allow_fixture=context.get("allow_fixture", False),
            )
            if file_fingerprint(_path(source["path"]) / "result.json") != source["result_sha256"]:
                raise ValueError("Analysis references a changed result")
    artifact["export_sources"] = [{"path": portable_path(path), "sha256": file_fingerprint(path)}]
    artifact["export_sources"].extend(
        {"path": p, "sha256": h} for p, h in artifact["files"].items()
    )
    return artifact


def export_paper_tables(contexts, output, *, data_only=False):
    """Export observed data and results; unavailable manuscript rows remain blank."""
    output = Path(output)
    contract = manuscript_contract()
    tables = collections.defaultdict(list)
    evidence, resources, invalid = [], {}, {}
    for context in contexts:
        benchmark = context["benchmark"]
        data_tables, resource, sources = _resource_tables(context, contract)
        for name, rows in data_tables.items():
            tables[name].extend(rows)
        resources[benchmark] = resource.get("identity", {"status": "PENDING_PREPARATION"})
        evidence.extend(sources)
        if data_only:
            continue
        results = {}
        for run in context["registry"]["runs"]:
            path = Path(context["root"]) / "runs" / run["run_id"]
            if not (path / "result.json").exists():
                continue
            try:
                result = validate_result(
                    path,
                    allow_subset=True,
                    allow_diagnostic=True,
                    allow_fixture=context.get("allow_fixture", False),
                )
                results[run["run_id"]] = result
                evidence.append(
                    {
                        "path": portable_path(path / "result.json"),
                        "sha256": file_fingerprint(path / "result.json"),
                    }
                )
            except (ValueError, KeyError, FileNotFoundError) as exc:
                invalid[run["run_id"]] = str(exc)
        for name in ("Table2", "Table7"):
            spec = contract["tables"][name]
            rows = _prediction_rows(context, spec, results)
            if name == "Table2" and resource and benchmark == "MR2-Bi":
                for run_id, result in results.items():
                    if result["experiment_id"] != "A06":
                        continue
                    predictions = read_records(
                        Path(context["root"]) / "runs" / run_id / "system_predictions.jsonl"
                    )
                    slices = language_slices(resource["splits"]["test"], predictions, 3)
                    for language, item in slices.items():
                        rows.append(
                            {
                                "experiment": "A06",
                                "benchmark": benchmark,
                                "run_id": run_id,
                                "seed": result["seed"],
                                "subset": language,
                                "n": len(item["sample_ids"]),
                                **_result_scope(result),
                                **_metrics(item["metrics"]),
                                "status": "VALIDATED_BILINGUAL_CHECKPOINT_SLICE",
                            }
                        )
            tables[name].extend(rows)
        for row in contract["tables"]["Table4"]["rows"]:
            if benchmark != "MR2-Bi":
                continue
            if row.get("experiment"):
                generated = _prediction_rows(
                    context,
                    {"experiments": [row["experiment"]], "prediction_level": row["level"]},
                    results,
                )
                tables["Table4"].extend({"variant": row["name"], **r} for r in generated)
            elif row.get("analysis"):
                found = False
                for run_id in results:
                    if not run_id.startswith("A06_"):
                        continue
                    artifact = _validated_analysis(context, run_id, "integrity")
                    if artifact and artifact["status"] == "COMPLETED":
                        evidence.extend(artifact["export_sources"])
                        primary = read_json(_path(artifact["primary"]))
                        control = primary.get("paper_controls", {}).get(row["analysis"])
                        if control:
                            values = {}
                            if control["status"] == "COMPLETED":
                                reference = read_records(
                                    Path(context["root"])
                                    / "runs"
                                    / run_id
                                    / "system_predictions.jsonl"
                                )
                                labels = {r["sample_id"]: r["label_id"] for r in reference}
                                if {r["sample_id"] for r in control["predictions"]} != set(
                                    labels
                                ) or any(
                                    labels[r["sample_id"]] != r["label_id"]
                                    for r in control["predictions"]
                                ):
                                    raise ValueError(
                                        "Inference control IDs/labels differ from the bound test predictions"
                                    )
                                recomputed = classification_metrics(
                                    control["predictions"],
                                    results[run_id]["configuration"]["classes"],
                                )
                                if recomputed != control["metrics"]:
                                    raise ValueError(
                                        "Inference-control metrics differ from primary predictions"
                                    )
                                values = _metrics(recomputed)
                            tables["Table4"].append(
                                {
                                    "variant": row["name"],
                                    "run_id": run_id,
                                    "seed": results[run_id]["seed"],
                                    "benchmark": benchmark,
                                    **_result_scope(results[run_id]),
                                    "status": control["status"],
                                    **values,
                                    "level": control["prediction_level"],
                                }
                            )
                            found = True
                if not found:
                    tables["Table4"].append(
                        {"variant": row["name"], "status": "PENDING_INFERENCE_CONTROL"}
                    )
            else:
                tables["Table4"].append({"variant": row["name"], "status": row["status"]})
        if benchmark == "MR2-Bi":
            for row in tables["Table4"]:
                reference = results.get(f"A06_seed{row.get('seed')}")
                if reference and "macro_f1" in row:
                    row["delta_macro_f1"] = (
                        row["macro_f1"] - reference["metrics"]["full_system"]["macro_f1"]
                    )
            for eid in contract["tables"]["Table5"]["experiments"]:
                spec = next(
                    (c for c in context["registry"]["configurations"] if c["experiment_id"] == eid),
                    None,
                )
                if spec is None:
                    continue
                values = [results.get(f"{eid}_seed{s}") for s in SEEDS]
                row = {"experiment": eid, "benchmark": benchmark, "level": "full_system"}
                if any(r is None for r in values):
                    row.update(
                        status="PENDING_FIVE_OFFICIAL_SEEDS",
                        n_seeds=sum(r is not None for r in values),
                    )
                elif any(r["category"] != "canonical_evigraph" for r in values):
                    row.update(status="UNAVAILABLE_CANONICAL_SCOPE", n_seeds=5)
                else:
                    aggregate = aggregate_experiment(spec, values, level="full_system")
                    row.update(status="VALIDATED_FIVE_SEEDS", n_seeds=5, **_result_scope(values[0]))
                    for metric, stats in aggregate.items():
                        name = {
                            "f1_class_0": "f1_NR",
                            "f1_class_1": "f1_R",
                            "f1_class_2": "f1_U",
                        }.get(metric, metric)
                        row[name + "_mean"] = stats["mean"]
                        row[name + "_sample_sd"] = stats["sample_std"]
                tables["Table5"].append(row)
        for table, kind in (("Table6", "filtered_tests"), ("Table8", "attribution")):
            for run_id, result in results.items():
                if result["experiment_id"] not in contract["tables"][table]["experiments"]:
                    continue
                artifact = _validated_analysis(context, run_id, kind)
                scope = {
                    "run_id": run_id,
                    "seed": result["seed"],
                    "benchmark": benchmark,
                    **_result_scope(result),
                }
                if not artifact:
                    tables[table].append({**scope, "status": "PENDING_ANALYSIS"})
                elif artifact["status"] != "COMPLETED":
                    tables[table].append({**scope, "status": artifact["status"]})
                else:
                    from .analysis import analysis_rows

                    evidence.extend(artifact["export_sources"])
                    primary = read_json(_path(artifact["primary"]))
                    generated = analysis_rows(artifact["kind"], primary)
                    if table == "Table8":
                        by_strategy = {}
                        for item in generated:
                            strategy = item.get("strategy")
                            if not strategy:
                                continue
                            row = by_strategy.setdefault(
                                strategy,
                                {
                                    **scope,
                                    "strategy": strategy,
                                    "status": item["status"],
                                    "n_original_instances": item["n_original_instances"],
                                },
                            )
                            row[item["metric"]] = item["mean"]
                            if item["metric"] == "flip3":
                                row.update(
                                    flip3_ci_low=item["ci_low"],
                                    flip3_ci_high=item["ci_high"],
                                    ci_method=item["ci_method"],
                                    ci_interpretation=item["ci_interpretation"],
                                    effective_successes=item["effective_successes"],
                                )
                        tables[table].extend(by_strategy.values())
                    else:
                        tables[table].extend({**scope, **r} for r in generated)
        tables["Table3"].extend(
            {
                "experiment": c["experiment_id"],
                "benchmark": benchmark,
                "status": "REFERENCE_PROTOCOL_UNVERIFIED",
                "category": "cross_study_reference",
            }
            for c in context["registry"]["configurations"]
            if c["experiment_id"].startswith("G")
        )
    unique_sources = {}
    for source in evidence:
        if source["path"] in unique_sources and unique_sources[source["path"]] != source["sha256"]:
            raise ValueError("A source changed during manuscript export")
        unique_sources[source["path"]] = source["sha256"]
    evidence = [{"path": path, "sha256": sha} for path, sha in sorted(unique_sources.items())]
    report = {
        "schema_version": "evigraph-paper-export-v1",
        "manuscript": contract,
        "resources": resources,
        "sources": evidence,
        "invalid_results": invalid,
        "tables": dict(tables),
        "results_prepopulated": False,
        "category": "synthetic_fixture"
        if any(c.get("allow_fixture") for c in contexts)
        else "observed_artifact_export",
        "selection_policy": "Every checkpoint carries its seed; no best-test selection.",
        "units": "Metric probabilities/fractions are unrounded; multiply by 100 for percent/pp.",
    }
    identity = fingerprint(report)
    target = output / identity[:24]
    if target.exists():
        validate_artifact(target, kind="paper_tables", identity=identity)
        return target
    with artifact_writer(
        target,
        kind="paper_tables",
        identity=identity,
        dependencies={"sources": evidence, "manuscript": fingerprint(contract)},
    ) as stage:
        for name, rows in sorted(tables.items()):
            fields = {
                "Table1": ["benchmark", "train", "val", "test", "data_scope", "status"],
                "TableA3": [
                    "benchmark",
                    "total_documents",
                    "textual_documents",
                    "visual_documents",
                    "RIS_derived_web_documents",
                    "data_scope",
                ],
                "Table5": [
                    "experiment",
                    "accuracy_display",
                    "macro_f1_display",
                    "f1_NR_display",
                    "f1_R_display",
                    "f1_U_display",
                    "status",
                ],
                "Table4": [
                    "variant",
                    "seed",
                    "accuracy_display",
                    "macro_f1_display",
                    "f1_NR_display",
                    "f1_R_display",
                    "f1_U_display",
                    "delta_macro_f1_display",
                    "status",
                ],
                "Table8": [
                    "run_id",
                    "strategy",
                    "top1_drop_display",
                    "top3_drop_display",
                    "flip3_display",
                    "normalized_deletion_auc_display",
                    "ci_method",
                ],
                "Table6": [
                    "benchmark",
                    "experiment",
                    "subset",
                    "n_test",
                    "n_removed",
                    "n_retained",
                    "macro_f1_original",
                    "macro_f1_display",
                    "delta_macro_f1_display",
                    "status",
                ],
            }.get(name)
            _write_table(
                stage,
                name,
                _display_rows(name, rows) or [{"status": "PENDING_EVIDENCE"}],
                {
                    "units": report["units"],
                    "manuscript_table": name,
                    **({"latex_fields": fields} if fields else {}),
                },
            )
        atomic_json(stage / "paper_tables.json", report)
        atomic_json(
            stage / "paper_manifest.json",
            {
                "identity": identity,
                "sources": evidence,
                "files": {
                    p.name: file_fingerprint(p) for p in sorted(stage.iterdir()) if p.is_file()
                },
            },
        )
    return target
