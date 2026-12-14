"""Table generation from validated predictions and complete seed sets."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from protograph_fc.science.artifacts import atomic_json
from protograph_fc.science.datasets import read_records
from .artifacts import read_json, validate_result
from .registry import SEEDS
from .statistics import factorial, paired_bootstrap, paired_seed_difference, seed_summary

TABLES = {
    "T1": {
        "question": "Independent benchmark/system comparisons",
        "experiments": ["A06", "F01", "F02", "F03", "F04", "G01", "G02", "G03"],
        "levels": ["full_system", "prior_work"],
    },
    "T2": {
        "question": "Monolingual models and bilingual slices",
        "experiments": ["A06", "F01", "F02"],
        "levels": ["full_system"],
        "supplement": "language_slices",
    },
    "T3": {
        "question": "Independently trained component contributions",
        "experiments": ["A06", "D01", "D02", "D03", "D04"],
        "levels": ["graph_only", "full_system", "graph_free"],
    },
    "T4": {
        "question": "Controlled graph encoders; separate evaluation levels",
        "experiments": ["A01", "A02", "A03", "A04", "A05", "A06"],
        "levels": ["graph_only", "full_system"],
    },
    "T5": {
        "question": "Weighting, pooling, marginal effects and interaction",
        "experiments": ["A06", "B01", "B02", "B03"],
        "levels": ["graph_only", "full_system"],
        "supplement": "factorial",
    },
    "T6": {
        "question": "Relation/provenance contributions",
        "experiments": ["A06", "C01", "C02", "C03", "C04"],
        "levels": ["graph_only", "full_system"],
    },
    "T7": {
        "question": "Human-annotated retrieval quality",
        "experiments": ["A06"],
        "levels": [],
        "supplement": "retrieval_quality",
    },
    "T8": {
        "question": "Filtered-test and independently trained group-disjoint evaluation",
        "experiments": ["A06", "E01", "E02", "E03"],
        "levels": ["graph_only", "full_system"],
        "supplement": "filtered_tests",
    },
    "T9": {
        "question": "Independent M4FC verdict/MCFEND evaluation",
        "experiments": ["F03", "F04"],
        "levels": ["full_system"],
    },
    "T10": {
        "question": "Full-system deletion sensitivity, not causal explanation",
        "experiments": ["A06"],
        "levels": [],
        "supplement": "attribution",
    },
    "T11": {
        "question": "Measured compute cost on the actual server",
        "experiments": ["A01", "A02", "A03", "A04", "A05", "A06", "F01", "F02", "F03", "F04"],
        "levels": [],
        "supplement": "efficiency",
    },
}


def aggregate_experiment(config, results, *, level):
    expected = {f"{config['experiment_id']}_seed{s}" for s in SEEDS}
    supplied = {r["run_id"]: r for r in results}
    if len(supplied) != len(results) or set(supplied) != expected:
        raise ValueError("Missing/failed/duplicate seed; aggregate unavailable")
    if (
        len(
            {
                (
                    r.get("runtime_fingerprint"),
                    (r.get("graph_dependency") or {}).get("runtime_fingerprint"),
                )
                for r in results
            }
        )
        != 1
    ):
        raise ValueError(
            "Seed results use different resolved precision/runtime settings; complete aggregates require a consistent runtime cohort"
        )
    invariants = [
        "architecture_fingerprint",
        "dataset_fingerprint",
        "retrieval_fingerprint",
        "protocol_fingerprint",
        "model_family",
        "mechanisms",
        "budget",
        "prediction_policy",
        "implementation_fingerprint",
    ]
    first = results[0]["configuration"]
    for result in results:
        c = result["configuration"]
        if (
            any(c[k] != first[k] for k in invariants)
            or result["test_ids_fingerprint"] != results[0]["test_ids_fingerprint"]
        ):
            raise ValueError("Incompatible five-seed experiment identities")
        if level not in result["metrics"]:
            raise ValueError("Graph-only and full-system evaluation levels cannot be substituted")
    return {
        metric: seed_summary({r["seed"]: r["metrics"][level][metric] for r in results})
        for metric in ("accuracy", "macro_f1")
    } | {
        "f1_class_" + str(c): seed_summary(
            {
                r["seed"]: r["metrics"][level]["classification_report"][str(c)]["f1-score"]
                for r in results
            }
        )
        for c in range(config.get("classes", first["classes"]))
    }


def compare_results(
    left_paths, right_paths, *, level, allow_fixture=False, repetitions=2000, groups=None
):
    left = [validate_result(p, allow_fixture=allow_fixture) for p in left_paths]
    right = [validate_result(p, allow_fixture=allow_fixture) for p in right_paths]
    aggregate_experiment({"experiment_id": left[0]["experiment_id"]}, left, level=level)
    aggregate_experiment({"experiment_id": right[0]["experiment_id"]}, right, level=level)
    a, b = left[0]["configuration"], right[0]["configuration"]
    if any(
        a[k] != b[k]
        for k in (
            "dataset_fingerprint",
            "retrieval_fingerprint",
            "protocol_fingerprint",
            "budget",
            "classes",
        )
    ):
        raise ValueError("Paired comparison requires aligned data/retrieval/budgets")
    name = {
        "graph_only": "graph_predictions.jsonl",
        "verifier_component": "verifier_predictions.jsonl",
    }.get(level, "system_predictions.jsonl")
    return {
        "paired_seed_effect": paired_seed_difference(
            {r["seed"]: r["metrics"][level]["macro_f1"] for r in left},
            {r["seed"]: r["metrics"][level]["macro_f1"] for r in right},
        ),
        "paired_instance_bootstrap": paired_bootstrap(
            {r["seed"]: read_records(Path(p) / name) for r, p in zip(left, left_paths)},
            {r["seed"]: read_records(Path(p) / name) for r, p in zip(right, right_paths)},
            classes=a["classes"],
            repetitions=repetitions,
            groups=groups,
        ),
    }


def _write_table(directory, name, rows, metadata):
    fields = sorted(set().union(*(r.keys() for r in rows))) if rows else ["status"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    (directory / (name + ".csv")).write_text(stream.getvalue(), encoding="utf-8")
    atomic_json(
        directory / (name + ".json"),
        {"schema_version": "evigraph-table-v3", **metadata, "rows": rows},
    )

    def escape(value):
        return (
            ("" if value is None else str(value))
            .replace("\\", r"\textbackslash{}")
            .replace("_", r"\_")
            .replace("%", r"\%")
            .replace("&", r"\&")
            .replace("#", r"\#")
        )

    latex_fields = metadata.get("latex_fields", fields)
    headers = metadata.get("latex_headers", {})
    latex = [
        "\\begin{tabular}{" + "l" * len(latex_fields) + "}",
        " & ".join(escape(headers.get(field, field)) for field in latex_fields) + r" \\",
        r"\hline",
    ]
    latex += [
        " & ".join(escape(row.get(field, "")) for field in latex_fields) + r" \\" for row in rows
    ]
    latex += [r"\end{tabular}"]
    (directory / (name + ".tex")).write_text("\n".join(latex) + "\n", encoding="utf-8")


def generate_tables(registry, result_root, output, *, allow_fixture=False, supplements=None):
    if registry.get("diagnostic_execution"):
        raise ValueError("Diagnostic end-to-end runs cannot enter canonical five-seed tables")
    output, result_root = Path(output), Path(result_root)
    if allow_fixture and not any(
        "fixture" in part.lower() or "tmp" in part.lower() for part in output.parts
    ):
        raise ValueError(
            "Synthetic table outputs require an explicit isolated fixture/tmp namespace"
        )
    output.mkdir(parents=True, exist_ok=False)
    results, errors = {}, {}
    for run in registry["runs"]:
        path = result_root / "runs" / run["run_id"]
        if (path / "result.json").exists():
            try:
                result = validate_result(path, allow_fixture=allow_fixture)
                if result["run_id"] != run["run_id"]:
                    raise ValueError("Result/run registry identity mismatch")
                results[run["run_id"]] = result
            except (ValueError, FileNotFoundError, KeyError) as exc:
                errors[run["run_id"]] = str(exc)
        elif run["status"] == "FAILED":
            errors[run["run_id"]] = "Registered failed seed"
        else:
            from .orchestration import state_path

            for job in registry["jobs"]:
                if (
                    job.get("run_id") == run["run_id"]
                    and state_path(result_root, job["id"]).exists()
                ):
                    state = read_json(state_path(result_root, job["id"]))
                    if state["status"] == "FAILED":
                        errors[run["run_id"]] = state.get("reason", "Failed seed job")
    summaries = {}
    selected_experiments = {c["experiment_id"] for c in registry["configurations"]}
    selected_tables = {
        eid: table
        for eid, table in TABLES.items()
        if selected_experiments.intersection(table["experiments"])
    }
    for eid, table in selected_tables.items():
        rows = []
        for exp in registry["configurations"]:
            if exp["experiment_id"] not in table["experiments"]:
                continue
            values = [results.get(f"{exp['experiment_id']}_seed{s}") for s in SEEDS]
            for level in table["levels"]:
                if level not in exp["prediction_levels"]:
                    continue
                base = {
                    "experiment": exp["experiment_id"],
                    "benchmark": exp["benchmark"],
                    "level": level,
                    "category": "synthetic_fixture"
                    if allow_fixture
                    else (
                        "reproduced_prior_work"
                        if exp["experiment_id"].startswith("G")
                        else "canonical_evigraph"
                    ),
                    "metric": "macro_f1",
                }
                if any(value is None for value in values):
                    status = (
                        "BLOCKED"
                        if exp["status"] == "BLOCKED"
                        else (
                            "FAILED"
                            if any(f"{exp['experiment_id']}_seed{s}" in errors for s in SEEDS)
                            else "PENDING"
                        )
                    )
                    rows.append(
                        {
                            **base,
                            "status": status,
                            "mean": "",
                            "sample_std": "",
                            "n_seeds": sum(v is not None for v in values),
                        }
                    )
                else:
                    aggregate = aggregate_experiment(exp, values, level=level)
                    summaries[(exp["experiment_id"], level)] = aggregate
                    for metric, stats in aggregate.items():
                        rows.append(
                            {
                                **base,
                                "metric": metric,
                                "status": "COMPLETED",
                                "mean": round(stats["mean"], 4),
                                "sample_std": round(stats["sample_std"], 4),
                                "n_seeds": 5,
                            }
                        )
        if table.get("supplement") == "factorial":
            for level in table["levels"]:
                keys = [("11", "A06"), ("01", "B01"), ("10", "B02"), ("00", "B03")]
                if all((exp, level) in summaries for _, exp in keys):
                    effects = factorial(
                        {
                            cell: summaries[(exp, level)]["macro_f1"]["per_seed"]
                            for cell, exp in keys
                        }
                    )
                    for effect, stats in effects.items():
                        rows.append(
                            {
                                "experiment": "A06/B01/B02/B03",
                                "level": level,
                                "metric": effect,
                                "status": "COMPLETED",
                                "mean": round(stats["mean"], 4),
                                "sample_std": round(stats["sample_std"], 4),
                            }
                        )
                    atomic_json(output / ("factorial_" + level + ".json"), effects)
        supplement = table.get("supplement")
        if supplement and supplement != "factorial":
            extra = supplements.get(supplement) if supplements else None
            rows.extend(supplement_rows(supplement, extra, allow_fixture=allow_fixture))
        _write_table(
            output,
            eid,
            rows,
            {
                "scientific_contract": table,
                "aggregation": "five seeds, arithmetic mean, n-1 sample std; machine values unrounded",
                "missing_behavior": "PENDING/BLOCKED/FAILED; no partial-seed aggregate",
                "validation_errors": errors,
                "result_category": "synthetic_fixture" if allow_fixture else "canonical_evigraph",
            },
        )
    atomic_json(
        output / "unrounded_aggregates.json",
        {f"{exp}:{level}": data for (exp, level), data in summaries.items()},
    )
    return {
        "tables": list(selected_tables),
        "validated_completed_runs": len(results),
        "validation_errors": errors,
    }


def supplement_rows(kind, document, *, allow_fixture=False):
    if document is None:
        return [{"experiment": "supplement:" + kind, "status": "PENDING", "metric": "", "mean": ""}]
    if isinstance(document, list):
        rows = [
            row
            for path in document
            for row in supplement_rows(kind, path, allow_fixture=allow_fixture)
        ]
        if kind == "attribution":
            from .attribution import multiseed_deletion

            primaries = [read_json(read_json(path)["primary"]) for path in document]
            seed_records = {int(p["run_id"].split("seed")[-1]): p["instances"] for p in primaries}
            summary = multiseed_deletion(seed_records)
            for strategy, metrics in summary["strategies"].items():
                for metric, values in metrics.items():
                    stats = values["seed_variability"]
                    ci = values["conditional_instance_uncertainty"]
                    rows.append(
                        {
                            "experiment": "A06_five_seed",
                            "strategy": strategy,
                            "metric": metric,
                            "status": "COMPLETED" if stats else "UNAVAILABLE",
                            "mean": stats["mean"] if stats else "",
                            "sample_std": stats["sample_std"] if stats else "",
                            "n_seeds": 5,
                            "ci_method": "paired_instance_percentile_bootstrap",
                            "ci_low": ci.get("percentile95_ci", ["", ""])[0],
                            "ci_high": ci.get("percentile95_ci", ["", ""])[1],
                            "n_original_instances": summary["n_nonempty_instances"],
                            "level": "inference_sensitivity",
                        }
                    )
        return rows
    # Authenticate supporting artifacts by file hash, source run, and execution scope.
    document = read_json(document)
    if (
        document.get("schema_version") != "evigraph-analysis-v3"
        or document.get("status") != "COMPLETED"
    ):
        return [{"experiment": "supplement:" + kind, "status": document.get("status", "PENDING")}]
    if document.get("category") != "canonical_evigraph" and not (
        allow_fixture and document.get("category") == "synthetic_fixture"
    ):
        raise ValueError("Invalid supplemental artifact category")
    if document.get("kind") != kind or not document.get("sources") or not document.get("files"):
        raise ValueError("Missing supplemental source identity/primary files")
    from protograph_fc.science.artifacts import file_fingerprint

    for path, expected in document["files"].items():
        if file_fingerprint(path) != expected:
            raise ValueError("Supplemental primary artifact changed")
    for source in document["sources"]:
        if source["kind"] == "validated_result":
            validate_result(source["path"], allow_fixture=allow_fixture)
            if file_fingerprint(Path(source["path"]) / "result.json") != source["result_sha256"]:
                raise ValueError("Supplemental source result changed")
        elif source["kind"] == "bound_training_index":
            from protograph_fc.science.artifacts import validate_artifact

            validate_artifact(source["path"], kind="indexes")
        elif not allow_fixture:
            raise ValueError("Unknown supplemental primary source")
    from .analysis import analysis_rows

    recomputed = analysis_rows(kind, read_json(document["primary"]))
    if recomputed != document["table_rows"]:
        raise ValueError("Supplementary table rows do not match primary data")
    return recomputed
