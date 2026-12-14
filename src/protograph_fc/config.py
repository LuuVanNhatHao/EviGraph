"""One YAML contract for every benchmark and workflow."""

from __future__ import annotations

import copy
import contextlib
import math
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = {"MR2-E", "MR2-C", "MR2-Bi", "M4FC", "MCFEND"}
ENVIRONMENT = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def read_yaml(path, *, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError("Circular YAML inheritance: " + str(path))
    raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("A YAML mapping is required: " + str(path))
    inherited = raw.pop("extends", [])
    inherited = [inherited] if isinstance(inherited, str) else inherited
    if not isinstance(inherited, list) or any(not isinstance(p, str) for p in inherited):
        raise ValueError("extends must be a path or a list of paths")
    base = {}
    for parent in inherited:
        base = merge(base, read_yaml(path.parent / parent, parents=(*parents, path)))
    return merge(base, raw)


def expand(value):
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match):
        name, default = match.groups()
        if name not in os.environ and default is None:
            raise ValueError("Required environment variable is unset: " + name)
        return os.environ.get(name, default)

    return ENVIRONMENT.sub(replace, value)


def absolute(value, base):
    path = Path(value).expanduser()
    return str((base / path).resolve() if not path.is_absolute() else path.resolve())


def portable_path(value):
    path = Path(value).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def evidence_budget(protocol=None):
    """Read the retained evidence limit from the resolved protocol or shared YAML."""
    if protocol is None:
        protocol = read_yaml(ROOT / "configs/common.yaml")["protocol"]
    value = protocol["retrieval"]["top_k"]
    if type(value) is not int or value < 1:
        raise ValueError("protocol.retrieval.top_k must be a positive integer")
    return value


@contextlib.contextmanager
def repository_directory():
    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


def training_budget(values=None):
    """Resolve the single YAML budget source before any model/data initialization."""
    defaults = read_yaml(ROOT / "configs/common.yaml")["train"]["budget"]
    values = defaults if values is None else values
    if not isinstance(values, dict) or set(values) != set(defaults):
        raise ValueError("train.budget must contain exactly the registered training fields")
    integers = {
        "graph_epochs",
        "graph_batch_size",
        "graph_patience",
        "verifier_epochs",
        "verifier_batch_size",
        "verifier_accumulation",
        "verifier_patience",
    }
    for key in integers:
        if type(values[key]) is not int or values[key] <= 0:
            raise ValueError("train.budget." + key + " must be a positive integer")
    for key in {"graph_lr", "verifier_lr", "weight_decay", "gradient_clip"}:
        value = values[key]
        if (
            type(value) not in {int, float}
            or not math.isfinite(value)
            or value < 0
            or (key != "weight_decay" and value == 0)
        ):
            raise ValueError("Invalid numeric train.budget." + key)
    if values["selection"] != "validation_macro_f1":
        raise ValueError("train.budget.selection must remain validation_macro_f1")
    return copy.deepcopy(values)


def mr2_split_options(values=None):
    values = (
        read_yaml(ROOT / "configs/common.yaml")["dataset"]["mr2_split"]
        if values is None
        else values
    )
    if (
        not isinstance(values, dict)
        or set(values) != {"mode", "seed", "ratios"}
        or values["mode"] not in {"legacy_caption_grouped", "source_partitions"}
        or type(values["seed"]) is not int
        or values["seed"] != 42
        or values["ratios"] != {"train": 0.8, "val": 0.1, "test": 0.1}
    ):
        raise ValueError(
            "dataset.mr2_split requires the restored caption recipe (seed 42, ratios 0.8/0.1/0.1) or explicit source_partitions"
        )
    return copy.deepcopy(values)


def load_config(path):
    config = expand(read_yaml(path))
    if config.get("benchmark") not in BENCHMARKS:
        raise ValueError("Unknown benchmark; expected one of: " + ", ".join(sorted(BENCHMARKS)))
    if config.get("schema_version") != "evigraph-workflow-v1":
        raise ValueError("Expected evigraph-workflow-v1 YAML")
    if config.get("protocol") != read_yaml(ROOT / "configs/common.yaml")["protocol"]:
        raise ValueError(
            "The scientific protocol is frozen; runtime YAML may select benchmarks and registered experiments"
        )
    config["train"]["budget"] = training_budget(config["train"]["budget"])
    # Relative runtime paths are always repository-relative, regardless of cwd or
    # where an inherited YAML was copied. extends is relative to its YAML file.
    base = Path(absolute(config.get("path_base", "."), ROOT))
    paths = config["paths"]
    for key, value in paths.items():
        paths[key] = absolute(value, base)
    dataset = config["dataset"]
    dataset["mr2_split"] = mr2_split_options(dataset["mr2_split"])
    if config["benchmark"].startswith("MR2-"):
        resolved = config["protocol"]["benchmarks"][config["benchmark"]]
        resolved["main_split_protocol"] = dataset["mr2_split"]["mode"]
        if dataset["mr2_split"]["mode"] == "legacy_caption_grouped":
            resolved["legacy_caption_grouping"] = dataset["mr2_split"]
    for key, value in list(dataset["inputs"].items()):
        if value is None and key in {"M4FC_images", "correspondence"}:
            del dataset["inputs"][key]
        elif value is None:
            raise ValueError("dataset.inputs." + key + " requires an input path")
        else:
            dataset["inputs"][key] = absolute(value, base)
    for key in (
        "correspondence",
        "semantic_embeddings",
        "groups",
        "calibration_pairs",
        "overlap_annotations",
    ):
        if dataset.get(key):
            dataset[key] = absolute(dataset[key], base)
    if "m4fc_source" in dataset:
        options = dataset["m4fc_source"]
        if not isinstance(options, dict) or set(options) != {
            "restore_export",
            "metadata_url",
            "metadata_git_blob",
            "metadata_path",
            "missing_images",
        }:
            raise ValueError(
                "dataset.m4fc_source requires explicit recovery and pinned metadata settings"
            )
        if type(options["restore_export"]) is not bool:
            raise ValueError("dataset.m4fc_source.restore_export must be a YAML boolean")
        if not re.fullmatch(r"[0-9a-f]{40}", str(options["metadata_git_blob"])):
            raise ValueError("dataset.m4fc_source.metadata_git_blob must be a pinned Git blob SHA")
        if not str(options["metadata_url"]).startswith("https://"):
            raise ValueError("dataset.m4fc_source.metadata_url must use HTTPS")
        if options["missing_images"] not in {"available_subset", "error"}:
            raise ValueError("dataset.m4fc_source.missing_images must be available_subset or error")
        if options["metadata_path"]:
            options["metadata_path"] = absolute(options["metadata_path"], base)
    if "m4fc_ris" in dataset:
        options = dataset["m4fc_ris"]
        if (
            config["benchmark"] != "M4FC"
            or not isinstance(options, dict)
            or set(options)
            != {
                "enabled",
                "metadata_url",
                "metadata_git_blob",
                "metadata_path",
                "max_pages_per_image",
                "download_images",
                "timeout_seconds",
                "max_page_bytes",
                "max_image_bytes",
                "retry_failed",
            }
        ):
            raise ValueError("dataset.m4fc_ris requires the complete M4FC RIS configuration")
        for key in ("enabled", "download_images", "retry_failed"):
            if type(options[key]) is not bool:
                raise ValueError("dataset.m4fc_ris." + key + " must be a YAML boolean")
        for key in ("max_pages_per_image", "timeout_seconds", "max_page_bytes", "max_image_bytes"):
            if type(options[key]) is not int or options[key] < 1:
                raise ValueError("dataset.m4fc_ris." + key + " must be a positive integer")
        if options["max_pages_per_image"] > 20:
            raise ValueError("The published M4FC RIS policy permits at most 20 pages per image")
        if not re.fullmatch(r"[0-9a-f]{40}", str(options["metadata_git_blob"])) or not str(
            options["metadata_url"]
        ).startswith("https://"):
            raise ValueError("dataset.m4fc_ris requires HTTPS metadata and a pinned Git blob SHA")
        if options["metadata_path"]:
            options["metadata_path"] = absolute(options["metadata_path"], base)
        if options["enabled"]:
            resolved = config["protocol"]["benchmarks"]["M4FC"]
            resolved["RIS"].update(
                enabled=True,
                mode="training_owned_documents",
                unknown_date_policy="exclude",
                source="published_RIS_links_with_observed_web_content",
                evaluation_setting=dataset["evaluation_setting"],
            )
            resolved["evidence_availability"] = "training_owned_published_RIS_documents_only"
    for key in ("archive", "official_root", "upstream_evidence"):
        if dataset["audit"].get(key):
            dataset["audit"][key] = absolute(dataset["audit"][key], base)
    if dataset["audit"]["semantic"] not in {"auto", "required", "off"}:
        raise ValueError("dataset.audit.semantic must be auto, required, or off")
    for key in ("dry_run", "resume"):
        if type(config["execution"].get(key)) is not bool:
            raise ValueError("execution." + key + " must be a YAML boolean")
    if config["execution"]["stage"] not in {"pilot", "full", "e2e"}:
        raise ValueError("execution.stage must be pilot, full, or e2e")
    seeds = config["execution"]["seeds"]
    official = config["protocol"]["seeds"]
    diagnostic = config["execution"]["stage"] == "e2e"
    if diagnostic and (
        config["benchmark"] != "MR2-Bi"
        or config["execution"]["experiments"] not in ("full_model", ["A06"])
        or not isinstance(seeds, list)
        or len(seeds) != 1
        or type(seeds[0]) is not int
        or not 0 <= seeds[0] < 2**32
    ):
        raise ValueError(
            "execution.stage: e2e requires MR2-Bi A06 and one integer seed in [0, 2**32)"
        )
    if not diagnostic and (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or s not in official for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(
            "execution.seeds must be a nonempty, unique subset of the five official seeds"
        )
    limit = config["execution"]["limit_per_split"]
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("execution.limit_per_split must be null or a positive integer")
    runtime = config["runtime"]
    runtime.setdefault("image_batch_size", 16)
    runtime.setdefault("retrieval_batch_size", 32)
    runtime.setdefault("num_workers", "auto")
    runtime.setdefault("vector_device", "auto")
    runtime.setdefault("text_batch_size", 64)
    runtime.setdefault("text_batch_tokens", 16384)
    allowed = {
        "device",
        "precision",
        "progress",
        "deterministic",
        "allow_tf32",
        "offline",
        "download_models",
        "num_threads",
        "index_backend",
        "model_revisions",
        "min_free_disk_gb",
        "min_gpu_memory_gb",
        "image_batch_size",
        "retrieval_batch_size",
        "num_workers",
        "vector_device",
        "text_batch_size",
        "text_batch_tokens",
    }
    if set(runtime) - allowed:
        raise ValueError("Unknown runtime options: " + ", ".join(sorted(set(runtime) - allowed)))
    for key in ("progress", "deterministic", "allow_tf32", "offline", "download_models"):
        if type(runtime[key]) is not bool:
            raise ValueError("runtime." + key + " must be a YAML boolean")
    if type(runtime["image_batch_size"]) is not int or runtime["image_batch_size"] < 1:
        raise ValueError("runtime.image_batch_size must be a positive integer")
    if type(runtime["retrieval_batch_size"]) is not int or runtime["retrieval_batch_size"] < 1:
        raise ValueError("runtime.retrieval_batch_size must be a positive integer")
    for key in ("text_batch_size", "text_batch_tokens"):
        if type(runtime[key]) is not int or runtime[key] < 1:
            raise ValueError("runtime." + key + " must be a positive integer")
    if runtime["num_workers"] != "auto" and (
        type(runtime["num_workers"]) is not int or runtime["num_workers"] < 0
    ):
        raise ValueError("runtime.num_workers must be auto or a nonnegative integer")
    if runtime["vector_device"] not in {"auto", "cpu", "cuda"} and not re.fullmatch(
        r"cuda:\d+", str(runtime["vector_device"])
    ):
        raise ValueError("runtime.vector_device must be auto, cpu, cuda, or cuda:N")
    for key in ("min_free_disk_gb", "min_gpu_memory_gb"):
        if (
            type(runtime[key]) not in (int, float)
            or not math.isfinite(runtime[key])
            or runtime[key] < 0
        ):
            raise ValueError("runtime." + key + " must be finite and nonnegative")
    if runtime["num_threads"] is not None and (
        type(runtime["num_threads"]) is not int or runtime["num_threads"] < 1
    ):
        raise ValueError("runtime.num_threads must be null or a positive integer")
    if not isinstance(runtime["model_revisions"], dict):
        raise ValueError(
            "runtime.model_revisions must be a mapping of model name to immutable revision"
        )
    if config["train"]["until"] not in {"graph", "features", "verifier", "infer", "finalize"}:
        raise ValueError("train.until must be graph, features, verifier, infer, or finalize")
    selection = config["execution"]["experiments"]
    if selection not in ("all", "full_model") and (
        not isinstance(selection, list)
        or not selection
        or any(not isinstance(e, str) for e in selection)
    ):
        raise ValueError("execution.experiments must be all, full_model, or a nonempty list of IDs")
    actions = {
        "prepare": {"build", "validate", "overlap", "calibrate", "audit"},
        "evaluate": {"tables", "validate", "compare", "paper"},
        "analyze": {"registered", "annotate", "agreement", "adjudicate"},
        "deploy": {"check", "verify", "cache", "freeze", "backup"},
    }
    for section, allowed in actions.items():
        if config[section]["action"] not in allowed:
            raise ValueError("Unknown " + section + ".action: " + str(config[section]["action"]))
    split_protocols = config["prepare"]["split_protocols"]
    main_split = (
        dataset["mr2_split"]["mode"]
        if config["benchmark"].startswith("MR2-")
        else "source_partitions"
    )
    if split_protocols != "auto" and (
        not isinstance(split_protocols, list)
        or not split_protocols
        or any(
            not isinstance(s, str) or s not in {main_split, "semantic_group_disjoint"}
            for s in split_protocols
        )
        or len(split_protocols) != len(set(split_protocols))
    ):
        raise ValueError(
            "prepare.split_protocols must match the selected benchmark main split or semantic_group_disjoint"
        )
    kinds = config["analyze"]["kinds"]
    if (
        not isinstance(kinds, list)
        or not kinds
        or set(kinds)
        - {
            "deletion_evaluation",
            "filtered_test_inference",
            "integrity_inference",
            "retrieval_evaluation",
        }
    ):
        raise ValueError("analyze.kinds must select registered analysis job kinds")
    config["_config_path"] = str(Path(path).resolve())
    return config


def configure_environment(config):
    os.environ["HF_HOME"] = config["paths"]["model_cache"]
    os.environ["HF_HUB_CACHE"] = str(Path(config["paths"]["model_cache"]) / "hub")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    steps = int(config["train"]["checkpoint_interval_steps"])
    seconds = float(config["train"]["checkpoint_interval_seconds"])
    if steps < 0 or seconds < 0 or (steps == 0 and seconds == 0):
        raise ValueError("At least one positive checkpoint interval is required")
    os.environ["EVIGRAPH_CHECKPOINT_STEPS"] = str(steps)
    os.environ["EVIGRAPH_CHECKPOINT_SECONDS"] = str(seconds)
    offline = (
        "1" if config["runtime"]["offline"] or not config["runtime"]["download_models"] else "0"
    )
    os.environ.update(
        HF_HUB_OFFLINE=offline, TRANSFORMERS_OFFLINE=offline, HF_DATASETS_OFFLINE=offline
    )
