"""Sequential graph and verifier execution on the selected CPU or CUDA device."""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from protograph_fc.config import evidence_budget

from protograph_fc.science.artifacts import (
    atomic_json,
    fingerprint,
    validate_artifact,
    file_fingerprint,
)
from protograph_fc.science.architecture import available_sample
from protograph_fc.science.datasets import read_records
from protograph_fc.models.objectives import training_class_weights, weighted_cross_entropy
from protograph_fc.models.verifier import (
    EncoderFusionCollator,
    FusionEncoderVerifier,
    build_encoder_text,
    encoder_record,
    graph_feature_vector,
)
from protograph_fc.models.fusion import canonical_fuse_decision
from protograph_fc.graph.builder import build_graph_for_sample
from protograph_fc.graph.tensors import tensorize_graph
from protograph_fc.schemas import UnifiedSample
from protograph_fc.core import label_names, progress_iter
from protograph_fc.runtime import current_runtime
from .artifacts import checkpoint_identity, read_json, validate_config, validate_resources
from protograph_fc.models.baselines import build_encoder, parameter_counts
from .registry import preparation_id
from .statistics import classification_metrics
from .recovery import atomic_checkpoint, fit_resumable, publish_jsonl_once, resumable_artifact


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = current_runtime().deterministic


def move(value, device):
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    return value.to(device) if isinstance(value, torch.Tensor) else value


def prepared_path(root, config):
    return Path(root) / "prepared" / preparation_id(config).split(":")[1]


def prepare_data(root, config, entry, *, encoder=None, permit_fixture=False):
    protocol, splits, binding = validate_resources(
        entry,
        benchmark=config["benchmark"],
        split_protocol=config["split_protocol"],
        permit_fixture=permit_fixture,
    )
    if any(config[k] != binding[k] for k in binding if k != "resource_paths"):
        raise ValueError("Bound resource content changed")
    identity = fingerprint({"binding": binding, "mechanisms": config["mechanisms"]})
    target = prepared_path(root, config)
    if target.exists():
        validate_artifact(target, kind="experimental_data", identity=identity)
        return target
    if config["mechanisms"]["graph_conditioning"] and encoder is None:
        from protograph_fc.models.encoders import AtomEncoder

        model = protocol["encoders"]["graph"]
        encoder = AtomEncoder(
            model_name=model["model"],
            revision=model["revision"],
            dimension=1024,
            device=current_runtime().device,
        )
    with resumable_artifact(
        target, kind="experimental_data", identity=identity, dependencies=binding
    ) as stage:
        for split, samples in splits.items():
            completed = stage / (split + ".complete.json")
            if completed.exists():
                if read_json(completed)["sha256"] != file_fingerprint(stage / (split + ".pt")):
                    raise ValueError("Completed prepared partition changed")
                continue
            evidence = {
                r["sample_id"]: r["hits"]
                for r in read_records(
                    Path(entry["retrieval"]) / config["benchmark"] / (split + ".jsonl")
                )
            }
            data = []
            for sample in progress_iter(
                samples,
                enabled=current_runtime().progress,
                total=len(samples),
                desc="Prepare " + split,
                unit="sample",
            ):
                sample = available_sample(sample, config["mechanisms"]).model_copy(
                    update={"evidence": []}
                )
                hits = (
                    evidence[sample.sample_id] if config["mechanisms"]["retrieved_evidence"] else []
                )
                graph, tensor = None, None
                if config["mechanisms"]["graph_conditioning"]:
                    builder = {
                        **protocol["graph"]["builder"],
                        "mechanisms": config["mechanisms"],
                        "include_sample_evidence": False,
                        "max_retrieval_hits": evidence_budget(protocol),
                    }
                    graph = build_graph_for_sample(sample, hits, **builder)
                    tensor = tensorize_graph(
                        graph,
                        feature_dim=1040,
                        feature_backend="semantic_hybrid",
                        semantic_dim=1024,
                        metadata_feature_dim=16,
                        encoder=encoder,
                        embedding_revision=protocol["encoders"]["graph"]["revision"],
                    )
                data.append(
                    {
                        "sample": sample.model_dump(mode="json"),
                        "hits": hits,
                        "tensor": tensor,
                        "graph_summary": summarize(graph) if graph else {},
                    }
                )
            torch.save(data, stage / (split + ".pt"))
            atomic_json(completed, {"sha256": file_fingerprint(stage / (split + ".pt"))})
        atomic_json(stage / "protocol.json", protocol, replace=True)
    return target


def summarize(graph):
    from collections import Counter

    return {
        "num_nodes": len(graph.nodes),
        "num_edges": len(graph.edges),
        "node_counts": dict(Counter(n.node_type for n in graph.nodes)),
        "edge_counts": dict(Counter(e.edge_type for e in graph.edges)),
    }


def load_data(root, config):
    path = prepared_path(root, config)
    record = validate_artifact(path, kind="experimental_data")
    if (
        record["dependencies"]["dataset_fingerprint"] != config["dataset_fingerprint"]
        or record["dependencies"]["retrieval_fingerprint"] != config["retrieval_fingerprint"]
    ):
        raise ValueError("Prepared input lineage mismatch")
    data = {
        split: torch.load(path / (split + ".pt"), map_location="cpu", weights_only=False)
        for split in ("train", "val", "test")
    }
    return data, read_json(path / "protocol.json"), record["identity"]


def graph_model(config):
    return build_encoder(
        config["model_family"],
        **config["graph"],
        num_labels=config["classes"],
        mechanisms=config["mechanisms"],
    )


def checkpoint_payload(model, config, stage, *, graph_dependency=None, epoch, score):
    return {
        "schema_version": "evigraph-experimental-checkpoint-v3",
        "stage": stage,
        "runtime": current_runtime().record(),
        "execution_fingerprint": fingerprint(
            {
                "configuration": config["configuration_fingerprint"],
                "runtime": current_runtime().record()["runtime_fingerprint"],
            }
        ),
        "signature": {
            k: config[k]
            for k in (
                "configuration_fingerprint",
                "architecture_fingerprint",
                "dataset_fingerprint",
                "retrieval_fingerprint",
                "protocol_fingerprint",
                "seed",
                "model_family",
            )
        },
        "graph_dependency": graph_dependency,
        "state_dict": model.state_dict(),
        "selected_epoch": epoch,
        "validation_macro_f1": score,
        "selection": "validation_macro_f1",
        "parameters": parameter_counts(model),
    }


def fit(
    model,
    train,
    val,
    *,
    loss_fn,
    predict_fn,
    epochs,
    batch_size,
    accumulation,
    patience,
    lr,
    weight_decay,
    gradient_clip,
    seed,
    checkpoint_fn,
    amp=False,
    **recovery_options,
):
    """Run optimization with checkpoint-based interruption recovery."""
    return fit_resumable(
        model,
        train,
        val,
        loss_fn=loss_fn,
        predict_fn=predict_fn,
        epochs=epochs,
        batch_size=batch_size,
        accumulation=accumulation,
        patience=patience,
        lr=lr,
        weight_decay=weight_decay,
        gradient_clip=gradient_clip,
        seed=seed,
        checkpoint_fn=checkpoint_fn,
        amp=amp,
        **recovery_options,
    )


def prediction_row(sample, probabilities, *, level, **extra):
    return {
        "sample_id": sample.sample_id,
        "label_id": sample.label_id,
        "language": sample.language,
        "probabilities": list(map(float, probabilities)),
        "predicted_label_id": int(np.argmax(probabilities)),
        "level": level,
        **extra,
    }


def train_graph(root, config):
    validate_config(config)
    target = Path(root) / "runs" / config["run_id"] / "graph"
    if target.exists():
        validate_artifact(target, kind="graph_fit", identity=config["configuration_fingerprint"])
        return checkpoint_identity(target / "best.pt", config, stage="graph")
    seed_everything(config["seed"])
    data, _, data_id = load_data(root, config)
    device = torch.device(current_runtime().device)
    model = graph_model(config).to(device)
    weights = training_class_weights(
        [r["sample"]["label_id"] for r in data["train"]], config["classes"], device=device
    )

    def loss_fn(rows):
        outputs = [model(move(r["tensor"], device)) for r in rows]
        logits = torch.stack([o["graph_verdict_logits"] for o in outputs])
        labels = torch.tensor([r["sample"]["label_id"] for r in rows], device=device)
        return (
            weighted_cross_entropy(logits, labels, class_weights=weights)
            + 0.01 * torch.stack([o["relation_consistency_loss"] for o in outputs]).mean()
        )

    def predict_fn(rows):
        predictions = []
        for row in progress_iter(
            rows,
            enabled=current_runtime().progress,
            total=len(rows),
            desc="Graph validation",
            unit="sample",
        ):
            sample = UnifiedSample.model_validate(row["sample"])
            p = (
                model(move(row["tensor"], device))["graph_verdict_logits"]
                .softmax(-1)
                .cpu()
                .tolist()
            )
            predictions.append(prediction_row(sample, p, level="graph_only"))
        return validation_metrics(predictions, config["classes"])

    recovery = Path(root) / "recovery" / config["run_id"] / "graph"
    with resumable_artifact(
        target,
        kind="graph_fit",
        identity=config["configuration_fingerprint"],
        dependencies={"prepared": data_id},
    ) as stage:
        budget = config["budget"]
        history = fit(
            model,
            data["train"],
            data["val"],
            loss_fn=loss_fn,
            predict_fn=predict_fn,
            epochs=budget["graph_epochs"],
            batch_size=budget["graph_batch_size"],
            accumulation=1,
            patience=budget["graph_patience"],
            lr=budget["graph_lr"],
            weight_decay=budget["weight_decay"],
            gradient_clip=budget["gradient_clip"],
            seed=config["seed"],
            amp=current_runtime().precision,
            progress=current_runtime().progress,
            checkpoint_fn=lambda epoch, score: atomic_checkpoint(
                recovery / "best.pt",
                checkpoint_payload(model, config, "graph", epoch=epoch, score=score),
            ),
            recovery_dir=recovery,
            recovery_identity=fingerprint(
                {
                    "config": config["configuration_fingerprint"],
                    "prepared": data_id,
                    "stage": "graph",
                }
            ),
            checkpoint_steps=int(os.environ.get("EVIGRAPH_CHECKPOINT_STEPS", "25")),
            checkpoint_seconds=float(os.environ.get("EVIGRAPH_CHECKPOINT_SECONDS", "300")),
        )
        shutil.copy2(recovery / "best.pt", stage / "best.pt")
        shutil.copy2(recovery / "events.jsonl", stage / "events.jsonl")
        atomic_json(stage / "history.json", history, replace=True)
    return checkpoint_identity(target / "best.pt", config, stage="graph")


def load_graph(root, config, device=None):
    device = device or current_runtime().device
    path = Path(root) / "runs" / config["run_id"] / "graph/best.pt"
    identity = checkpoint_identity(path, config, stage="graph")
    model = graph_model(config).to(device)
    model.load_state_dict(
        torch.load(path, map_location=device, weights_only=False)["state_dict"], strict=True
    )
    return model.eval(), identity


def export_features(root, config):
    data, _, data_id = load_data(root, config)
    model, dependency = load_graph(root, config)
    target = Path(root) / "runs" / config["run_id"] / "features"
    if target.exists():
        validate_artifact(
            target,
            kind="graph_features",
            identity=fingerprint({"checkpoint": dependency, "prepared": data_id}),
        )
        return dependency
    diagnostic = {}
    with resumable_artifact(
        target,
        kind="graph_features",
        identity=fingerprint({"checkpoint": dependency, "prepared": data_id}),
        dependencies={"graph_checkpoint": dependency, "prepared": data_id},
    ) as stage:
        for split, rows in data.items():
            features = []
            with torch.no_grad():
                for row in progress_iter(
                    rows,
                    enabled=current_runtime().progress,
                    total=len(rows),
                    desc="Export graph features " + split,
                    unit="sample",
                ):
                    out = model(move(row["tensor"], current_runtime().device))
                    features.append(
                        {
                            "sample_id": row["sample"]["sample_id"],
                            "graph_features": graph_feature_vector(
                                out["graph_embedding"].detach(),
                                out["graph_verdict_logits"].detach(),
                                expected_dim=1536 + config["classes"],
                                strict=True,
                            ),
                            "graph_probabilities": out["graph_verdict_logits"]
                            .softmax(-1)
                            .cpu()
                            .tolist(),
                            "graph_logits": out["graph_verdict_logits"].cpu().tolist(),
                            "evidence_ids": out["evidence_ids"],
                            "beta": out["evidence_pooling_weights"].cpu().tolist(),
                            "exposure": "in_sample_train"
                            if split == "train"
                            else "unseen_" + split,
                        }
                    )
            torch.save(features, stage / (split + ".pt"))
            if split in {"train", "val"}:
                probs = np.array([f["graph_probabilities"] for f in features])
                labels = np.array([r["sample"]["label_id"] for r in rows])
                diagnostic[split] = {
                    "n": len(rows),
                    "accuracy": float((probs.argmax(1) == labels).mean()),
                    "mean_confidence": float(probs.max(1).mean()),
                    "mean_entropy": float(
                        -(probs * np.log(np.maximum(probs, 1e-12))).sum(1).mean()
                    ),
                    "mean_true_class_nll": float(
                        -np.log(np.maximum(probs[np.arange(len(rows)), labels], 1e-12)).mean()
                    ),
                }
        atomic_json(
            stage / "stacking_diagnostic.json",
            {
                "contract": config["stacking"],
                "train_validation": diagnostic,
                "decision": "retain pre-registered sequential stacking; no test-based method selection; cross-fitting is a separate future design",
            },
            replace=True,
        )
    return dependency


def verifier_components(config, protocol, device=None):
    device = device or current_runtime().device
    from transformers import AutoTokenizer, CLIPImageProcessor

    text, vision = protocol["encoders"]["verifier_text"], protocol["encoders"]["verifier_vision"]
    tokenizer = AutoTokenizer.from_pretrained(
        text["model"], revision=text["revision"], local_files_only=True
    )
    processor = (
        CLIPImageProcessor.from_pretrained(
            vision["model"], revision=vision["revision"], local_files_only=True
        )
        if config["mechanisms"]["claim_images"]
        else None
    )
    dim = 1536 + config["classes"] if config["mechanisms"]["graph_conditioning"] else 0
    model = FusionEncoderVerifier(
        text_model_name=text["model"],
        text_revision=text["revision"],
        vision_model_name=vision["model"],
        vision_revision=vision["revision"],
        graph_feature_dim=dim,
        fusion_hidden_dim=512,
        num_labels=config["classes"],
        dropout=0.2,
        freeze_vision=True,
        mechanisms=config["mechanisms"],
        auxiliary_losses=False,
    ).to(device)
    collator = EncoderFusionCollator(
        tokenizer,
        processor,
        max_length=512,
        graph_feature_dim=dim,
        max_images_per_sample=1,
        strict_graph_features=True,
    )
    return model, collator


def examples(root, config, data):
    enabled = config["mechanisms"]["graph_conditioning"]
    dependency = None
    features = {s: {} for s in data}
    if enabled:
        path = Path(root) / "runs" / config["run_id"] / "features"
        record = validate_artifact(path, kind="graph_features")
        dependency = checkpoint_identity(
            Path(root) / "runs" / config["run_id"] / "graph/best.pt", config, stage="graph"
        )
        if record["dependencies"]["graph_checkpoint"] != dependency:
            raise ValueError("Graph features do not derive from the current exact checkpoint")
        for split, rows in data.items():
            items = torch.load(path / (split + ".pt"), map_location="cpu", weights_only=False)
            features[split] = {r["sample_id"]: r for r in items}
            if len(items) != len(features[split]) or set(features[split]) != {
                r["sample"]["sample_id"] for r in rows
            }:
                raise ValueError("Graph feature partition coverage mismatch")
    output = {}
    for split, rows in data.items():
        output[split] = []
        for row in rows:
            sample = available_sample(
                UnifiedSample.model_validate(row["sample"]), config["mechanisms"]
            )
            feature = features[split].get(sample.sample_id, {})
            if enabled and feature["exposure"] != (
                "in_sample_train" if split == "train" else "unseen_" + split
            ):
                raise ValueError("Partition exposure mismatch")
            record = encoder_record(
                sample,
                retrieved_evidence=row["hits"],
                graph_summary=row["graph_summary"],
                mechanisms=config["mechanisms"],
            )
            output[split].append(
                {
                    "sample_id": sample.sample_id,
                    "label_id": sample.label_id,
                    "image_paths": sample.claim_image_paths,
                    "text": build_encoder_text(record),
                    "graph_features": feature.get("graph_features", []),
                    "graph_probabilities": feature.get("graph_probabilities"),
                    "sample": sample,
                    "evidence_ids": feature.get("evidence_ids", []),
                    "beta": feature.get("beta", []),
                }
            )
    return output, dependency


def fused_probabilities(config, verifier, graph):
    decision = canonical_fuse_decision(
        verifier_probs=verifier, graph_probs=graph, config=config["prediction_policy"]
    )
    return [decision["scores"][name] for name in label_names(config["classes"])]


def verifier_batch(model, collator, rows, device):
    batch = move(collator(rows), device)
    labels = batch.pop("labels")
    batch.pop("sample_ids")
    return model(**batch), labels


def predict_examples(model, collator, rows, config, *, batch_size=16, device=None):
    device = device or current_runtime().device
    system, verifier, graph = [], [], []
    model.eval()
    with torch.no_grad():
        for start in progress_iter(
            range(0, len(rows), batch_size),
            enabled=current_runtime().progress,
            total=(len(rows) + batch_size - 1) // batch_size,
            desc="Verifier inference " + (rows[0]["sample"].split if rows else "empty"),
            unit="batch",
        ):
            chunk = rows[start : start + batch_size]
            out, _ = verifier_batch(model, collator, chunk, device)
            for row, vp in zip(chunk, out["logits"].softmax(-1).cpu().tolist()):
                gp = row["graph_probabilities"]
                system.append(
                    prediction_row(
                        row["sample"],
                        fused_probabilities(config, vp, gp),
                        level="full_system" if gp is not None else "graph_free",
                        evidence_ids=row["evidence_ids"],
                        beta=row["beta"],
                    )
                )
                verifier.append(prediction_row(row["sample"], vp, level="verifier_component"))
                if gp is not None:
                    graph.append(prediction_row(row["sample"], gp, level="graph_only"))
    return system, verifier, graph


def train_verifier(root, config):
    validate_config(config)
    seed_everything(config["seed"])
    data, protocol, data_id = load_data(root, config)
    sets, dependency = examples(root, config, data)
    target = Path(root) / "runs" / config["run_id"] / "verifier"
    if target.exists():
        validate_artifact(target, kind="verifier_fit", identity=config["configuration_fingerprint"])
        return checkpoint_identity(
            target / "best.pt", config, stage="verifier", graph_dependency=dependency
        )
    model, collator = verifier_components(config, protocol)
    if hasattr(model.text_encoder, "gradient_checkpointing_enable"):
        model.text_encoder.gradient_checkpointing_enable()
    weights = training_class_weights(
        [r["label_id"] for r in sets["train"]], config["classes"], device=current_runtime().device
    )

    def loss_fn(rows):
        output, labels = verifier_batch(model, collator, rows, current_runtime().device)
        return weighted_cross_entropy(output["logits"], labels, class_weights=weights)

    def predict_fn(rows):
        predictions, _, _ = predict_examples(model, collator, rows, config)
        return validation_metrics(predictions, config["classes"])

    recovery = Path(root) / "recovery" / config["run_id"] / "verifier"
    with resumable_artifact(
        target,
        kind="verifier_fit",
        identity=config["configuration_fingerprint"],
        dependencies={"graph_checkpoint": dependency, "prepared": data_id},
    ) as stage:
        budget = config["budget"]
        history = fit(
            model,
            sets["train"],
            sets["val"],
            loss_fn=loss_fn,
            predict_fn=predict_fn,
            epochs=budget["verifier_epochs"],
            batch_size=budget["verifier_batch_size"],
            accumulation=budget["verifier_accumulation"],
            patience=budget["verifier_patience"],
            lr=budget["verifier_lr"],
            weight_decay=budget["weight_decay"],
            gradient_clip=budget["gradient_clip"],
            seed=config["seed"],
            amp=current_runtime().precision,
            progress=current_runtime().progress,
            checkpoint_fn=lambda epoch, score: atomic_checkpoint(
                recovery / "best.pt",
                checkpoint_payload(
                    model, config, "verifier", graph_dependency=dependency, epoch=epoch, score=score
                ),
            ),
            recovery_dir=recovery,
            recovery_identity=fingerprint(
                {
                    "config": config["configuration_fingerprint"],
                    "prepared": data_id,
                    "graph": dependency,
                    "stage": "verifier",
                }
            ),
            checkpoint_steps=int(os.environ.get("EVIGRAPH_CHECKPOINT_STEPS", "25")),
            checkpoint_seconds=float(os.environ.get("EVIGRAPH_CHECKPOINT_SECONDS", "300")),
        )
        shutil.copy2(recovery / "best.pt", stage / "best.pt")
        shutil.copy2(recovery / "events.jsonl", stage / "events.jsonl")
        atomic_json(stage / "history.json", history, replace=True)
    return checkpoint_identity(
        target / "best.pt", config, stage="verifier", graph_dependency=dependency
    )


def infer(root, config):
    data, protocol, _ = load_data(root, config)
    sets, dependency = examples(root, config, data)
    directory = Path(root) / "runs" / config["run_id"]
    path = directory / "verifier/best.pt"
    checkpoint_identity(path, config, stage="verifier", graph_dependency=dependency)
    model, collator = verifier_components(config, protocol)
    model.load_state_dict(
        torch.load(path, map_location=current_runtime().device, weights_only=False)["state_dict"],
        strict=True,
    )
    predictions, verifier, graph = predict_examples(model, collator, sets["test"], config)
    publish_jsonl_once(directory / "system_predictions.jsonl", predictions)
    publish_jsonl_once(directory / "verifier_predictions.jsonl", verifier)
    if graph:
        publish_jsonl_once(directory / "graph_predictions.jsonl", graph)
    return dependency


class RebuildingSystem:
    """Same graph/verifier encoders and decision policy as offline prediction."""

    def __init__(
        self, config, protocol, graph_model, verifier, collator, node_encoder, *, device=None
    ):
        device = device or current_runtime().device
        self.config, self.protocol, self.graph = config, protocol, graph_model
        self.verifier, self.collator, self.node_encoder, self.device = (
            verifier,
            collator,
            node_encoder,
            device,
        )

    def __call__(self, sample, hits, *, metadata_only=False, graph_masked=False):
        sample = available_sample(sample, self.config["mechanisms"]).model_copy(
            update={"evidence": []}
        )
        hits = hits if self.config["mechanisms"]["retrieved_evidence"] else []
        graph, features, gp, beta, ids = None, [], None, [], []
        if graph_masked and self.verifier.graph_projection is None:
            raise ValueError(
                "Graph-masked inference requires the graph-conditioned verifier checkpoint"
            )
        if self.graph is not None and not graph_masked:
            builder = {
                **self.protocol["graph"]["builder"],
                "mechanisms": self.config["mechanisms"],
                "include_sample_evidence": False,
                "max_retrieval_hits": evidence_budget(self.protocol),
            }
            graph = build_graph_for_sample(sample, hits, **builder)
            tensor = tensorize_graph(
                graph,
                feature_dim=1040,
                feature_backend="metadata_only" if metadata_only else "semantic_hybrid",
                semantic_dim=1024,
                metadata_feature_dim=16,
                encoder=None if metadata_only else self.node_encoder,
                embedding_revision=self.protocol["encoders"]["graph"]["revision"],
            )
            self.graph.eval()
            with torch.no_grad():
                out = self.graph(move(tensor, self.device))
            features = graph_feature_vector(
                out["graph_embedding"],
                out["graph_verdict_logits"],
                expected_dim=1536 + self.config["classes"],
                strict=True,
            )
            gp, beta, ids = (
                out["graph_verdict_logits"].softmax(-1).cpu().tolist(),
                out["evidence_pooling_weights"].cpu().tolist(),
                out["evidence_ids"],
            )
        text_switches = dict(self.config["mechanisms"])
        if graph_masked:
            text_switches["graph_conditioning"] = False
            features = [0.0] * (1536 + self.config["classes"])
        record = encoder_record(
            sample, retrieved_evidence=hits, graph=graph, mechanisms=text_switches
        )
        text = build_encoder_text(record)
        images = sample.claim_image_paths
        if metadata_only:
            text = "[METADATA] " + str(
                {
                    "claim_image_count": len(images),
                    "evidence_count": len(hits),
                    "graph": summarize(graph) if graph else {},
                }
            )
            images = []
        row = {
            "text": text,
            "image_paths": images,
            "graph_features": features,
            "label_id": sample.label_id,
            "sample_id": sample.sample_id,
        }
        self.verifier.eval()
        hook = (
            self.verifier.graph_projection.register_forward_hook(
                lambda module, args, output: torch.zeros_like(output)
            )
            if graph_masked
            else None
        )
        try:
            with torch.no_grad():
                out, _ = verifier_batch(self.verifier, self.collator, [row], self.device)
        finally:
            if hook is not None:
                hook.remove()
        vp = out["logits"][0].softmax(-1).cpu().tolist()
        probabilities = vp if graph_masked else fused_probabilities(self.config, vp, gp)
        predicted = int(np.argmax(probabilities))
        return {
            "probabilities": probabilities,
            "predicted_label_id": predicted,
            "predicted_label_name": label_names(self.config["classes"])[predicted],
            "confidence": float(probabilities[predicted]),
            "evidence_ids": ids if graph is not None else [h["atom_id"] for h in hits],
            "beta": beta,
            "graph_probabilities": gp,
            "verifier_probabilities": vp,
            "rebuilt_graph_evidence_ids": graph.evidence_atom_ids if graph else [],
            "verifier_text": text,
            "graph_summary": summarize(graph) if graph else {},
            "prediction_kind": "graph_masked_verifier_component"
            if graph_masked
            else "canonical_system",
            "graph_mask_policy": "projected graph vector zero; graph summary suppressed; pV only"
            if graph_masked
            else None,
        }


def load_system(root, config):
    data, protocol, _ = load_data(root, config)
    graph, dependency = (
        load_graph(root, config) if config["mechanisms"]["graph_conditioning"] else (None, None)
    )
    model, collator = verifier_components(config, protocol)
    path = Path(root) / "runs" / config["run_id"] / "verifier/best.pt"
    checkpoint_identity(path, config, stage="verifier", graph_dependency=dependency)
    model.load_state_dict(
        torch.load(path, map_location=current_runtime().device, weights_only=False)["state_dict"],
        strict=True,
    )
    from protograph_fc.models.encoders import AtomEncoder

    enc = protocol["encoders"]["graph"]
    node_encoder = (
        AtomEncoder(
            model_name=enc["model"],
            revision=enc["revision"],
            dimension=1024,
            device=current_runtime().device,
        )
        if graph
        else None
    )
    return RebuildingSystem(config, protocol, graph, model, collator, node_encoder), data, protocol


def validation_metrics(predictions, classes):
    from sklearn.metrics import classification_report

    metrics = classification_metrics(predictions, classes)
    metrics["classification_report_text"] = classification_report(
        [row["label_id"] for row in predictions],
        [row["predicted_label_id"] for row in predictions],
        labels=list(range(classes)),
        target_names=label_names(classes),
        digits=4,
        zero_division=0,
    )
    return metrics
