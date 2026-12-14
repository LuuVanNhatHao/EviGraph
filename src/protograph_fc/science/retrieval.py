from __future__ import annotations
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice
import numpy as np
from dateutil.parser import parse
from protograph_fc.models.indexes import BM25Index
from protograph_fc.models.encoders import build_text_encoder
from protograph_fc.models.indexes import VectorIndex
from protograph_fc.core import progress_iter, set_progress_postfix
from protograph_fc.schemas import UnifiedSample
from .artifacts import (
    artifact_writer,
    atomic_json,
    file_fingerprint,
    fingerprint,
    namespace,
    validate_artifact,
    write_jsonl,
)
from .datasets import read_records, sample_contract
from .features import evidence_semantics, normalized_text, source_domain
from .protocol import (
    ProtocolError,
    assert_bound,
    require_immutable_revision,
    validate_encoder_scope,
)
from .datasets import load_manifest_bundle
from .architecture import available_sample


def _annotation_flag(value) -> bool:
    if not isinstance(value, dict):
        return False
    return any(
        (key in {"gold_evidence", "annotation_context"} and bool(item)) or _annotation_flag(item)
        for key, item in value.items()
    )


def resolve_retrieval(protocol: dict) -> dict:
    policy = copy.deepcopy(protocol["retrieval"])
    if policy.get("normalization") != "positive_minmax_per_query_channel":
        raise ProtocolError("Unknown retrieval normalization")
    if set(policy["candidate_pools"]) != {"sparse", "dense", "visual"} or any(
        int(v) < 0 for v in policy["candidate_pools"].values()
    ):
        raise ProtocolError("Explicit non-negative candidate pools are required")
    if any(float(v) < 0 for v in policy["weights"].values()) or not any(policy["weights"].values()):
        raise ProtocolError("Invalid hybrid weights")
    return policy


def training_corpus(samples, protocol: dict, *, independent_documents=()) -> list[dict]:
    """Filter *before* deduplication, corpus statistics, or any encoder/index access."""
    rows = []
    for sample in samples:
        if sample.dataset != protocol["benchmark"] or sample.split != "train":
            continue
        contract = sample_contract(sample)
        if contract["task"] != protocol["task"]:
            raise ProtocolError("Training evidence task mismatch")
        for atom in sample.evidence:
            if atom.split != "train" or atom.dataset != protocol["benchmark"]:
                continue
            if atom.source_type == "claim" or atom.atom_type == "claim_sentence":
                continue
            if _annotation_flag(atom.metadata) or _annotation_flag(atom.provenance):
                continue
            origin = atom.metadata.get("evidence_origin") or atom.provenance.get("origin")
            if origin not in {
                "training_associated_document",
                "training_social_context_observation",
                "independent_external_document",
            }:
                raise ProtocolError(
                    "Evidence origin must be explicit; annotation contexts cannot become retrieved documents"
                )
            if (
                protocol["benchmark"] == "M4FC"
                and origin == "independent_external_document"
                and not protocol.get("RIS", {}).get("enabled")
            ):
                raise ProtocolError("M4FC external evidence requires explicitly enabled RIS")
            rows.append(
                {
                    "dataset": protocol["benchmark"],
                    "split": "train",
                    "sample_ids": [sample.sample_id],
                    "atom_id": atom.atom_id,
                    "text": atom.text or "",
                    "image_path": atom.image_path,
                    "image_url": atom.image_url,
                    "url": atom.url,
                    "source_id": atom.source_id,
                    "published_at": atom.published_at,
                    "origin": origin,
                    **(
                        {"source_snapshot": copy.deepcopy(atom.provenance["source_snapshot"])}
                        if atom.provenance.get("source_snapshot")
                        else {}
                    ),
                }
            )
    for row in independent_documents:
        if protocol["benchmark"] == "M4FC" and not protocol.get("RIS", {}).get("enabled"):
            raise ProtocolError(
                "M4FC RIS documents require an explicitly enabled, separately fingerprinted protocol"
            )
        if protocol["benchmark"] == "M4FC" and not row.get("sample_ids"):
            raise ProtocolError("M4FC RIS documents must have explicit training-query owners")
        if row.get("split") != "train" or row.get("dataset") != protocol["benchmark"]:
            continue
        if row.get("origin") != "independent_external_document" or _annotation_flag(row):
            raise ProtocolError("External evidence provenance/annotation gate failed")
        if not row.get("url") or not row.get("text"):
            raise ProtocolError(
                "Independent external documents require URL and observed document text"
            )
        rows.append(
            {
                k: row.get(k)
                for k in (
                    "dataset",
                    "split",
                    "sample_ids",
                    "atom_id",
                    "text",
                    "image_path",
                    "image_url",
                    "url",
                    "source_id",
                    "published_at",
                    "origin",
                )
            }
        )
    dedup = {}
    for row in sorted(rows, key=fingerprint):
        row["sample_ids"] = sorted(set(row.get("sample_ids") or []))
        path = Path(row["image_path"]) if row.get("image_path") else None
        image_hash = file_fingerprint(path) if path is not None and path.is_file() else None
        row["image_path"] = str(path) if image_hash else None
        text = evidence_semantics(row)
        if not text and not image_hash:
            continue
        key = fingerprint(
            {
                "benchmark": row["dataset"],
                "text": normalized_text(text),
                "url": row.get("url"),
                "image_sha256": image_hash,
                "published_at": row.get("published_at"),
                "origin": row["origin"],
            }
        )
        if key in dedup:
            existing = dedup[key]
            existing["sample_ids"] = sorted(set(existing["sample_ids"]) | set(row["sample_ids"]))
            existing["sample_id"] = existing["sample_ids"][0] if existing["sample_ids"] else None
            existing["provenance"]["owners"] = existing["sample_ids"]
            existing["provenance"]["original_atom_ids"] = sorted(
                set(existing["provenance"]["original_atom_ids"]) | {str(row.get("atom_id") or key)}
            )
            continue
        dedup[key] = {
            "corpus_id": key,
            "atom_id": key,
            "dataset": row["dataset"],
            "dataset_name": row["dataset"],
            "split": "train",
            "sample_ids": row["sample_ids"],
            "sample_id": row["sample_ids"][0] if row["sample_ids"] else None,
            "source_type": "retrieved",
            "source_id": row.get("source_id") or row.get("url"),
            "source_domain": source_domain(row.get("url") or row.get("source_id")),
            "text": text,
            "url": row.get("url"),
            "image_path": row["image_path"],
            "image_url": row.get("image_url"),
            "image_sha256": image_hash,
            "published_at": row.get("published_at"),
            "provenance": {
                "origin": row["origin"],
                "owners": row["sample_ids"],
                "partition": "train",
                "original_atom_ids": [str(row.get("atom_id") or key)],
            },
        }
        if row.get("source_snapshot"):
            dedup[key]["provenance"]["source_snapshot"] = row["source_snapshot"]
    return [dedup[key] for key in sorted(dedup)]


def assert_membership(rows: list[dict], protocol: dict, train_ids: set[str] | None = None) -> None:
    for row in rows:
        if (
            row.get("dataset") != protocol["benchmark"]
            or row.get("split") != "train"
            or row.get("source_type") != "retrieved"
        ):
            raise ProtocolError("Physical index membership violation")
        owners = set(row.get("sample_ids") or [])
        if train_ids is not None and not owners.issubset(train_ids):
            raise ProtocolError("Index document has a held-out/unrecognized owner")
        if row.get("provenance", {}).get("partition") != "train" or row["provenance"].get(
            "owners"
        ) != row.get("sample_ids"):
            raise ProtocolError("Index provenance lacks train membership")
        ris_source = protocol.get("RIS", {}).get("source_manifest_git_blob")
        if (
            protocol["benchmark"] == "M4FC"
            and ris_source
            and row["provenance"].get("source_snapshot", {}).get("source_manifest_git_blob")
            != ris_source
        ):
            raise ProtocolError("RIS index document lacks its pinned acquisition provenance")


def _encoder_config(policy: dict) -> dict:
    enc = policy["dense_encoder"]
    return {
        "backend": "sentence_transformers",
        "model_name": enc["model"],
        "revision": enc["revision"],
        "dimension": enc["dimension"],
        "device": "auto",
    }


def _image_batches(image_extractor, paths, *, batch_size, workers, executor=None):
    if not paths:
        return
    # Initialize the existing lazy CLIP model once before sharing it for inference.
    yield 0, image_extractor.extract_batch(paths[:batch_size], include_hash=False)
    starts = range(batch_size, len(paths), batch_size)
    if not workers:
        for start in starts:
            yield (
                start,
                image_extractor.extract_batch(
                    paths[start : start + batch_size], include_hash=False
                ),
            )
        return
    with (
        nullcontext(executor) if executor is not None else ThreadPoolExecutor(max_workers=workers)
    ) as pool:
        pending = deque()
        for start in starts:
            pending.append(
                (
                    start,
                    pool.submit(
                        image_extractor.extract_batch,
                        paths[start : start + batch_size],
                        include_hash=False,
                    ),
                )
            )
            if len(pending) >= workers:
                offset, future = pending.popleft()
                yield offset, future.result()
        while pending:
            offset, future = pending.popleft()
            yield offset, future.result()


def _encode_index_images(image_extractor, paths, *, batch_size, progress, workers=0, executor=None):
    """Bound decoded images/tensors to the configured batch and prefetch workers."""
    from tqdm.auto import tqdm

    vectors = None
    for start, features in tqdm(
        _image_batches(
            image_extractor, paths, batch_size=batch_size, workers=workers, executor=executor
        ),
        total=(len(paths) + batch_size - 1) // batch_size,
        desc="Encoding index images",
        unit="batch",
        disable=not progress,
    ):
        batch_paths = paths[start : start + batch_size]
        batch = np.asarray([feature["vector"] for feature in features], dtype=np.float32)
        if (
            batch.ndim != 2
            or batch.shape[0] != len(batch_paths)
            or batch.shape[1] == 0
            or not np.isfinite(batch).all()
        ):
            raise ValueError("Image encoder must return one finite vector per image")
        if vectors is None:
            vectors = np.empty((len(paths), batch.shape[1]), dtype=np.float32)
        if batch.shape[1] != vectors.shape[1]:
            raise ValueError("Image encoder vector dimensions changed between batches")
        vectors[start : start + len(batch_paths)] = batch
        del features, batch
    return vectors


def build_index(
    samples,
    protocol: dict,
    *,
    artifact_root: str | Path,
    encoder=None,
    image_extractor=None,
    independent_documents=(),
    permit_smoke: bool = False,
    image_batch_size: int = 16,
) -> Path:
    if type(image_batch_size) is not int or image_batch_size < 1:
        raise ValueError("image_batch_size must be a positive integer")
    assert_bound(protocol, permit_smoke=permit_smoke)
    validate_encoder_scope(
        protocol,
        permit_smoke=permit_smoke,
        injected=encoder is not None or image_extractor is not None,
    )
    policy = resolve_retrieval(protocol)
    from protograph_fc.runtime import current_runtime, encode_texts

    runtime = current_runtime()
    backend = "numpy" if permit_smoke else runtime.index_backend
    samples = list(samples)
    if not permit_smoke:
        for model in (policy["dense_encoder"], policy["image_encoder"]):
            require_immutable_revision(model["revision"])
        train = sorted(
            (s for s in samples if s.dataset == protocol["benchmark"] and s.split == "train"),
            key=lambda s: s.sample_id,
        )
        if (
            fingerprint([s.model_dump(mode="json") for s in train])
            != protocol["manifest_fingerprints"]["train"]
        ):
            raise ProtocolError("Index input must match the bound training manifest exactly")
    rows = training_corpus(samples, protocol, independent_documents=independent_documents)
    train_ids = {
        s.sample_id for s in samples if s.dataset == protocol["benchmark"] and s.split == "train"
    }
    assert_membership(rows, protocol, train_ids)
    # Held-out data are deliberately absent from index identity/statistics and encoder inputs.
    contract = {
        "benchmark": protocol["benchmark"],
        "task": protocol["task"],
        "protocol_id": protocol["protocol_id"],
        "retrieval": policy,
        "evidence_policy": protocol["evidence_policy"],
        "feature_schema": protocol["features"],
        "graph_schema": protocol["graph"]["schema_version"],
        "implementation": protocol["implementation_fingerprint"],
        "training_manifest": protocol["manifest_fingerprints"]["train"],
    }
    membership = fingerprint(rows)
    identity = fingerprint(
        {
            "contract": contract,
            "train_membership": membership,
            "encoder_backend": "injected_synthetic"
            if encoder is not None and permit_smoke
            else "sentence_transformers",
            "vector_backend": backend,
            "text_inference": runtime.text_encoding(),
        }
    )
    target = namespace(artifact_root, protocol, "indexes", identity)
    if target.exists():
        validate_artifact(target, kind="indexes", identity=identity, progress=runtime.progress)
        return target
    text_rows = [r for r in rows if r["text"]]
    image_rows = [r for r in rows if r["image_path"]]
    if text_rows and encoder is None:
        if policy["dense_encoder"]["revision"] == "SERVER_REQUIRED_PIN":
            raise ProtocolError("SERVER_REQUIRED: pin BGE-M3 revision before embedding extraction")
        encoder = build_text_encoder(_encoder_config(policy))
    if image_rows and image_extractor is None:
        if policy["image_encoder"]["revision"] == "SERVER_REQUIRED_PIN":
            raise ProtocolError("SERVER_REQUIRED: pin CLIP revision before visual indexing")
        from protograph_fc.models.encoders import ImageFeatureExtractor

        image_extractor = ImageFeatureExtractor(
            backend="clip",
            model_name=policy["image_encoder"]["model"],
            revision=policy["image_encoder"]["revision"],
            device="auto",
        )
    with artifact_writer(
        target,
        kind="indexes",
        identity=identity,
        progress=runtime.progress,
        dependencies={
            "training_membership": membership,
            "contract": contract,
            "vector_backend": backend,
            "text_inference": runtime.text_encoding(),
        },
    ) as stage:
        write_jsonl(stage / "doc_store.jsonl", rows)
        bm25 = BM25Index(**policy["bm25"]).fit(
            [(r["corpus_id"], r["text"]) for r in text_rows],
            show_progress=runtime.progress,
        )
        bm25.save(stage / "text_bm25.pkl", show_progress=runtime.progress)
        del bm25
        if text_rows:
            vectors = np.asarray(
                encode_texts(
                    encoder,
                    [r["text"] for r in text_rows],
                    show_progress=runtime.progress,
                    desc="Encoding index texts",
                    runtime=runtime,
                ),
                dtype=np.float32,
            )
            dense = VectorIndex(vectors.shape[1], backend=backend, require_faiss=False)
            dense.add(
                [r["corpus_id"] for r in text_rows],
                vectors,
                show_progress=runtime.progress,
                desc="Building text index",
            )
            dense.save(
                stage / "text_dense.pkl", show_progress=runtime.progress, desc="Saving text index"
            )
            del dense, vectors
        if image_rows:
            vectors = _encode_index_images(
                image_extractor,
                [r["image_path"] for r in image_rows],
                batch_size=image_batch_size,
                progress=runtime.progress,
                workers=runtime.num_workers,
            )
            visual = VectorIndex(vectors.shape[1], backend=backend, require_faiss=False)
            visual.add(
                [r["corpus_id"] for r in image_rows],
                vectors,
                show_progress=runtime.progress,
                desc="Building image index",
            )
            visual.save(
                stage / "image_dense.pkl", show_progress=runtime.progress, desc="Saving image index"
            )
        atomic_json(stage / "retrieval_policy.json", policy)
        atomic_json(stage / "index_contract.json", contract)
        atomic_json(
            stage / "index_stats.json",
            {
                "documents": len(rows),
                "text_documents": len(text_rows),
                "image_documents": len(image_rows),
                "membership_fingerprint": membership,
                "training_owner_ids": sorted(train_ids),
                "scope": protocol["scope"],
                "vector_backend": backend,
                "image_batch_size": image_batch_size if image_rows else None,
                "text_encoding": getattr(encoder, "encoding_stats", None) if text_rows else None,
                "independent_documents": sum(
                    r["provenance"]["origin"] == "independent_external_document" for r in rows
                ),
            },
        )
    return target


def _date(value) -> datetime | None:
    if not value:
        return None
    try:
        date = parse(str(value))
        return date.astimezone(timezone.utc).replace(tzinfo=None) if date.tzinfo else date
    except (ValueError, TypeError, OverflowError):
        return None


def _normalize(scores: list[tuple[str, float]]) -> dict[str, float]:
    values = {key: float(value) for key, value in scores if np.isfinite(value) and value > 0}
    if not values:
        return {}
    low, high = min(values.values()), max(values.values())
    if high == low:
        return {key: 1.0 for key in values}
    return {key: (value - low) / (high - low) for key, value in values.items()}


class CanonicalRetriever:
    """One search and evidence schema consumed by both batch retrieval and online inference."""

    def __init__(
        self,
        index_root: str | Path,
        protocol: dict,
        *,
        encoder=None,
        image_extractor=None,
        permit_smoke=False,
        show_progress=False,
    ):
        from protograph_fc.runtime import current_runtime

        self.runtime = current_runtime()
        vector_device = self.runtime.vector_search_device
        use_gpu = False if vector_device == "cpu" else vector_device
        assert_bound(protocol, permit_smoke=permit_smoke)
        validate_encoder_scope(
            protocol,
            permit_smoke=permit_smoke,
            injected=encoder is not None or image_extractor is not None,
        )
        record = validate_artifact(index_root, kind="indexes", progress=show_progress)
        self.root, self.protocol = Path(index_root), protocol
        self.policy = resolve_retrieval(protocol)
        contract = json.loads((self.root / "index_contract.json").read_text())
        expected_contract = {
            "benchmark": protocol["benchmark"],
            "task": protocol["task"],
            "protocol_id": protocol["protocol_id"],
            "retrieval": self.policy,
            "evidence_policy": protocol["evidence_policy"],
            "feature_schema": protocol["features"],
            "graph_schema": protocol["graph"]["schema_version"],
            "implementation": protocol["implementation_fingerprint"],
            "training_manifest": protocol["manifest_fingerprints"]["train"],
        }
        if contract != expected_contract:
            raise ProtocolError("Historical/incompatible retrieval contract")
        rows = read_records(self.root / "doc_store.jsonl")
        stats = json.loads((self.root / "index_stats.json").read_text())
        assert_membership(rows, protocol, set(stats["training_owner_ids"]))
        if fingerprint(rows) != record["dependencies"]["training_membership"]:
            raise ProtocolError("Index membership fingerprint mismatch")
        self.docs = {r["corpus_id"]: r for r in rows}
        self.bm25 = BM25Index.load(self.root / "text_bm25.pkl", show_progress=show_progress)
        self.dense = (
            VectorIndex.load(
                self.root / "text_dense.pkl",
                show_progress=show_progress,
                desc="Loading text index",
                use_gpu=use_gpu,
            )
            if (self.root / "text_dense.pkl").exists()
            else None
        )
        self.visual = (
            VectorIndex.load(
                self.root / "image_dense.pkl",
                show_progress=show_progress,
                desc="Loading image index",
                use_gpu=use_gpu,
            )
            if (self.root / "image_dense.pkl").exists()
            else None
        )
        self.encoder = encoder or (
            build_text_encoder(_encoder_config(self.policy)) if self.dense is not None else None
        )
        if self.runtime.vector_device.startswith("cuda") and any(
            index is not None and index.accelerator not in {"faiss_gpu", "torch_cuda"}
            for index in (self.dense, self.visual)
        ):
            raise RuntimeError(
                "Explicit CUDA vector search could not initialize; check GPU memory or set runtime.vector_device: cpu/auto"
            )
        self.execution = {
            **self.runtime.preparation(),
            "dense_accelerator": self.dense.accelerator if self.dense is not None else None,
            "visual_accelerator": self.visual.accelerator if self.visual is not None else None,
        }
        self.image_extractor = image_extractor
        if self.visual is not None and image_extractor is None:
            from protograph_fc.models.encoders import ImageFeatureExtractor

            self.image_extractor = ImageFeatureExtractor(
                backend="clip",
                model_name=self.policy["image_encoder"]["model"],
                revision=self.policy["image_encoder"]["revision"],
                device="auto",
            )

    def search_sample(self, sample: UnifiedSample, *, top_k: int | None = None) -> list[dict]:
        return self._search_sample(sample, top_k=top_k)

    def _search_sample(
        self, sample, *, top_k=None, dense_input=None, image_inputs=None, sparse_initial=None
    ):
        if (
            sample.dataset != self.protocol["benchmark"]
            or sample_contract(sample)["task"] != self.protocol["task"]
        ):
            raise ProtocolError("Query benchmark/task mismatch")

        def allowed(key):
            doc = self.docs[key]
            if self.policy["exclude_self"] and sample.sample_id in doc["sample_ids"]:
                return False
            when, cutoff = _date(doc.get("published_at")), _date(sample.claim_date)
            return not (when is not None and cutoff is not None and when > cutoff)

        def ordered(rows, channel):
            # Filter safeguard first; channel limits are independent and deterministic.
            return sorted([(k, v) for k, v in rows if allowed(k)], key=lambda kv: (-kv[1], kv[0]))[
                : self.policy["candidate_pools"][channel]
            ]

        count = len(self.docs)

        def candidates(search, channel, initial=None):
            pool = int(self.policy["candidate_pools"][channel])
            if not pool or not count:
                return []
            limit = min(count, pool + 1)
            found = initial if initial is not None else search(limit)
            while True:
                eligible = ordered(found, channel)
                # Expand only if exclusions or ties could change the selected boundary.
                if (
                    len(found) < limit
                    or limit == count
                    or (len(eligible) >= pool and found[-1][1] < eligible[-1][1])
                ):
                    return eligible
                limit = min(count, limit * 2)
                found = search(limit)

        raw = {
            "sparse": candidates(
                lambda limit: self.bm25.search(sample.claim_text, top_k=limit),
                "sparse",
                sparse_initial,
            ),
            "dense": [],
            "visual": [],
        }
        if self.dense is not None:
            vector, initial = (
                dense_input
                if dense_input is not None
                else (self.encoder.encode([sample.claim_text]), None)
            )
            raw["dense"] = candidates(
                lambda limit: self.dense.search(vector, top_k=limit)[0], "dense", initial
            )
        paths = [p for p in sample.claim_image_paths if Path(p).is_file()]
        if self.visual is not None and paths:
            inputs = (
                image_inputs
                if image_inputs is not None
                else [
                    (np.asarray([feature["vector"]], dtype=np.float32), None)
                    for feature in self.image_extractor.extract_batch(paths, include_hash=False)
                ]
            )
            by_doc = {}
            for vector, initial in inputs:
                row = candidates(
                    lambda limit: self.visual.search(vector, top_k=limit)[0], "visual", initial
                )
                for key, score in row:
                    by_doc[key] = max(by_doc.get(key, 0.0), score)
            raw["visual"] = ordered(list(by_doc.items()), "visual")
        normalized = {channel: _normalize(scores) for channel, scores in raw.items()}
        raw_maps = {channel: dict(scores) for channel, scores in raw.items()}
        ids = set().union(*(set(values) for values in normalized.values()))
        fused = {
            key: sum(self.policy["weights"][c] * normalized[c].get(key, 0.0) for c in normalized)
            for key in ids
        }
        retained = sorted(ids, key=lambda key: (-fused[key], key))[
            : int(top_k or self.policy["top_k"])
        ]
        hits = []
        for rank, key in enumerate(retained, 1):
            doc = self.docs[key]
            channels = {c: normalized[c][key] for c in normalized if key in normalized[c]}
            hits.append(
                {
                    **doc,
                    "rank": rank,
                    "score_fused": fused[key],
                    "score": fused[key],
                    "score_sparse": channels.get("sparse", 0.0),
                    "score_dense": channels.get("dense", 0.0),
                    "score_visual": channels.get("visual", 0.0),
                    "channels": channels,
                    "raw_channels": {c: raw_maps[c][key] for c in raw_maps if key in raw_maps[c]},
                    "retrieval_mode": "+".join(
                        c for c in ("sparse", "dense", "visual") if c in channels
                    ),
                    "temporal_status": "dates_compared"
                    if _date(doc.get("published_at")) is not None
                    and _date(sample.claim_date) is not None
                    else "unknown_date_retained",
                    "metadata": {
                        "source_domain": doc["source_domain"],
                        "image_path": doc["image_path"],
                        "image_url": doc["image_url"],
                    },
                }
            )
        return hits

    def search_batch(self, samples, *, top_k=None):
        """Batch inference/search; reuse the exact per-sample filtering and fusion."""
        from protograph_fc.runtime import encode_texts

        if not samples:
            return []
        for sample in samples:
            if (
                sample.dataset != self.protocol["benchmark"]
                or sample_contract(sample)["task"] != self.protocol["task"]
            ):
                raise ProtocolError("Query benchmark/task mismatch")
        count = len(self.docs)
        limits = {
            channel: min(count, int(pool) + 1)
            for channel, pool in self.policy["candidate_pools"].items()
        }
        workers = self.runtime.num_workers
        with ThreadPoolExecutor(max_workers=workers) if workers else nullcontext(None) as pool:
            sparse = [
                pool.submit(self.bm25.search, sample.claim_text, top_k=limits["sparse"])
                if pool is not None
                else self.bm25.search(sample.claim_text, top_k=limits["sparse"])
                for sample in samples
            ]
            vectors = (
                encode_texts(
                    self.encoder, [sample.claim_text for sample in samples], runtime=self.runtime
                )
                if self.dense is not None
                else None
            )
            dense_rows = (
                self.dense.search(vectors, top_k=limits["dense"])
                if self.dense is not None
                else None
            )
            paths = [
                [path for path in sample.claim_image_paths if Path(path).is_file()]
                for sample in samples
            ]
            flat_paths = [path for group in paths for path in group]
            image_vectors = (
                _encode_index_images(
                    self.image_extractor,
                    flat_paths,
                    batch_size=self.runtime.image_batch_size,
                    progress=False,
                    workers=workers,
                    executor=pool,
                )
                if self.visual is not None and flat_paths
                else None
            )
            visual_rows = (
                self.visual.search(image_vectors, top_k=limits["visual"])
                if image_vectors is not None
                else None
            )
            results, offset = [], 0
            for i, sample in enumerate(samples):
                image_inputs = (
                    [
                        (image_vectors[j : j + 1], visual_rows[j])
                        for j in range(offset, offset + len(paths[i]))
                    ]
                    if image_vectors is not None
                    else []
                )
                offset += len(paths[i])
                results.append(
                    self._search_sample(
                        sample,
                        top_k=top_k,
                        sparse_initial=sparse[i].result() if pool is not None else sparse[i],
                        dense_input=(vectors[i : i + 1], dense_rows[i])
                        if vectors is not None
                        else None,
                        image_inputs=image_inputs,
                    )
                )
            return results

    def iter_offline(self, samples, *, show_progress=False, desc="Retrieving evidence"):
        from protograph_fc.runtime import current_runtime

        runtime = getattr(self, "runtime", None) or current_runtime()
        iterator = iter(samples)

        def rows():
            while batch := list(islice(iterator, runtime.retrieval_batch_size)):
                hits = self.search_batch(batch)
                for sample, result in zip(batch, hits, strict=True):
                    yield {
                        "sample_id": sample.sample_id,
                        "dataset": sample.dataset,
                        "split": sample.split,
                        "hits": result,
                    }

        bar = progress_iter(
            rows(),
            enabled=show_progress,
            total=len(samples) if hasattr(samples, "__len__") else None,
            desc=desc,
            unit="sample",
        )
        set_progress_postfix(
            bar,
            batch=runtime.retrieval_batch_size,
            workers=runtime.num_workers,
            vector=getattr(self, "execution", {}).get("dense_accelerator", "none"),
        )
        yield from bar

    def retrieve_offline(
        self, samples, *, show_progress=False, desc="Retrieving evidence"
    ) -> list[dict]:
        return list(self.iter_offline(samples, show_progress=show_progress, desc=desc))

    def retrieve_online(self, sample: UnifiedSample) -> list[dict]:
        return self.search_sample(sample)


def retrieve_bundle(
    manifests, indexes, *, artifact_root, encoder=None, image_extractor=None, permit_smoke=False
):
    from protograph_fc.runtime import current_runtime

    runtime = current_runtime()
    protocol, splits = load_manifest_bundle(manifests, permit_smoke=permit_smoke)
    enabled = protocol.get("mechanisms", {}).get("retrieved_evidence", True)
    index_record = (
        validate_artifact(indexes, kind="indexes", progress=runtime.progress)
        if enabled
        else {"identity": "retrieval_disabled"}
    )
    identity = fingerprint(
        {
            "protocol": protocol["fingerprint"],
            "index": index_record["identity"],
            "preparation_runtime": runtime.preparation(),
        }
    )
    target = namespace(artifact_root, protocol, "retrieval", identity)
    if target.exists():
        validate_artifact(target, kind="retrieval", identity=identity, progress=runtime.progress)
        return target
    retriever = (
        CanonicalRetriever(
            indexes,
            protocol,
            encoder=encoder,
            image_extractor=image_extractor,
            permit_smoke=permit_smoke,
            show_progress=runtime.progress,
        )
        if enabled
        else None
    )
    with artifact_writer(
        target,
        kind="retrieval",
        identity=identity,
        progress=runtime.progress,
        dependencies={
            "manifests": str(manifests),
            "indexes": str(indexes) if enabled else None,
            "protocol": protocol["fingerprint"],
            "index_identity": index_record["identity"],
            "preparation_runtime": retriever.execution
            if retriever is not None
            else runtime.preparation(),
        },
    ) as stage:
        nested = stage / protocol["benchmark"]
        nested.mkdir()
        for split, samples in splits.items():
            available = [available_sample(s, protocol.get("mechanisms")) for s in samples]
            rows = (
                retriever.iter_offline(
                    available,
                    show_progress=runtime.progress,
                    desc=f"Retrieving {protocol['benchmark']} {split}",
                )
                if protocol.get("mechanisms", {}).get("retrieved_evidence", True)
                else (
                    {"sample_id": s.sample_id, "dataset": s.dataset, "split": s.split, "hits": []}
                    for s in progress_iter(
                        samples,
                        enabled=runtime.progress,
                        total=len(samples),
                        desc=f"Writing {protocol['benchmark']} {split} (retrieval disabled)",
                        unit="sample",
                    )
                )
            )
            write_jsonl(nested / (split + ".jsonl"), rows)
        atomic_json(stage / "protocol.json", protocol)
    return target
