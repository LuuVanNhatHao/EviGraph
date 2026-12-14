from __future__ import annotations

import copy
import json
from pathlib import Path
from protograph_fc.config import portable_path

import numpy as np
import pytest

from protograph_fc.graph.builder import build_graph_for_sample
from protograph_fc.graph.tensors import tensorize_graph
from protograph_fc.models.encoders import format_graph_node
from protograph_fc.models.verifier import build_encoder_text, encoder_record
from protograph_fc.models.encoders import HashingTextEncoder
from protograph_fc.science.artifacts import (
    ArtifactError,
    artifact_writer,
    atomic_json,
    fingerprint,
    validate_artifact,
    write_jsonl,
)
from protograph_fc.science.datasets import (
    load_manifest_bundle,
    prepare_records,
    publish_manifests,
    read_records,
    validate_manifests,
)
from protograph_fc.science.overlap import (
    audit_overlap,
    calibrate_semantic_threshold,
    filtered_test,
    group_disjoint_splits,
    perceptual_hash,
    publish_overlap,
)
from protograph_fc.science.protocol import ProtocolError, load_protocol
from protograph_fc.science.retrieval import CanonicalRetriever, build_index, training_corpus
from protograph_fc.schemas import EvidenceAtom, UnifiedSample

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("progress", [False, True])
def test_artifact_progress_tracks_hashed_bytes_without_changing_checksums(
    tmp_path, capsys, progress
):
    import hashlib

    payload = b"Original evidence\n" * 131072
    target = tmp_path / "sealed"
    with artifact_writer(target, kind="indexes", identity="fixture", progress=progress) as stage:
        (stage / "evidence.bin").write_bytes(payload)
    record = validate_artifact(target, kind="indexes", progress=progress)
    assert record["files"] == {"evidence.bin": hashlib.sha256(payload).hexdigest()}
    display = capsys.readouterr()
    assert display.out == ""
    if progress:
        assert "Sealing indexes:" in display.err and "Validating indexes:" in display.err
        assert "100%" in display.err and "\r" in display.err and "B/s" in display.err
    else:
        assert display.err == ""
    with (target / "evidence.bin").open("r+b") as handle:
        handle.write(b"X")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        validate_artifact(target, progress=progress)


def test_retrieval_bar_tracks_streamed_samples_and_preserves_list_api(tmp_path, capsys):
    from protograph_fc.runtime import Runtime

    samples = [make_sample("fixture-" + str(i), "test") for i in range(3)]
    retriever = object.__new__(CanonicalRetriever)
    calls = []

    def search(sample):
        calls.append(sample.sample_id)
        return [{"corpus_id": "evidence-" + sample.sample_id, "score": 0.75}]

    retriever.search_sample = search
    retriever.search_batch = lambda rows: [search(sample) for sample in rows]
    retriever.runtime = Runtime("cpu", "fp32", retrieval_batch_size=1)
    expected = retriever.retrieve_offline(samples)
    assert calls == [sample.sample_id for sample in samples]
    assert capsys.readouterr().err == ""
    calls.clear()
    rows = retriever.iter_offline(samples, show_progress=True, desc="Retrieving MR2-E test")
    assert calls == []
    first = next(rows)
    assert first == expected[0] and calls == [samples[0].sample_id]
    path = tmp_path / "retrieved.jsonl"

    def all_rows():
        yield first
        yield from rows

    write_jsonl(path, all_rows())
    assert read_records(path) == expected
    assert calls == [sample.sample_id for sample in samples]
    display = capsys.readouterr()
    assert display.out == ""
    assert "Retrieving MR2-E test:" in display.err and "3/3" in display.err
    assert "100%" in display.err and "sample/s" in display.err and "\r" in display.err


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("final_newline", [False, True])
def test_jsonl_preserves_unicode_separators_and_physical_record_boundaries(
    tmp_path, newline, final_newline
):
    rows = [
        {
            "sample_id": "unicode-claim",
            "claim_text": "Original\u0085text\u2028with\u2029separators",
            "hits": [{"text": "Nested\u0085evidence\u2028is\u2029unchanged"}],
        },
        {"sample_id": "next-record", "claim_text": "An ordinary second record"},
    ]
    path = tmp_path / "records.jsonl"
    payload = newline + (newline + "  " + newline).join(
        json.dumps(row, ensure_ascii=False) for row in rows
    )
    if final_newline:
        payload += newline
    path.write_bytes(b"\xef\xbb\xbf" + payload.encode("utf-8"))
    assert read_records(path) == rows


def test_jsonl_artifact_writer_roundtrips_unicode_without_normalizing_text(tmp_path):
    path = tmp_path / "doc_store.jsonl"
    rows = [{"text": "Claim\u0085and\u2028evidence\u2029remain intact"}]
    write_jsonl(path, rows)
    assert all(separator.encode("utf-8") in path.read_bytes() for separator in "\u0085\u2028\u2029")
    assert read_records(path) == rows


def test_jsonl_truncated_record_is_rejected_instead_of_skipped(tmp_path):
    path = tmp_path / "truncated.jsonl"
    path.write_text('{"text": "Complete"}\n{"text": "Truncated', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_records(path)


def test_unicode_claims_survive_preparation_and_sealed_manifest_validation(tmp_path):
    protocol = load_protocol(ROOT / "configs/common.yaml", "MR2-E")
    records = [
        {
            "_source_id": "unicode-" + split,
            "_source_split": split,
            "caption": split + " claim\u0085with\u2028Unicode\u2029separators",
            "label": label,
        }
        for label, split in enumerate(("train", "val", "test"))
    ]
    splits, report = prepare_records(protocol, records, image_root=tmp_path, limit_per_split=1)
    path = publish_manifests(
        protocol,
        splits,
        report,
        artifact_root=tmp_path / "a",
        source_fingerprints={"synthetic-unicode-fixture": fingerprint(records)},
    )
    bound, restored = load_manifest_bundle(path, permit_smoke=True)
    for record in records:
        split = record["_source_split"]
        payload = [sample.model_dump(mode="json") for sample in splits[split]]
        assert [sample.model_dump(mode="json") for sample in restored[split]] == payload
        assert restored[split][0].claim_text == record["caption"]
        assert bound["manifest_fingerprints"][split] == fingerprint(payload)
    validate_artifact(path, kind="manifests")


def test_mr2_annotation_images_resolve_from_source_root(tmp_path):
    from PIL import Image
    from protograph_fc.science.datasets import prepare_from_paths

    source = tmp_path / "raw"
    evidence = source / "direct"
    evidence.mkdir(parents=True)
    Image.new("RGB", (8, 8), color="blue").save(evidence / "observation.png")
    atomic_json(
        evidence / "direct_annotation.json",
        {
            "images_with_captions": [
                {
                    "image_path": "observation.png",
                    "page_title": "Observable report",
                    "page_link": "https://publisher.example/report",
                    "domain": "publisher.example",
                }
            ]
        },
    )
    for split in ("train", "val", "test"):
        atomic_json(
            source / ("dataset_items_" + split + ".json"),
            {"0": {"caption": "Observed claim " + split, "label": 0, "direct_path": "direct"}},
        )
    protocol = load_protocol(ROOT / "configs/common.yaml", "MR2-E")
    manifest = prepare_from_paths(
        protocol, {"MR2-E": str(source)}, artifact_root=tmp_path / "a", limit_per_split=1
    )
    _, splits = load_manifest_bundle(manifest, permit_smoke=True)
    for samples in splits.values():
        assert Path(samples[0].evidence[0].image_path).is_file()
        assert samples[0].evidence[0].image_path == portable_path(evidence / "observation.png")


def test_m4fc_catalog_uses_explicit_original_source_index(tmp_path):
    from PIL import Image
    from protograph_fc.science.datasets import prepare_from_paths

    source = tmp_path / "M4FC"
    source.mkdir()
    Image.new("RGB", (8, 8), color="red").save(source / "claim.png")
    records = [
        {
            "source_index": 42 + i,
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
    raw = source / "source.jsonl"
    catalogue = source / "image_catalog.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in records))
    catalogue.write_text(
        "".join(
            json.dumps({"source_index": 42 + i, "image_path": "claim.png"}) + "\n" for i in range(3)
        )
    )
    protocol = load_protocol(ROOT / "configs/common.yaml", "M4FC")
    path = prepare_from_paths(
        protocol,
        {"M4FC": str(raw), "M4FC_images": str(catalogue)},
        artifact_root=tmp_path / "a",
        limit_per_split=1,
    )
    _, splits = load_manifest_bundle(path, permit_smoke=True)
    assert all(
        rows[0].claim_image_paths == [portable_path(source / "claim.png")]
        for rows in splits.values()
    )


def make_sample(sid, split, text="Mars has water", *, evidence=True):
    atoms = (
        [
            EvidenceAtom(
                atom_id=sid + "-atom",
                sample_id=sid,
                dataset="MR2-E",
                split=split,
                modality="text",
                source_type="retrieved",
                text=text + " observed evidence",
                source_id="https://science.example/report",
                url="https://science.example/report",
                metadata={"evidence_origin": "training_associated_document"},
            )
        ]
        if evidence
        else []
    )
    return UnifiedSample.from_dataset_label(
        sample_id=sid,
        dataset="MR2-E",
        split=split,
        claim_text=text,
        raw_label=0,
        evidence=atoms,
        metadata={
            "scientific_contract": {
                "task": "rumor_verification",
                "feature_schema": "evigraph-predictive-v1",
                "source_split": split,
                "original_sample_id": sid,
                "fact_check_document": None,
            }
        },
    )


@pytest.fixture
def bundle(tmp_path):
    protocol = load_protocol(ROOT / "configs/common.yaml", "MR2-E")
    splits = {
        "train": [make_sample("train-a", "train"), make_sample("train-b", "train", "Rain falls")],
        "val": [make_sample("val-a", "val")],
        "test": [make_sample("test-a", "test")],
    }
    report = {"coverage_scope": "smoke", "counts": validate_manifests(splits, protocol)}
    path = publish_manifests(
        protocol,
        splits,
        report,
        artifact_root=tmp_path / "artifacts",
        source_fingerprints={"synthetic": "v1"},
    )
    protocol, splits = load_manifest_bundle(path, permit_smoke=True)
    return protocol, splits, path


def index_for(tmp_path, bundle, samples=None):
    protocol, splits, _ = bundle
    return build_index(
        samples if samples is not None else [s for rows in splits.values() for s in rows],
        protocol,
        artifact_root=tmp_path,
        encoder=HashingTextEncoder(32),
        permit_smoke=True,
    )


def test_text_inference_bounds_real_padded_tokens_preserves_full_inputs_and_vector_order(capsys):
    import torch
    from protograph_fc.runtime import Runtime, encode_texts

    calls, tokenized = [], []
    texts = ["short", "x" * 8192, "medium" * 100, "y" * 8191, "last"]

    class Model:
        def tokenize(self, batch):
            tokenized.extend(batch)
            mask = torch.zeros((len(batch), max(map(len, batch))), dtype=torch.int32)
            for i, text in enumerate(batch):
                mask[i, : len(text)] = 1
            return {"attention_mask": mask}

    class Encoder:
        backend, dimension, device = "sentence_transformers", 2, "cpu"
        model = Model()

        def encode(self, batch, *, show_progress):
            assert not show_progress  # One outer progress bar tracks completed documents.
            calls.append(list(batch))
            assert len(batch) * max(map(len, batch)) <= 16384
            return np.array([[len(text), ord(text[0])] for text in batch], dtype=np.float32)

    encoder = Encoder()
    actual = encode_texts(
        encoder,
        iter(texts),
        runtime=Runtime("cpu", "fp32"),
        show_progress=True,
        desc="Bounded fixture text",
    )
    np.testing.assert_array_equal(actual, [[len(text), ord(text[0])] for text in texts])
    assert sorted(tokenized) == sorted(texts)
    assert sorted(text for batch in calls for text in batch) == sorted(texts)
    assert encoder.encoding_stats["longest_sequence_tokens"] == 8192
    assert encoder.encoding_stats["completed_documents"] == len(texts)
    assert encoder.encoding_stats["oom_retries"] == 0
    progress = capsys.readouterr().err
    assert "Bounded fixture text" in progress and "100%" in progress


def test_failed_text_cuda_batch_releases_traceback_before_retry_and_keeps_completed_vectors(
    monkeypatch,
):
    import weakref
    import torch
    from contextlib import nullcontext
    from collections import Counter
    from protograph_fc.runtime import Runtime, encode_texts

    refs, freed, successful, attempted = [], [], [], []

    class Model:
        def tokenize(self, batch):
            return {"attention_mask": torch.ones((len(batch), 10))}

    class Encoder:
        backend, dimension, device = "sentence_transformers", 2, "cuda:1"
        model = Model()

        def encode(self, batch, **kwargs):
            attempted.append(len(batch))
            if len(batch) > 2:
                live_tensor = torch.ones(3)
                refs.append(weakref.ref(live_tensor))
                raise torch.cuda.OutOfMemoryError("simulated CUDA attention mask OOM")
            successful.extend(batch)
            return np.array([[int(text), 1] for text in batch], dtype=np.float32)

    def empty_cache():
        assert all(ref() is None for ref in refs), "Failed forward still holds live tensors"
        freed.append(True)

    devices = []
    monkeypatch.setattr(
        torch.cuda, "device", lambda device: devices.append(device) or nullcontext()
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    encoder = Encoder()
    texts = list(map(str, range(12)))
    result = encode_texts(
        encoder,
        texts,
        runtime=Runtime("cuda:1", "bf16", text_batch_size=8),
    )
    np.testing.assert_array_equal(result, [[i, 1] for i in range(12)])
    assert Counter(successful) == Counter(texts)  # Completed documents are retained exactly once.
    assert len(freed) == encoder.encoding_stats["oom_retries"] == 4
    assert devices == ["cuda:1"] * 4
    assert attempted == [8, 4, 2, 2, 4, 2, 2, 4, 2, 2]


@pytest.mark.parametrize("cuda_oom", [False, True])
def test_text_inference_never_hides_nonmemory_errors_or_drops_an_unfit_single_document(cuda_oom):
    import torch
    from protograph_fc.runtime import Runtime, encode_texts

    error = (
        torch.cuda.OutOfMemoryError("CUDA out of memory")
        if cuda_oom
        else ValueError("bad tokenizer")
    )

    class Model:
        def tokenize(self, batch):
            return {"attention_mask": torch.ones((len(batch), 4))}

    class Encoder:
        backend, dimension, device = "sentence_transformers", 2, "cuda:0"
        model = Model()

        def encode(self, batch, **kwargs):
            raise error

    with pytest.raises(type(error), match="bad tokenizer|even one document"):
        encode_texts(Encoder(), ["original input"], runtime=Runtime("cuda:0", "fp32"))


def test_bounded_text_vectors_match_frozen_encoder_with_actual_tiny_transformer(
    tmp_path, monkeypatch
):
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizerFast
    import sentence_transformers
    from protograph_fc.models.encoders import SentenceTransformerTextEncoder
    from protograph_fc.runtime import Runtime, encode_texts

    path = tmp_path / "tiny-local-encoder"
    path.mkdir()
    (path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\n")
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    BertModel(
        BertConfig(
            vocab_size=8,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=32,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    ).save_pretrained(path)
    model = SentenceTransformer(
        modules=[models.Transformer(str(path), max_seq_length=16), models.Pooling(8)]
    )
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda *args, **kwargs: model)
    encoder = SentenceTransformerTextEncoder("tiny-synthetic", device="cpu")
    texts = ["a", "b c a " * 10, "b c", "a b c a b"]
    expected = encoder.encode(texts)
    actual = encode_texts(
        encoder,
        texts,
        runtime=Runtime("cpu", "fp32", text_batch_tokens=16),
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    assert model.max_seq_length == 16 and encoder.encoding_stats["completed_documents"] == 4


def test_text_batch_token_limit_handles_single_sequences_and_empty_inputs_without_truncation():
    import torch
    from protograph_fc.runtime import Runtime, encode_texts

    class Model:
        def tokenize(self, batch):
            return {"attention_mask": torch.ones((len(batch), max(map(len, batch))))}

    class Encoder:
        backend, dimension, device = "sentence_transformers", 1, "cpu"
        model = Model()

        def encode(self, batch, **kwargs):
            assert batch == ["full original document"]
            return np.array([[len(batch[0])]], dtype=np.float32)

    encoder = Encoder()
    runtime = Runtime("cpu", "fp32", text_batch_tokens=1)
    assert encode_texts(encoder, [], runtime=runtime).shape == (0, 1)
    np.testing.assert_array_equal(
        encode_texts(encoder, ["full original document"], runtime=runtime),
        [[22]],
    )
    assert encoder.encoding_stats["completed_documents"] == 1


def test_text_index_runtime_is_fingerprinted_and_sealed_completed_indexes_are_reused(
    tmp_path, bundle
):
    import torch
    from protograph_fc.runtime import Runtime, use_runtime
    from protograph_fc.science.artifacts import validate_artifact

    protocol, splits, _ = bundle
    samples = [sample for rows in splits.values() for sample in rows]
    calls = []

    class Model:
        def tokenize(self, batch):
            return {"attention_mask": torch.ones((len(batch), 20))}

    class Encoder(HashingTextEncoder):
        model = Model()

        def __init__(self):
            super().__init__(32)
            self.backend = "sentence_transformers"

        def encode(self, batch, **kwargs):
            calls.append(list(batch))
            return super().encode(batch, **kwargs)

    def build():
        return build_index(
            samples,
            protocol,
            artifact_root=tmp_path / "artifacts",
            encoder=Encoder(),
            permit_smoke=True,
        )

    with use_runtime(Runtime("cpu", "fp32", progress=False, text_batch_tokens=20)):
        original = build()
        previous_calls = len(calls)
        assert build() == original and len(calls) == previous_calls
    stats = json.loads((original / "index_stats.json").read_text())
    assert stats["text_encoding"]["completed_documents"] == stats["text_documents"]
    assert stats["text_encoding"]["max_padded_batch_tokens"] <= 20
    with use_runtime(Runtime("cpu", "fp32", progress=False, text_batch_tokens=40)):
        different = build()
    assert different != original
    record = validate_artifact(different, kind="indexes")
    assert record["dependencies"]["text_inference"]["text_batch_tokens"] == 40


@pytest.mark.parametrize("workers", [0, 2])
def test_batched_retrieval_preserves_filters_ties_multimage_fusion_and_amortizes_encoders(
    tmp_path, bundle, workers
):
    from protograph_fc.models.indexes import BM25Index, VectorIndex
    from protograph_fc.runtime import Runtime

    protocol, splits, _ = bundle
    base = training_corpus(splits["train"], protocol)[0]
    docs = [
        {
            **base,
            "corpus_id": "doc-%04d" % i,
            "sample_ids": ["train-a" if i < 25 else "other"],
            "published_at": "2030-01-01" if i % 3 == 0 else None,
        }
        for i in range(600)
    ]
    calls = []

    class Encoder(HashingTextEncoder):
        def encode(self, texts, **kwargs):
            texts = list(texts)
            calls.append(len(texts))
            return super().encode(texts, **kwargs)

    class Images:
        def extract_batch(self, paths, **kwargs):
            assert len(paths) <= 2
            return [{"vector": [1.0, 0.0, 0.0]} for path in paths]

    retriever = object.__new__(CanonicalRetriever)
    retriever.protocol, retriever.policy = protocol, copy.deepcopy(protocol["retrieval"])
    retriever.runtime = Runtime(
        "cpu", "fp32", retrieval_batch_size=2, image_batch_size=2, num_workers=workers
    )
    retriever.execution = {"dense_accelerator": "numpy"}
    retriever.docs = {doc["corpus_id"]: doc for doc in docs}
    retriever.bm25 = BM25Index().fit([(doc["corpus_id"], doc["text"]) for doc in docs])
    retriever.bm25._ensure_postings()
    retriever.encoder = Encoder(32)
    retriever.dense, retriever.visual = VectorIndex(32), VectorIndex(3)
    ids = [doc["corpus_id"] for doc in docs]
    vector = HashingTextEncoder(32).encode(["Mars has water"])
    retriever.dense.add(ids, np.repeat(vector, 600, axis=0))
    retriever.visual.add(ids, np.repeat([[1.0, 0.0, 0.0]], 600, axis=0))
    retriever.image_extractor = Images()
    paths = [tmp_path / (str(i) + ".image") for i in range(2)]
    for path in paths:
        path.write_bytes(b"fixture")
    samples = [
        make_sample("train-a", "train").model_copy(
            update={"claim_date": "2021-01-01", "claim_image_paths": [str(path) for path in paths]}
        ),
        make_sample("query-two", "test").model_copy(update={"claim_image_paths": [str(paths[0])]}),
        make_sample("query-three", "val"),
    ]
    expected = [retriever.search_sample(sample) for sample in samples]
    assert calls == [1, 1, 1]
    calls.clear()
    actual = retriever.retrieve_offline(samples)
    assert calls == [2, 1]
    assert [row["hits"] for row in actual] == expected
    assert all(
        "train-a" not in hit["sample_ids"] and hit["published_at"] is None
        for hit in actual[0]["hits"]
    )
    assert retriever.policy["candidate_pools"] == {"sparse": 500, "dense": 500, "visual": 100}
    assert len(actual[1]["hits"]) == 24


def test_image_prefetch_is_bounded_ordered_and_initializes_model_before_workers(tmp_path):
    import threading
    import time
    from protograph_fc.science.retrieval import _encode_index_images

    owner = threading.get_ident()
    lock = threading.Lock()
    state = {"ready": False, "active": 0, "peak": 0, "worker_calls": 0}

    class Extractor:
        def extract_batch(self, paths, **kwargs):
            with lock:
                if not state["ready"]:
                    assert threading.get_ident() == owner
                    state["ready"] = True
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                state["worker_calls"] += threading.get_ident() != owner
            time.sleep(0.02)
            with lock:
                state["active"] -= 1
            return [{"vector": [float(Path(path).stem), 1.0]} for path in paths]

    paths = [tmp_path / (str(i) + ".image") for i in range(19)]
    result = _encode_index_images(Extractor(), paths, batch_size=2, progress=False, workers=3)
    np.testing.assert_array_equal(result, [[i, 1.0] for i in range(19)])
    assert 1 < state["peak"] <= 3 and state["worker_calls"] == 9


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_exact_vector_scores_match_numpy_without_extra_query_normalization(device):
    import torch
    from protograph_fc.models.indexes import VectorIndex

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Actual CUDA vector search requires GPU hardware")
    rng = np.random.default_rng(13)
    vectors, queries = (
        rng.normal(size=(31, 16)).astype(np.float32),
        rng.normal(size=(5, 16)).astype(np.float32),
    )
    index = VectorIndex(16)
    index.add([str(i) for i in range(31)], vectors)
    expected = [dict(row) for row in index.search(queries, top_k=31)]
    index._torch, index._torch_device = torch, torch.device(device)
    index._torch_vectors = torch.from_numpy(index.vectors).to(device)
    actual = [dict(row) for row in index.search(queries, top_k=31)]
    for left, right in zip(expected, actual, strict=True):
        assert left.keys() == right.keys()
        np.testing.assert_allclose(
            [left[key] for key in sorted(left)],
            [right[key] for key in sorted(left)],
            rtol=1e-5,
            atol=1e-6,
        )


def test_vector_search_respects_explicit_cuda_ordinal(monkeypatch):
    from types import SimpleNamespace
    from protograph_fc.models.indexes import _maybe_gpu_faiss_index, _wants_gpu

    calls = []
    faiss = SimpleNamespace(
        StandardGpuResources=lambda: "resources",
        get_num_gpus=lambda: 2,
        index_cpu_to_gpu=lambda resource, ordinal, index: calls.append(ordinal) or "gpu-index",
    )
    index, _, accelerator = _maybe_gpu_faiss_index(faiss, "index", use_gpu="cuda:1")
    assert (
        _wants_gpu("cuda:1")
        and calls == [1]
        and index == "gpu-index"
        and accelerator == "faiss_gpu"
    )


def test_large_numpy_index_readinto_updates_actual_progress_bytes(tmp_path, capsys):
    import io
    from protograph_fc.models.indexes import VectorIndex, _ProgressReader

    reader = _ProgressReader(io.BytesIO(b"abcdefgh"), enabled=True, total=8, desc="Loading fixture")
    try:
        assert reader.readinto(bytearray(8)) == 8
        assert reader.bar.n == reader.bar.total == 8
    finally:
        reader.close()
    index = VectorIndex(64)
    index.add([str(i) for i in range(5000)], np.ones((5000, 64), dtype=np.float32))
    path = tmp_path / "vectors.pkl"
    index.save(path)
    restored = VectorIndex.load(path, show_progress=True)
    np.testing.assert_array_equal(restored.vectors, index.vectors)
    assert "100%" in capsys.readouterr().err


def test_visual_index_bounds_decoded_image_batches_and_preserves_vector_alignment(tmp_path, bundle):
    from protograph_fc.models.indexes import VectorIndex

    protocol, splits, _ = bundle
    sample = splits["train"][0]
    for i in range(33):
        image = tmp_path / (str(i) + ".image")
        image.write_bytes(bytes([i]))
        sample.evidence.append(
            EvidenceAtom(
                atom_id="visual-" + str(i),
                sample_id=sample.sample_id,
                dataset=sample.dataset,
                split="train",
                modality="image",
                source_type="retrieved",
                image_path=str(image),
                metadata={"evidence_origin": "training_associated_document"},
            )
        )
    calls = []

    class BoundedExtractor:
        def extract_batch(self, paths, *, include_hash):
            assert include_hash is False
            assert len(paths) <= 16, "All decoded corpus images must not coexist in RAM"
            calls.append(list(paths))
            return [{"vector": [float(Path(path).stem), 1.0]} for path in paths]

    path = build_index(
        [s for rows in splits.values() for s in rows],
        protocol,
        artifact_root=tmp_path / "index",
        encoder=HashingTextEncoder(32),
        image_extractor=BoundedExtractor(),
        permit_smoke=True,
    )
    image_rows = [row for row in read_records(path / "doc_store.jsonl") if row["image_path"]]
    assert [name for batch in calls for name in batch] == [row["image_path"] for row in image_rows]
    assert [len(batch) for batch in calls] == [16, 16, 1]
    index = VectorIndex.load(path / "image_dense.pkl")
    assert index.ids == [row["corpus_id"] for row in image_rows]
    expected = np.asarray([[float(Path(row["image_path"]).stem), 1.0] for row in image_rows])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(index.vectors, expected, rtol=1e-6)
    validate_artifact(path, kind="indexes")


def test_physical_train_index_and_heldout_insertion_invariance(tmp_path, bundle):
    protocol, splits, _ = bundle
    base = index_for(tmp_path, bundle, splits["train"])
    poisoned = make_sample("heldout-attack", "test", "Mars has water Mars has water")
    other = index_for(tmp_path, bundle, [poisoned, *splits["train"], *splits["val"]])
    assert base == other
    docs = [json.loads(s) for s in (base / "doc_store.jsonl").read_text().splitlines()]
    assert {r["split"] for r in docs} == {"train"}
    assert {sid for r in docs for sid in r["sample_ids"]} == {"train-a", "train-b"}
    stats = json.loads((base / "index_stats.json").read_text())
    assert stats["documents"] == 2
    retrieval = CanonicalRetriever(
        base, protocol, encoder=HashingTextEncoder(32), permit_smoke=True
    )
    before = retrieval.retrieve_online(splits["test"][0])
    assert before == CanonicalRetriever(
        other, protocol, encoder=HashingTextEncoder(32), permit_smoke=True
    ).retrieve_online(splits["test"][0])
    assert all("heldout-attack" not in r["sample_ids"] for r in before)


def test_manifest_fingerprints_correspondence_and_duplicate_rejection(bundle):
    protocol, splits, _ = bundle
    assert protocol["manifest_fingerprints"]["test"] == fingerprint(
        [s.model_dump(mode="json") for s in splits["test"]]
    )
    bad = copy.deepcopy(splits)
    bad["test"].append(bad["test"][0])
    with pytest.raises(ProtocolError, match="Duplicate"):
        validate_manifests(bad, protocol)
    bad = copy.deepcopy(splits)
    bad["test"][0].metadata["scientific_contract"].pop("original_sample_id")
    with pytest.raises(ProtocolError, match="Original sample"):
        validate_manifests(bad, protocol)


def test_unordered_manifest_input_keeps_canonical_index_membership_identity(tmp_path, bundle):
    protocol, splits, _ = bundle
    reversed_splits = {split: list(reversed(rows)) for split, rows in splits.items()}
    report = {"coverage_scope": "smoke", "counts": validate_manifests(reversed_splits, protocol)}
    path = publish_manifests(
        protocol,
        reversed_splits,
        report,
        artifact_root=tmp_path / "reordered",
        source_fingerprints={"synthetic": "v1"},
    )
    bound, restored = load_manifest_bundle(path, permit_smoke=True)
    for split, rows in restored.items():
        sorted_rows = sorted(rows, key=lambda sample: sample.sample_id)
        assert [sample.sample_id for sample in rows] == [sample.sample_id for sample in sorted_rows]
        assert bound["manifest_fingerprints"][split] == fingerprint(
            [sample.model_dump(mode="json") for sample in sorted_rows]
        )
        assert {sample.sample_id for sample in rows} == {
            sample.sample_id for sample in splits[split]
        }


def test_self_match_excludes_all_owners_of_shared_document(tmp_path, bundle):
    protocol, splits, _ = bundle
    splits["train"][1].evidence[0].text = splits["train"][0].evidence[0].text
    splits["train"][1].claim_text = splits["train"][0].claim_text
    path = index_for(tmp_path, bundle)
    retriever = CanonicalRetriever(
        path, protocol, encoder=HashingTextEncoder(32), permit_smoke=True
    )
    assert len(retriever.docs) == 1
    assert next(iter(retriever.docs.values()))["sample_ids"] == ["train-a", "train-b"]
    assert len(retriever.retrieve_online(splits["test"][0])) == 1
    assert all(retriever.retrieve_online(sample) == [] for sample in splits["train"])


def test_annotation_and_claim_fields_excluded_before_indexing(bundle):
    protocol, splits, _ = bundle
    samples = copy.deepcopy(splits["train"])
    atom = samples[0].evidence[0]
    atom.metadata.update(verdict="hidden-verdict", label_id=1, filename="label_secret.png")
    rows = training_corpus(samples, protocol)
    serialized = json.dumps(rows)
    assert (
        "hidden-verdict" not in serialized
        and "label_secret" not in serialized
        and '"label_id"' not in serialized
    )
    atom.metadata["gold_evidence"] = True
    assert all(
        samples[0].sample_id not in row["sample_ids"] for row in training_corpus(samples, protocol)
    )
    atom.metadata.pop("gold_evidence")
    atom.source_type = "claim"
    assert all(
        samples[0].sample_id not in row["sample_ids"] for row in training_corpus(samples, protocol)
    )


def test_ties_sorted_by_content_key_and_independent_candidate_limits(tmp_path, bundle):
    protocol, splits, _ = bundle
    for sample in splits["train"]:
        sample.evidence[0].text = "same evidence"
        sample.evidence[0].url += "/" + sample.sample_id
    path = index_for(tmp_path, bundle)
    retriever = CanonicalRetriever(
        path, protocol, encoder=HashingTextEncoder(32), permit_smoke=True
    )
    query = splits["test"][0].model_copy(update={"claim_text": "same evidence"})
    rows = retriever.retrieve_online(query)
    assert len(rows) == 2
    assert rows[0]["score_fused"] == rows[1]["score_fused"]
    assert [r["corpus_id"] for r in rows] == sorted(r["corpus_id"] for r in rows)
    assert retriever.policy["candidate_pools"] == {"sparse": 500, "dense": 500, "visual": 100}


def test_identifier_and_path_invariance_in_features_and_verifier():
    def representation(sid, aid, path):
        sample = make_sample(sid, "test", evidence=False).model_copy(
            update={"claim_image_paths": [path]}
        )
        hits = [
            {
                "atom_id": aid,
                "sample_id": "internal-owner-" + sid,
                "source_id": "https://publisher.example/" + aid,
                "url": "https://publisher.example/" + aid,
                "text": "Observed water",
                "image_path": path,
                "retrieval_mode": "visual",
                "source_type": "retrieved",
                "score_fused": 0.8,
                "rank": 1,
            }
        ]
        graph = build_graph_for_sample(sample, hits, include_sample_evidence=False)
        tensor = tensorize_graph(
            graph, feature_backend="semantic_hybrid", embedding_backend="hashing", semantic_dim=1024
        )
        return graph, tensor, build_encoder_text(encoder_record(sample, retrieved_evidence=hits))

    graph_a, a, text_a = representation("secret-train-1", "gold_label_0", "C:/private/train/0.png")
    graph_b, b, text_b = representation("other-test-9", "changed_id_9", "elsewhere/test/9.jpg")
    assert np.array_equal(a["x"].numpy(), b["x"].numpy())
    assert a["node_type_ids"].equal(b["node_type_ids"])
    assert all(
        a["edge_index_by_type"][k].equal(b["edge_index_by_type"][k])
        for k in a["edge_index_by_type"]
    )
    assert text_a == text_b
    assert [format_graph_node(n) for n in graph_a.nodes] == [
        format_graph_node(n) for n in graph_b.nodes
    ]
    assert "private" not in text_a and "gold_label_0" not in text_a


def test_metadata_only_has_no_semantic_or_identifier_vectors():
    graph = build_graph_for_sample(
        make_sample("internal-secret", "test"), include_sample_evidence=False
    )
    tensor = tensorize_graph(graph, feature_backend="metadata_only", feature_dim=1040)
    assert tensor["x"].shape[1] == 1040
    assert tensor["x"][:, :1024].count_nonzero().item() == 0
    assert tensor["x"][:, 1024:].count_nonzero().item() > 0


def test_source_pooling_and_1536_representation_preserved():
    import torch
    from protograph_fc.models.graph import SemanticHGTGraphEncoder

    graph = build_graph_for_sample(make_sample("shape", "train"))
    tensor = tensorize_graph(graph, feature_dim=16)
    model = SemanticHGTGraphEncoder(
        input_dim=16, hidden_dim=384, num_heads=4, num_layers=3, num_labels=3
    ).eval()
    with torch.no_grad():
        out = model(tensor)
    assert tensor["source_mask"].any()
    assert out["graph_embedding"].shape == (1536,)
    assert torch.allclose(
        out["graph_embedding"][768:1152], out["node_embeddings"][tensor["source_mask"]].mean(0)
    )


def test_cache_invalidates_config_revision_and_rejects_history_and_incomplete(tmp_path, bundle):
    protocol, _, _ = bundle
    original = index_for(tmp_path, bundle)
    changed = copy.deepcopy(protocol)
    changed["retrieval"]["dense_encoder"]["revision"] = "f" * 40
    changed["fingerprint"] = fingerprint({k: v for k, v in changed.items() if k != "fingerprint"})
    with pytest.raises(ProtocolError, match="contract"):
        CanonicalRetriever(original, changed, encoder=HashingTextEncoder(32), permit_smoke=True)
    historical = tmp_path / "historical"
    historical.mkdir()
    (historical / "text_dense.pkl").write_bytes(b"not a canonical cache")
    with pytest.raises(ArtifactError, match="Historical or incomplete"):
        validate_artifact(historical)
    target = tmp_path / "interrupted"
    with pytest.raises(RuntimeError):
        with artifact_writer(target, kind="indexes", identity="x") as stage:
            (stage / "data").write_text("incomplete")
            raise RuntimeError("simulated failure")
    assert not target.exists() and list(tmp_path.glob("interrupted.partial-*"))
    with pytest.raises(ArtifactError):
        validate_artifact(target)


def test_cache_detects_payload_corruption_and_refuses_overwrite(tmp_path):
    path = tmp_path / "artifact"
    with artifact_writer(path, kind="fixture", identity="v1") as stage:
        (stage / "payload").write_text("original")
    validate_artifact(path, identity="v1")
    with pytest.raises(ArtifactError, match="overwrite"):
        with artifact_writer(path, kind="fixture", identity="v2"):
            pass
    (path / "payload").write_text("modified")
    with pytest.raises(ArtifactError, match="checksum"):
        validate_artifact(path)


def test_empty_evidence_and_missing_image_are_supported(tmp_path, bundle):
    protocol, splits, _ = bundle
    samples = [s.model_copy(update={"evidence": []}) for rows in splits.values() for s in rows]
    index = index_for(tmp_path, bundle, samples)
    retriever = CanonicalRetriever(index, protocol, permit_smoke=True)
    query = splits["test"][0].model_copy(
        update={"claim_image_paths": [str(tmp_path / "missing.jpg")]}
    )
    assert retriever.retrieve_online(query) == []
    graph = build_graph_for_sample(query, [], include_sample_evidence=False)
    tensor = tensorize_graph(graph, feature_dim=16)
    assert tensor["evidence_mask"].sum().item() == 0
    assert tensor["x"].isfinite().all()


def test_benchmark_identity_rejects_manipulation_and_balanced_training(tmp_path):
    protocol = load_protocol(ROOT / "configs/common.yaml", "M4FC")
    with pytest.raises(ProtocolError, match="Manipulation"):
        prepare_records(
            protocol,
            [{"split": "train", "task_name": "m4fc_manipulated_fake_detection"}],
            image_root=tmp_path,
        )
    rows = [
        {
            "split": s,
            "task_verdict_prediction": True,
            "verdict_coarse": "false",
            "claim": "Original false claim",
            "true_caption": "Synthetic true caption",
            "use_true_caption": True,
            "_source_id": s,
            "fc_pub_date": {"train": "2021-01-01", "dev": "2022-01-01", "test": "2023-01-01"}[s],
        }
        for s in ("train", "dev", "test")
    ]
    splits, report = prepare_records(
        protocol, rows, image_root=tmp_path, evaluation_setting="english_balanced"
    )
    assert (
        splits["train"][0].claim_text == "Original false claim" and splits["train"][0].label_id == 1
    )
    assert (
        splits["val"][0].claim_text == "Synthetic true caption" and splits["val"][0].label_id == 0
    )
    assert splits["val"][0].metadata["scientific_contract"]["source_split"] == "dev"
    assert all(not s.evidence for records in splits.values() for s in records)
    assert report["excluded"] == {}


@pytest.fixture
def m4fc_export(tmp_path):
    import hashlib
    from PIL import Image

    source = tmp_path / "M4FC"
    (source / "images").mkdir(parents=True)
    official = [
        {
            "split": split,
            "claim": "Original claim " + str(i),
            "article_url": "https://fact.example/" + str(i),
            "image_url": "https://images.example/" + str(i),
            "image_path": "official/" + str(i) + ".jpg",
            "fc_pub_date": {"train": "2020-01-01", "dev": "2021-01-01", "test": "2022-01-01"}[
                split
            ],
            "task_verdict_prediction": i != 4,
            "verdict_coarse": "unknown" if i in {4, 5} else "true" if i == 1 else "false",
            "is_manipulated_fake": i == 2,
            "all_text": "VERDICT ANNOTATIONS MUST NOT BE EVIDENCE",
        }
        for i, split in enumerate(("train", "dev", "test", "test", "train", "dev"))
    ]
    exports = []
    for i in (0, 1, 2, 4, 5):
        Image.new("RGB", (2, 2), color="blue").save(source / "images" / (str(i) + ".png"))
        exports.append(
            {
                **{key: value for key, value in official[i].items() if key != "fc_pub_date"},
                "source_index": i,
                "source_split": official[i]["split"],
                "sample_id": "manipulation-export-" + str(i),
                "task_name": "m4fc_manipulated_fake_detection",
                "split": {0: "test", 1: "train", 2: "val", 4: "train", 5: "test"}[i],
                "label_id": int(official[i]["is_manipulated_fake"]),
                "image_path": "images/" + str(i) + ".png",
            }
        )
    for split in ("train", "val", "test"):
        (source / (split + ".jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in exports if row["split"] == split),
            encoding="utf-8",
        )
    metadata = tmp_path / "official.json"
    raw = json.dumps(official, ensure_ascii=False).encode("utf-8")
    metadata.write_bytes(raw)
    options = {
        "restore_export": True,
        "metadata_url": "https://raw.githubusercontent.com/UKPLab/M4FC/fixture/data/M4FC.json",
        "metadata_path": str(metadata),
        "metadata_git_blob": hashlib.sha1(
            b"blob " + str(len(raw)).encode() + b"\0" + raw
        ).hexdigest(),
        "missing_images": "available_subset",
    }
    return source, options, exports, official


def test_m4fc_recovery_restores_verdict_labels_temporal_splits_and_subsets_without_changing_exports(
    tmp_path,
    m4fc_export,
    capsys,
):
    from protograph_fc.science.datasets import prepare_from_paths
    from protograph_fc.science.artifacts import file_fingerprint

    source, options, exports, official = m4fc_export
    before = {str(path): file_fingerprint(path) for path in source.rglob("*") if path.is_file()}
    protocol = load_protocol(ROOT / "configs/common.yaml", "M4FC")
    path = prepare_from_paths(
        protocol,
        {"M4FC": str(source)},
        artifact_root=tmp_path / "artifacts",
        m4fc_source=options,
        scope="full",
        offline=True,
        progress=True,
    )
    resolved, splits = load_manifest_bundle(path, permit_smoke=True)
    assert (
        resolved["scope"] == "subset" and resolved["source_coverage"]["missing_verdict_images"] == 1
    )
    assert resolved["source_partition_status"] == "verified_release_temporal_available_image_subset"
    assert [(sample.sample_id, sample.label_id) for sample in splits["train"]] == [
        ("M4FC::train::0", 1)
    ]
    assert [(sample.sample_id, sample.label_id) for sample in splits["val"]] == [
        ("M4FC::dev::1", 0)
    ]
    assert [(sample.sample_id, sample.label_id) for sample in splits["test"]] == [
        ("M4FC::test::2", 1)
    ]
    samples = [sample for rows in splits.values() for sample in rows]
    assert all(sample.claim_image_paths and not sample.evidence for sample in samples)
    assert all(
        sample.claim_date == official[int(sample.source_id)]["fc_pub_date"] for sample in samples
    )
    assert before == {
        str(path): file_fingerprint(path) for path in source.rglob("*") if path.is_file()
    }
    report = json.loads((path / "manifest_report.json").read_text(encoding="utf-8"))[
        "m4fc_source_recovery"
    ]
    assert report["retained_rows"] == 3 and report["official_verdict_rows"] == 4
    assert report["corrected_label_count"] == 1 and report["restored_split_count"] == 3
    assert report["full_benchmark_comparability"] is False
    assert report["excluded"] == {
        "missing_local_image": 1,
        "not_verdict_prediction_task": 1,
        "unknown_verdict": 1,
    }
    ledger = read_records(Path(report["report_path"]).parent / "sample_correspondence.jsonl")
    assert len(ledger) == len(official) and sum(row["retained"] for row in ledger) == 3
    assert "Restoring M4FC verdict protocol" in capsys.readouterr().err
    assert (
        prepare_from_paths(
            protocol,
            {"M4FC": str(source)},
            artifact_root=tmp_path / "artifacts",
            m4fc_source=options,
            scope="full",
            offline=True,
        )
        == path
    )


@pytest.mark.parametrize("defect", ["claim", "source_split", "source_index", "duplicate"])
def test_m4fc_metadata_recovery_rejects_mismatched_or_duplicated_export_identity(
    tmp_path, m4fc_export, defect
):
    from protograph_fc.science.datasets import restore_m4fc_export

    source, options, records, _ = m4fc_export
    records = copy.deepcopy(records)
    for row in records:
        row["_image_root"] = str(source)
    if defect == "duplicate":
        records.append(copy.deepcopy(records[0]))
    else:
        records[0][defect] = 99999 if defect == "source_index" else "tampered"
    with pytest.raises(ProtocolError, match="mismatch|Duplicate|source_index"):
        restore_m4fc_export(records, options, artifact_root=tmp_path / "artifacts", offline=True)


def test_m4fc_strict_image_mode_writes_discrepancy_audit_then_reports_missing_images(
    tmp_path, m4fc_export
):
    from protograph_fc.science.datasets import restore_m4fc_export

    source, options, records, _ = m4fc_export
    options["missing_images"] = "error"
    records = [{**row, "_image_root": str(source)} for row in records]
    with pytest.raises(ProtocolError, match="missing 1 official verdict images"):
        restore_m4fc_export(records, options, artifact_root=tmp_path / "artifacts", offline=True)
    reports = list((tmp_path / "artifacts").rglob("recovery_report.json"))
    assert len(reports) == 1 and json.loads(reports[0].read_text())["status"] == "PARTIAL"


def test_m4fc_prepare_workflow_publishes_subset_catalogue_empty_indexes_and_complete_retrieval(
    tmp_path,
    m4fc_export,
    monkeypatch,
):
    from protograph_fc.config import load_config
    from protograph_fc.runtime import MODELS, use_runtime
    import protograph_fc.workflows as module
    import protograph_fc.science.retrieval as retrieval

    source, options, _, _ = m4fc_export
    config = load_config(ROOT / "configs/benchmarks/m4fc.yaml")
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["dataset"]["inputs"] = {"M4FC": str(source)}
    config["dataset"]["m4fc_source"] = options
    config["dataset"]["m4fc_ris"]["enabled"] = False
    config["protocol"]["benchmarks"]["M4FC"]["RIS"]["enabled"] = False
    config["dataset"]["evaluation_setting"] = "english_imbalanced"
    config["runtime"].update(device="cpu", precision="fp32", progress=False, offline=True)
    monkeypatch.setattr(
        module, "initialize_models", lambda config, **kwargs: {name: "a" * 40 for name in MODELS}
    )
    monkeypatch.setattr(
        retrieval,
        "build_text_encoder",
        lambda *args: pytest.fail("Annotation context became evidence"),
    )
    workflow = module.Prepare(config)
    with use_runtime(workflow.runtime):
        result = workflow.run()
        assert result["status"] == "PREPARED_VALIDATED"
        assert result["data_scopes"] == {"M4FC/source_partitions": "subset"}
        entry = workflow.catalog()["M4FC/source_partitions"]
        assert (
            entry["data_scope"] == "subset"
            and entry["source_coverage"]["missing_verdict_images"] == 1
        )
        stats = json.loads((Path(entry["indexes"]) / "index_stats.json").read_text())
        assert (
            stats["documents"]
            == stats["text_documents"]
            == stats["image_documents"]
            == stats["independent_documents"]
            == 0
        )
        for split in ("train", "val", "test"):
            rows = read_records(Path(entry["retrieval"]) / "M4FC" / (split + ".jsonl"))
            assert len(rows) == 1 and rows[0]["hits"] == []
        assert workflow.run() == result


def test_m4fc_pinned_metadata_download_cache_offline_reuse_and_tamper_detection(
    tmp_path, m4fc_export, monkeypatch
):
    import io
    import urllib.request
    from protograph_fc.science.datasets import _m4fc_metadata

    _, options, _, _ = m4fc_export
    raw = Path(options["metadata_path"]).read_bytes()
    options["metadata_path"] = None
    calls = []

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(raw))}

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda url, timeout: calls.append(url) or Response(raw)
    )
    path, original = _m4fc_metadata(options, artifact_root=tmp_path / "cache")
    assert len(calls) == 1
    assert _m4fc_metadata(options, artifact_root=tmp_path / "cache", offline=True) == (
        path,
        original,
    )
    assert len(calls) == 1
    path.write_bytes(b"tampered")
    with pytest.raises(ProtocolError, match="pinned Git blob"):
        _m4fc_metadata(options, artifact_root=tmp_path / "cache", offline=True)
    with pytest.raises(ProtocolError, match="unavailable"):
        _m4fc_metadata(options, artifact_root=tmp_path / "missing", offline=True)


@pytest.fixture
def m4fc_ris_export(tmp_path, m4fc_export, monkeypatch):
    import hashlib
    import io
    import urllib.request
    from PIL import Image

    source, options, exports, official = m4fc_export
    for i in (1, 2, 4):
        official[i].update(
            verdict_coarse="false",
            task_verdict_prediction=True,
            use_true_caption=True,
            true_caption="Synthetic true caption " + str(i),
        )
    for row in exports:
        i = row["source_index"]
        row.update({key: value for key, value in official[i].items() if key != "fc_pub_date"})
        row.update(
            split={0: "test", 1: "train", 2: "val", 4: "train", 5: "test"}[i],
            image_path="images/" + str(i) + ".png",
        )
    for split in ("train", "val", "test"):
        (source / (split + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in exports if r["split"] == split), encoding="utf-8"
        )

    def pin(path, rows):
        raw = json.dumps(rows, ensure_ascii=False).encode("utf-8")
        path.write_bytes(raw)
        return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()

    options["metadata_git_blob"] = pin(Path(options["metadata_path"]), official)
    good, second = "https://publisher.example/past", "https://other.example/past"
    future, unknown = "https://publisher.example/future", "https://publisher.example/no-date"
    failed, redirect = "https://publisher.example/error", "https://publisher.example/redirect"
    image_url = "https://photos.example/evidence.png"
    links = [
        {"image_path": official[i]["image_path"], "raw_url": url, "image_urls": [image_url]}
        for i, url in (
            (0, good),
            (4, second),
            (0, future),
            (0, unknown),
            (0, failed),
            (0, redirect),
            (0, "https://www.snopes.com/fact-check/gold"),
            (1, "https://publisher.example/HELDOUT-VAL"),
            (2, "https://publisher.example/HELDOUT-TEST"),
        )
    ]
    link_path = tmp_path / "published-ris.json"
    ris = {
        "enabled": True,
        "metadata_url": "https://upstream.example/ris.json",
        "metadata_path": str(link_path),
        "metadata_git_blob": pin(link_path, links),
        "max_pages_per_image": 20,
        "download_images": True,
        "timeout_seconds": 2,
        "max_page_bytes": 1024 * 1024,
        "max_image_bytes": 1024 * 1024,
        "retry_failed": False,
    }
    png = io.BytesIO()
    Image.new("RGB", (3, 3), color="blue").save(png, format="PNG")
    calls = []

    class Response(io.BytesIO):
        def __init__(self, url, body, content_type):
            super().__init__(body)
            self.url = url
            self.headers = {"Content-Type": content_type}

        def geturl(self):
            return (
                "https://www.snopes.com/fact-check/redirected-gold"
                if self.url == redirect
                else self.url
            )

    def request(req, timeout):
        url = req.full_url if hasattr(req, "full_url") else req
        assert "HELDOUT" not in url, "Held-out-query RIS leaked into corpus acquisition"
        calls.append(url)
        if url == failed:
            raise OSError("fixture network failure")
        if url == image_url:
            return Response(url, png.getvalue(), "image/png")
        date = "2025-01-01" if url == future else None if url == unknown else "2018-01-01"
        meta = '<meta property="article:published_time" content="' + date + '">' if date else ""
        paragraph = (
            "This original claim concerns a public image and a documented event. Observers independently described what happened in the photograph. "
            * 12
        )
        html = (
            "<html><head><title>Observed original claim report</title>"
            + meta
            + "</head><body><article><p>"
            + paragraph
            + "</p><p>"
            + paragraph
            + "</p></article></body></html>"
        )
        return Response(url, html.encode("utf-8"), "text/html")

    monkeypatch.setattr(urllib.request, "urlopen", request)
    return source, options, ris, calls, good, second, failed


@pytest.mark.parametrize("workers", [0, 2])
def test_RIS_is_train_owned_balanced_only_at_evaluation_and_reuses_verified_snapshots(
    tmp_path,
    m4fc_ris_export,
    workers,
    capsys,
):
    from protograph_fc.science.datasets import prepare_from_paths
    from protograph_fc.science.retrieval import training_corpus, assert_membership

    source, options, ris, calls, good, second, _ = m4fc_ris_export
    protocol = load_protocol(ROOT / "configs/common.yaml", "M4FC")
    protocol["RIS"]["enabled"] = True
    before = {p.name: p.read_bytes() for p in source.glob("*.jsonl")}
    path = prepare_from_paths(
        protocol,
        {"M4FC": str(source)},
        artifact_root=tmp_path / "artifacts",
        m4fc_source=options,
        m4fc_ris=ris,
        evaluation_setting="english_balanced",
        scope="full",
        workers=workers,
        progress=True,
    )
    bound, splits = load_manifest_bundle(path, permit_smoke=True)
    assert bound["scope"] == "subset" and bound["RIS"]["scope"] == "training_queries_only"
    assert all(
        s.claim_text.startswith("Original claim") and s.label_id == 1 for s in splits["train"]
    )
    assert all(
        s.claim_text.startswith("Synthetic true caption") and s.label_id == 0
        for split in ("val", "test")
        for s in splits[split]
    )
    assert not any(s.evidence for split in ("val", "test") for s in splits[split])
    docs = training_corpus([s for rows in splits.values() for s in rows], bound)
    assert {d["url"] for d in docs} == {good, second}
    assert all(
        d["provenance"]["origin"] == "independent_external_document" and d["image_path"]
        for d in docs
    )
    train_ids = {s.sample_id for s in splits["train"]}
    assert_membership(docs, bound, train_ids)
    assert all(set(d["sample_ids"]) <= train_ids for d in docs)
    assert all(
        d["provenance"]["source_snapshot"]["source_manifest_git_blob"] == ris["metadata_git_blob"]
        for d in docs
    )
    report = json.loads((path / "manifest_report.json").read_text(encoding="utf-8"))["RIS"]
    assert report["heldout_query_pages_fetched"] == 0 and report["retained_documents"] == 2
    assert (
        report["retained_visual_documents"] == 2 and report["training_samples_with_usable_RIS"] == 2
    )
    assert report["excluded_owner_links"]["not_before_fact_check_date"] == 1
    assert report["excluded_owner_links"]["missing_text_or_publication_date"] == 1
    assert report["baseline_query_specific_RIS_comparable"] is False
    assert all("HELDOUT" not in url for url in calls)
    old_calls = list(calls)
    assert (
        prepare_from_paths(
            protocol,
            {"M4FC": str(source)},
            artifact_root=tmp_path / "artifacts",
            m4fc_source=options,
            m4fc_ris=ris,
            evaluation_setting="english_balanced",
            scope="full",
            workers=workers,
            offline=True,
        )
        == path
    )
    assert calls == old_calls
    assert before == {p.name: p.read_bytes() for p in source.glob("*.jsonl")}
    assert "Collecting train-only M4FC RIS" in capsys.readouterr().err


def test_RIS_failed_URL_retry_preserves_successful_downloads_and_detects_tampering(
    tmp_path, m4fc_ris_export
):
    from protograph_fc.science.readers import _ris_page

    _, _, ris, calls, good, _, failed = m4fc_ris_export
    cache = tmp_path / "cache"
    first = _ris_page(good, [], cache, ris, offline=False)
    assert first["status"] == "ok" and first["text"]
    previous = len(calls)
    assert _ris_page(good, [], cache, ris, offline=True)["text_sha256"] == first["text_sha256"]
    assert len(calls) == previous
    assert _ris_page(failed, [], cache, ris, offline=False)["status"] == "failed"
    attempts = calls.count(failed)
    assert _ris_page(failed, [], cache, ris, offline=False)["status"] == "failed"
    assert calls.count(failed) == attempts
    _ris_page(failed, [], cache, {**ris, "retry_failed": True}, offline=False)
    assert calls.count(failed) == attempts + 1 and calls.count(good) == 1
    parsed = next(
        path
        for path in Path(first["body_path"]).parent.glob("p-*.json")
        if ".seal." not in path.name
    )
    parsed.write_text('{"html_sha256":"tampered","text":"unobserved"}')
    with pytest.raises(ProtocolError, match="checksum"):
        _ris_page(good, [], cache, ris, offline=True)
    parsed.unlink()
    Path(first["body_path"]).write_bytes(b"changed raw snapshot")
    with pytest.raises(ProtocolError, match="checksum"):
        _ris_page(good, [], cache, ris, offline=True)


def test_RIS_rejects_heldout_acquisition_and_writes_report_when_no_evidence_is_usable(
    tmp_path, m4fc_ris_export
):
    from protograph_fc.science.datasets import prepare_from_paths
    from protograph_fc.science.readers import prepare_m4fc_ris

    source, options, ris, _, _, _, _ = m4fc_ris_export
    protocol = load_protocol(ROOT / "configs/common.yaml", "M4FC")
    initial = prepare_from_paths(
        protocol,
        {"M4FC": str(source)},
        artifact_root=tmp_path / "manifests",
        m4fc_source=options,
        scope="full",
    )
    _, splits = load_manifest_bundle(initial, permit_smoke=True)
    with pytest.raises(ProtocolError, match="training samples only"):
        prepare_m4fc_ris(splits["test"], ris, artifact_root=tmp_path / "a")
    with pytest.raises(ProtocolError, match="no usable training-owned"):
        prepare_m4fc_ris(splits["train"], ris, artifact_root=tmp_path / "a", offline=True)
    reports = list((tmp_path / "a").rglob("ris_report.json"))
    assert len(reports) == 1 and json.loads(reports[0].read_text())["retained_documents"] == 0


def test_RIS_prepare_workflow_builds_real_corpus_indexes_and_retrieval_with_isolated_model_outputs(
    tmp_path,
    m4fc_ris_export,
    monkeypatch,
):
    from protograph_fc.config import load_config
    from protograph_fc.runtime import MODELS, use_runtime
    import protograph_fc.workflows as workflow_module
    import protograph_fc.science.retrieval as retrieval
    import protograph_fc.models.encoders as encoders

    source, options, ris, calls, _, _, _ = m4fc_ris_export
    config = load_config(ROOT / "configs/benchmarks/m4fc.yaml")
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["dataset"].update(inputs={"M4FC": str(source)}, m4fc_source=options, m4fc_ris=ris)
    config["runtime"].update(device="cpu", precision="fp32", progress=False, offline=False)
    counts = {"text": 0, "images": 0}

    class Text(HashingTextEncoder):
        def __init__(self):
            super().__init__(1024)

        def encode(self, texts, **kwargs):
            counts["text"] += 1
            return super().encode(texts, **kwargs)

    class Visual:
        def __init__(self, **kwargs):
            pass

        def extract_batch(self, paths, **kwargs):
            counts["images"] += 1
            return [{"vector": [1.0] + [0.0] * 767} for path in paths]

    monkeypatch.setattr(
        workflow_module,
        "initialize_models",
        lambda config, **kwargs: {name: "a" * 40 for name in MODELS},
    )
    monkeypatch.setattr(retrieval, "build_text_encoder", lambda config: Text())
    monkeypatch.setattr(encoders, "ImageFeatureExtractor", Visual)
    workflow = workflow_module.Prepare(config)
    assert workflow.root != workflow.resource_root
    assert workflow.catalog_path == workflow.resource_root / "catalog.json"
    with use_runtime(workflow.runtime):
        result = workflow.run()
        assert result["status"] == "PREPARED_VALIDATED"
        entry = workflow.catalog()["M4FC/source_partitions"]
        protocol, splits = load_manifest_bundle(entry["manifests"])
        assert protocol["RIS"]["enabled"] and protocol["RIS"]["scope"] == "training_queries_only"
        assert protocol["scope"] == "subset"
        stats = json.loads((Path(entry["indexes"]) / "index_stats.json").read_text())
        assert [
            stats[key]
            for key in ("documents", "text_documents", "image_documents", "independent_documents")
        ] == [2, 2, 2, 2]
        for split, samples in splits.items():
            rows = read_records(Path(entry["retrieval"]) / "M4FC" / (split + ".jsonl"))
            assert {row["sample_id"] for row in rows} == {sample.sample_id for sample in samples}
            assert all(
                owner.startswith("M4FC::train::")
                for row in rows
                for hit in row["hits"]
                for owner in hit["sample_ids"]
            )
        previous_counts, previous_calls = dict(counts), list(calls)
        assert workflow.run() == result
        assert counts == previous_counts and calls == previous_calls
        operational = copy.deepcopy(config)
        operational["dataset"]["m4fc_ris"]["timeout_seconds"] += 1
        assert workflow_module.Prepare(operational).root == workflow.root
        for change in ("claim_variant", "RIS"):
            incompatible = copy.deepcopy(config)
            if change == "claim_variant":
                incompatible["dataset"]["evaluation_setting"] = "english_imbalanced"
            else:
                incompatible["dataset"]["m4fc_ris"]["enabled"] = False
            other = workflow_module.Prepare(incompatible)
            with pytest.raises(ValueError, match="prepare.py"):
                other.bound()
            assert other.catalog() == {}


def test_group_disjoint_components_and_crosslingual_diagnostics(tmp_path, bundle):
    protocol, splits, _ = bundle
    samples = sorted([s for rows in splits.values() for s in rows], key=lambda s: s.sample_id)
    samples[1].claim_text = samples[0].claim_text
    samples[1].language = "zh"
    rules = __import__("yaml").safe_load((ROOT / "configs/common.yaml").read_text())["dataset"][
        "overlap"
    ]
    vectors = np.eye(len(samples), dtype=np.float32)
    vectors[1] = vectors[0]
    groups, report = audit_overlap(samples, rules, embeddings=vectors)
    assert report["semantic_status"] == "EXECUTED"
    assert report["signals"]["cross_lingual_semantic_candidate"] >= 1
    assigned, assignments = group_disjoint_splits(samples, groups, rules)
    assert validate_manifests(assigned, protocol, require_groups=True)
    assert assigned == group_disjoint_splits(samples, groups, rules)[0]
    assert len(assignments["assignments"]) == len(groups)
    _, disjoint = publish_overlap(
        protocol, samples, rules, artifact_root=tmp_path / "a", embeddings=vectors, regroup=True
    )
    resolved, regrouped = load_manifest_bundle(disjoint, permit_smoke=True)
    assert resolved["split_policy"]["preserve_source_partitions"] is False
    assert resolved["split_policy"]["partition_assignment"] == "versioned_overlap_components"
    assert resolved["independent_training_required"] is True
    assert validate_manifests(regrouped, resolved, require_groups=True)


def test_exact_and_perceptual_image_audit_with_synthetic_pixels(tmp_path, bundle):
    from PIL import Image

    protocol, splits, _ = bundle
    a, b = tmp_path / "a.png", tmp_path / "different-name.png"
    pixels = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
    Image.fromarray(pixels).save(a)
    b.write_bytes(a.read_bytes())
    samples = [
        splits["train"][0].model_copy(update={"claim_image_paths": [str(a)]}),
        splits["test"][0].model_copy(update={"claim_image_paths": [str(b)]}),
    ]
    rules = __import__("yaml").safe_load((ROOT / "configs/common.yaml").read_text())["dataset"][
        "overlap"
    ]
    groups, report = audit_overlap(samples, rules)
    assert perceptual_hash(a) == perceptual_hash(b)
    assert report["signals"]["exact_image_sha256"] == 1
    assert report["signals"]["perceptual_image"] == 1
    retained, coverage = filtered_test(
        samples,
        groups,
        compatible_checkpoint={"protocol_fingerprint": protocol["fingerprint"]},
        protocol=protocol,
    )
    assert (
        retained == []
        and coverage["retained_samples"] == 0
        and not coverage["independently_trained_disjoint"]
    )


def test_overlap_reports_all_partition_pairs_without_self_or_repeated_image_edges(tmp_path, bundle):
    from PIL import Image
    from protograph_fc.config import read_yaml

    _, splits, _ = bundle
    image = tmp_path / "same.png"
    Image.new("RGB", (12, 12), color="blue").save(image)
    samples = [
        splits[split][0].model_copy(
            update={
                "claim_text": "same normalized claim",
                "claim_image_paths": [str(image), str(image)],
            }
        )
        for split in ("train", "val", "test")
    ]
    rules = read_yaml(ROOT / "configs/common.yaml")["dataset"]["overlap"]
    groups, report = audit_overlap(samples, rules)
    assert len(groups) == 1
    for signal in ("exact_normalized_text", "exact_image_sha256", "perceptual_image"):
        assert report["signals"][signal] == 3
        for pair in ("train-val", "train-test", "val-test"):
            count = report["cross_partition"][pair]["signals"][signal]
            assert count["pair_count"] == 1 and count["pair_ratio"] == 1
            assert count["left_exposure_ratio"] == count["right_exposure_ratio"] == 1
    for pair in report["cross_partition"].values():
        assert pair["signals"]["semantic_near_duplicate"]["pair_count"] is None
        assert pair["signals"]["provided_event_id"]["pair_count"] is None
    assert all(e["left"] != e["right"] for e in report["edges"])


def test_duplicate_json_sample_ids_remain_visible_to_the_audit(tmp_path):
    from protograph_fc.science.datasets import read_records

    path = tmp_path / "duplicates.json"
    path.write_text(
        '{"7":{"caption":"first","label":0},"7":{"caption":"second","label":1}}', encoding="utf-8"
    )
    rows = read_records(path, preserve_duplicate_ids=True)
    assert len(rows) == 2 and [r["_source_id"] for r in rows] == ["7", "7"]
    assert [r["caption"] for r in rows] == ["first", "second"]


def test_mr2_audit_ledger_detects_mapping_reassignment_exclusion_and_official_missing_ids(tmp_path):
    from protograph_fc.science.datasets import audit_mr2_correspondence, mr2_distributions

    local, official = tmp_path / "local", tmp_path / "official"
    local.mkdir()
    official.mkdir()
    mapping = {}
    for split in ("train", "val", "test"):
        text = "" if split == "test" else "Observable claim " + split
        atomic_json(
            local / ("dataset_items_" + split + ".json"), {"0": {"caption": text, "label": 0}}
        )
        mapping[split] = [
            {
                "new_id": 0,
                "source_id": "id-" + split,
                "source_split": "train" if split == "val" else split,
                "caption": text,
                "label": 0,
            }
        ]
        reference = {"id-" + split: {"caption": text, "label": 0}}
        if split == "train":
            reference["absent-local"] = {"caption": "not exported", "label": 1}
        atomic_json(official / ("dataset_items_" + split + ".json"), reference)
    atomic_json(local / "source_index_map.json", mapping)
    protocol = load_protocol(ROOT / "configs/common.yaml", "MR2-E")
    _, ledger, report = audit_mr2_correspondence(
        protocol, {"MR2-E": str(local)}, official_root=official
    )
    assert len(ledger) == 3 and report["local_issue_counts"]["map_declares_reassigned_split"] == 1
    assert report["local_issue_counts"]["preprocessing_excluded"] == 1
    assert any(
        r["original_sample_id"] == "absent-local" for r in report["official_missing_samples"]
    )
    assert report["official_origin_authenticated"] is False
    assert report["numeric_source_index_holes"]["train"] is None
    assert mr2_distributions(ledger)["MR2-E"]["all"]["observed"] == 3


def test_threshold_validation_rejects_test_ids_even_if_declared_development(bundle):
    from protograph_fc.config import read_yaml
    from protograph_fc.science.overlap import verify_overlap_thresholds

    _, splits, _ = bundle
    samples = sorted([s for rows in splits.values() for s in rows], key=lambda s: s.sample_id)
    vectors = np.eye(len(samples), dtype=np.float32)
    rules = read_yaml(ROOT / "configs/common.yaml")["dataset"]["overlap"]
    pair = {
        "left_id": splits["train"][0].sample_id,
        "right_id": splits["test"][0].sample_id,
        "partition": "development",
        "annotation_task": "same_event_or_duplicate",
        "same_group": True,
        "human_annotation": True,
        "annotator_id": "independent-a",
        "independent_development": True,
    }
    with pytest.raises(ProtocolError, match="Test sample IDs"):
        verify_overlap_thresholds([pair], samples, vectors, rules)
    pair["right_id"] = splits["val"][0].sample_id
    pair["human_annotation"] = False
    with pytest.raises(ProtocolError, match="human labels"):
        verify_overlap_thresholds([pair], samples, vectors, rules)


def test_registered_overlap_thresholds_are_evaluated_without_overwriting_rules(bundle):
    from protograph_fc.config import read_yaml
    from protograph_fc.science.overlap import verify_overlap_thresholds

    _, splits, _ = bundle
    base = splits["train"][0]
    samples = [
        base.model_copy(
            update={
                "sample_id": str(i),
                "split": "train" if i == 0 else "val",
                "language": "en" if i < 3 else "zh",
            }
        )
        for i in range(5)
    ]
    vectors = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    pairs = [
        {
            "left_id": "0",
            "right_id": str(i),
            "same_group": i in (1, 3),
            "partition": "development",
            "annotation_task": "same_event_or_duplicate",
            "human_annotation": True,
            "independent_development": True,
            "annotator_id": "a",
        }
        for i in range(1, 5)
    ]
    rules = read_yaml(ROOT / "configs/common.yaml")["dataset"]["overlap"]
    before = copy.deepcopy(rules)
    report = verify_overlap_thresholds(pairs, samples, vectors, rules)
    assert report["status"] == "VERIFIED" and report["thresholds_changed"] is False
    assert rules == before and rules["semantic"]["cosine_threshold"] == 0.9
    assert rules["semantic"]["cross_lingual_cosine_threshold"] == 0.90
    assert report["registered_thresholds"]["cosine_threshold"]["precision"] == 1
    assert report["calibration_diagnostic"]["threshold"] == 1


def test_threshold_calibration_rejects_test_and_downstream_verdict_selection():
    pairs = [
        {
            "partition": "development",
            "annotation_task": "same_event_or_duplicate",
            "cosine": 0.95,
            "same_group": True,
        },
        {
            "partition": "val",
            "annotation_task": "same_event_or_duplicate",
            "cosine": 0.4,
            "same_group": False,
        },
    ]
    assert calibrate_semantic_threshold(pairs)["downstream_test_scores_used"] is False
    pairs[0]["partition"] = "test"
    with pytest.raises(ProtocolError, match="test data prohibited"):
        calibrate_semantic_threshold(pairs)


def test_atomic_json_is_exclusive(tmp_path):
    path = tmp_path / "report.json"
    atomic_json(path, {"version": 1})
    with pytest.raises(FileExistsError):
        atomic_json(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 1}


def test_duplicate_document_provenance_and_input_order_are_deterministic(bundle):
    protocol, splits, _ = bundle
    a, b = copy.deepcopy(splits["train"])
    b.evidence[0].text = a.evidence[0].text
    forward = training_corpus([a, b], protocol)
    assert forward == training_corpus([b, a], protocol)
    assert len(forward) == 1
    doc = forward[0]
    assert doc["sample_ids"] == doc["provenance"]["owners"] == ["train-a", "train-b"]
    assert doc["atom_id"] == doc["corpus_id"]
    assert doc["provenance"]["original_atom_ids"] == ["train-a-atom", "train-b-atom"]


def test_source_index_map_preserves_original_and_processed_identifiers(tmp_path):
    from protograph_fc.science.datasets import prepare_from_paths

    source = tmp_path / "raw"
    source.mkdir()
    source_map = {}
    for split in ("train", "val", "test"):
        atomic_json(
            source / f"dataset_items_{split}.json",
            {"0": {"caption": "Observed " + split, "label": 0}},
        )
        source_map[split] = [{"new_id": 0, "source_split": split, "source_id": "original-" + split}]
    atomic_json(source / "source_index_map.json", source_map)
    protocol = load_protocol(ROOT / "configs/common.yaml", "MR2-E")
    manifests = prepare_from_paths(
        protocol, {"MR2-E": str(source)}, artifact_root=tmp_path / "a", limit_per_split=1
    )
    _, splits = load_manifest_bundle(manifests, permit_smoke=True)
    contract = splits["train"][0].metadata["scientific_contract"]
    assert splits["train"][0].sample_id == "MR2-E::train::original-train"
    assert (
        contract["original_sample_id"] == "original-train"
        and contract["processed_sample_id"] == "0"
    )
    assert contract["correspondence_basis"] == "source_index_map"


def test_m4fc_temporal_gate_and_ris_availability(tmp_path):
    protocol = load_protocol(ROOT / "configs/common.yaml", "M4FC")
    rows = [
        {
            "split": s,
            "task_verdict_prediction": True,
            "verdict_coarse": "false",
            "claim": "Observed claim",
            "fc_pub_date": {"train": "2023-01-01", "val": "2022-01-01", "test": "2024-01-01"}[s],
        }
        for s in ("train", "val", "test")
    ]
    with pytest.raises(ProtocolError, match="temporal order"):
        prepare_records(protocol, rows, image_root=tmp_path)
    document = {
        "dataset": "M4FC",
        "split": "train",
        "sample_ids": ["owner"],
        "origin": "independent_external_document",
        "url": "https://news.example/observed",
        "text": "Observed document",
    }
    with pytest.raises(ProtocolError, match="explicitly enabled"):
        training_corpus([], protocol, independent_documents=[document])
    protocol["RIS"]["enabled"] = True
    assert (
        training_corpus([], protocol, independent_documents=[document])[0]["provenance"]["origin"]
        == "independent_external_document"
    )
    document["metadata"] = {"annotation_context": True}
    with pytest.raises(ProtocolError, match="annotation gate"):
        training_corpus([], protocol, independent_documents=[document])


def test_production_encoder_revision_must_be_immutable(tmp_path, bundle):
    from protograph_fc.science.protocol import require_immutable_revision

    for revision in ("main", "latest", "SERVER_REQUIRED_PIN"):
        with pytest.raises(ProtocolError, match="[Ii]mmutable"):
            require_immutable_revision(revision)
    require_immutable_revision("a" * 40)
    protocol, splits, _ = bundle
    full = copy.deepcopy(protocol)
    full["scope"] = "full"
    full["fingerprint"] = fingerprint({k: v for k, v in full.items() if k != "fingerprint"})
    with pytest.raises(ProtocolError, match="full-scope synthetic"):
        build_index(
            splits["train"],
            full,
            artifact_root=tmp_path,
            encoder=HashingTextEncoder(32),
            permit_smoke=True,
        )


def test_bilingual_smoke_has_both_languages_in_each_partition(tmp_path):
    from protograph_fc.science.datasets import prepare_from_paths

    inputs = {}
    for source in ("MR2-E", "MR2-C"):
        directory = tmp_path / source
        directory.mkdir()
        for split in ("train", "val", "test"):
            atomic_json(
                directory / f"dataset_items_{split}.json",
                {
                    str(i): {"caption": "Observed claim " + str(i), "label": 0}
                    for i in range(3 if source == "MR2-E" else 4)
                },
            )
        inputs[source] = str(directory)
    protocol = load_protocol(ROOT / "configs/common.yaml", "MR2-Bi")
    manifest = prepare_from_paths(protocol, inputs, artifact_root=tmp_path / "a", limit_per_split=2)
    _, splits = load_manifest_bundle(manifest, permit_smoke=True)
    assert all({s.language for s in rows} == {"en", "zh"} for rows in splits.values())


@pytest.fixture
def legacy_mr2_inputs(tmp_path):
    from PIL import Image

    inputs, records = {}, []
    for dataset in ("MR2-E", "MR2-C"):
        folder = tmp_path / dataset
        folder.mkdir()
        Image.new("RGB", (2, 2), "blue").save(folder / "claim.png")
        direct = folder / "direct"
        direct.mkdir()
        (direct / "direct_annotation.json").write_text(
            json.dumps(
                {
                    "images_with_captions": [
                        {
                            "page_title": "Observed rainfall " + dataset,
                            "page_link": "https://publisher.example/" + dataset,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        for split in ("train", "val", "test"):
            rows = {
                str(i): {
                    "caption": " Shared &amp; Claim "
                    if i == 0
                    else dataset + " " + split + " claim " + str(i),
                    "label": i % 3,
                    "image_path": "claim.png",
                    "direct_path": "direct",
                }
                for i in range(40)
            }
            (folder / ("dataset_items_" + split + ".json")).write_text(
                json.dumps(rows), encoding="utf-8"
            )
            records.extend(
                {
                    **row,
                    "_source_dataset": dataset,
                    "_source_split": split,
                    "_source_id": key,
                    "_source_index": int(key),
                }
                for key, row in rows.items()
            )
        inputs[dataset] = str(folder)
    return inputs, records


def test_restored_caption_allocator_matches_pinned_historical_ID_assignments(legacy_mr2_inputs):
    from protograph_fc.config import mr2_split_options
    from protograph_fc.science.datasets import legacy_caption_assignments

    _, records = legacy_mr2_inputs
    assignments, groups, report = legacy_caption_assignments(
        list(reversed(records)), mr2_split_options()
    )
    # Recorded independently using the original allocator at ac8f171, blob 85149720.
    assert (
        report["assignment_fingerprint"]
        == "6c32618e40452b666c982848a395ee404600c3214c396b4409b7312e5ff4ef2d"
    )
    assert len(assignments) == len(records) == 240
    assert all(
        counts == {"train": 96, "val": 12, "test": 12}
        for counts in report["counts_by_language_regime"].values()
    )
    assert groups[("MR2-E", "train", "0")] == groups[("MR2-E", "test", "0")]
    assert groups[("MR2-E", "train", "0")] != groups[("MR2-C", "train", "0")]
    assert report["official_partition_claim"] is False and report["event_disjoint_claim"] is False


def test_restored_manifests_preserve_original_IDs_assets_and_bound_train_evidence(
    tmp_path, legacy_mr2_inputs
):
    from protograph_fc.config import load_config
    from protograph_fc.science.datasets import prepare_from_paths, sample_contract
    from protograph_fc.science.retrieval import training_corpus, assert_membership

    inputs, _ = legacy_mr2_inputs
    config = load_config(ROOT / "configs/benchmarks/mr2_bi.yaml")
    protocol = load_protocol(config["protocol"], "MR2-Bi")
    before = {p: p.read_bytes() for folder in inputs.values() for p in Path(folder).glob("*.json")}
    path = prepare_from_paths(protocol, inputs, artifact_root=tmp_path / "a")
    bound, splits = load_manifest_bundle(path)
    assert bound["evaluation_variant"] == "legacy_caption_grouped"
    assert bound["split_policy"]["preserve_source_partitions"] is False
    assert {s: len(rows) for s, rows in splits.items()} == {"train": 192, "val": 24, "test": 24}
    assert any(
        sample_contract(s)["source_split"] != s.split for rows in splits.values() for s in rows
    )
    assert all(
        s.claim_image_paths and all(a.split == s.split for a in s.evidence)
        for rows in splits.values()
        for s in rows
    )
    train_ids = {s.sample_id for s in splits["train"]}
    docs = training_corpus([s for rows in splits.values() for s in rows], bound)
    assert docs and all(d["sample_ids"] and set(d["sample_ids"]) <= train_ids for d in docs)
    assert_membership(docs, bound, train_ids)
    assert prepare_from_paths(protocol, inputs, artifact_root=tmp_path / "a") == path
    small = prepare_from_paths(
        protocol, inputs, artifact_root=tmp_path / "a", limit_per_split=3, scope="subset"
    )
    _, limited = load_manifest_bundle(small)
    membership = {s.sample_id: split for split, rows in splits.items() for s in rows}
    assert all(
        len(rows) == 3 and {s.language for s in rows} == {"en", "zh"} for rows in limited.values()
    )
    assert all(membership[s.sample_id] == split for split, rows in limited.items() for s in rows)
    assert before == {p: p.read_bytes() for p in before}
    broken = copy.deepcopy(splits)
    repeated = next(
        s for rows in broken.values() for s in rows if s.claim_text.strip() == "Shared &amp; Claim"
    )
    old = repeated.split
    new = "test" if old == "train" else "train"
    broken[old].remove(repeated)
    broken[new].append(repeated.model_copy(update={"split": new}))
    with pytest.raises(ProtocolError, match="caption groups"):
        validate_manifests(broken, bound)


def test_restored_prepare_workflow_uses_legacy_resources_and_reuses_completed_indexes(
    tmp_path, legacy_mr2_inputs, monkeypatch
):
    from protograph_fc.config import load_config
    from protograph_fc.runtime import MODELS, use_runtime
    import protograph_fc.workflows as module
    import protograph_fc.science.retrieval as retrieval

    inputs, _ = legacy_mr2_inputs
    config = load_config(ROOT / "configs/benchmarks/mr2_bi.yaml")
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["dataset"]["inputs"] = inputs
    config["execution"]["experiments"] = "full_model"
    config["runtime"].update(device="cpu", precision="fp32", progress=False)
    calls = []

    class Encoder(HashingTextEncoder):
        def encode(self, texts, **kwargs):
            calls.append(len(texts))
            return super().encode(texts, **kwargs)

    monkeypatch.setattr(
        module, "initialize_models", lambda config, **kwargs: {name: "a" * 40 for name in MODELS}
    )
    monkeypatch.setattr(retrieval, "build_text_encoder", lambda config: Encoder(1024))
    monkeypatch.setattr(
        module.Prepare,
        "semantic_vectors",
        lambda self, samples, rules: (
            HashingTextEncoder(1024).encode([s.claim_text for s in samples]),
            {"status": "SYNTHETIC_FIXTURE", "model": "test_hashing_encoder"},
        ),
    )
    workflow = module.Prepare(config)
    assert workflow.root != workflow.resource_root
    with use_runtime(workflow.runtime):
        result = workflow.run()
        assert result["resources"] == ["MR2-Bi/legacy_caption_grouped"]
        entry = workflow.catalog()["MR2-Bi/legacy_caption_grouped"]
        bound, splits = load_manifest_bundle(entry["manifests"])
        assert len(splits["test"]) == 24
        previous = list(calls)
        assert workflow.run() == result and calls == previous
        registry = workflow.bound()
        assert {r["split_protocol"] for r in registry["runs"]} == {"legacy_caption_grouped"}
        assert all(r["resource_key"] == "MR2-Bi/legacy_caption_grouped" for r in registry["runs"])
    incompatible = copy.deepcopy(config)
    incompatible["dataset"]["mr2_split"]["mode"] = "source_partitions"
    other = module.Prepare(incompatible)
    with pytest.raises(ValueError, match="prepare.py"):
        other.bound()
    incompatible["protocol"]["benchmarks"]["MR2-Bi"]["main_split_protocol"] = "source_partitions"
    incompatible["protocol"]["benchmarks"]["MR2-Bi"].pop("legacy_caption_grouping", None)
    other = module.Prepare(incompatible)
    with use_runtime(other.runtime):
        assert other.run()["resources"] == ["MR2-Bi/source_partitions"]
    # A retained alternative is not reported or bound as the active legacy pool.
    previous = list(calls)
    with use_runtime(workflow.runtime):
        assert workflow.run() == result and calls == previous
        assert set(workflow.catalog()) == {"MR2-Bi/legacy_caption_grouped"}


@pytest.fixture
def unzip_helper():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "data_unzip.py"
    spec = importlib.util.spec_from_file_location("dataset_archive_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_data_unzip_reuses_zip_and_preserves_completed_files(unzip_helper, tmp_path, monkeypatch):
    import sys
    import zipfile
    from types import SimpleNamespace

    archive = tmp_path / "data.zip"
    destination = tmp_path / "output"
    expected = {
        "data/good.txt": b"keep",
        "data/changed.txt": b"fresh",
        "data/missing.txt": b"added",
    }
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("data/empty/", b"")
        for name, content in expected.items():
            handle.writestr(name, content)
    good = destination / "data/good.txt"
    good.parent.mkdir(parents=True)
    good.write_bytes(b"keep")
    changed = destination / "data/changed.txt"
    changed.write_bytes(b"wrong")  # Same size: CRC must detect this corruption.
    previous_mtime = good.stat().st_mtime_ns
    monkeypatch.setitem(
        sys.modules,
        "gdown",
        SimpleNamespace(
            download=lambda **kwargs: pytest.fail("Existing ZIP must not contact Drive")
        ),
    )
    assert unzip_helper.main(archive, destination) == {"skipped": 1, "extracted": 2}
    assert {name: (destination / name).read_bytes() for name in expected} == expected
    assert (destination / "data/empty").is_dir()
    assert good.stat().st_mtime_ns == previous_mtime
    assert unzip_helper.main(archive, destination) == {"skipped": 3, "extracted": 0}
    assert good.stat().st_mtime_ns == previous_mtime


def test_data_unzip_explains_quota_and_retains_partial_download(
    unzip_helper, tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace

    archive = tmp_path / "data.zip"
    partial = tmp_path / "data.zip.interrupted.part"
    partial.write_bytes(b"original incomplete bytes")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("Too many users have viewed or downloaded this file recently")

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=download))
    with pytest.raises(RuntimeError, match="Google Drive download quota exceeded"):
        unzip_helper.main(archive, tmp_path / "output")
    assert len(calls) == 1 and calls[0]["resume"] is True
    assert calls[0]["id"] == "1y8JUI_iuzltbnG9INwTmq8YX_QcR95rh"
    assert partial.read_bytes() == b"original incomplete bytes"
    assert not archive.exists() and not (tmp_path / "output").exists()


def test_data_unzip_interruption_keeps_original_target_and_reuses_download(
    unzip_helper, tmp_path, monkeypatch
):
    import sys
    import zipfile
    from types import SimpleNamespace

    archive = tmp_path / "data.zip"
    destination = tmp_path / "output"
    destination.mkdir()
    target = destination / "data.bin"
    target.write_bytes(b"old")
    downloads = []

    def download(**kwargs):
        downloads.append(kwargs)
        with zipfile.ZipFile(kwargs["output"], "w") as handle:
            handle.writestr("data.bin", b"complete bytes")
        return kwargs["output"]

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=download))
    original_copy = unzip_helper.shutil.copyfileobj

    def interrupt(source, output, **kwargs):
        output.write(source.read(3))
        raise KeyboardInterrupt

    monkeypatch.setattr(unzip_helper.shutil, "copyfileobj", interrupt)
    with pytest.raises(KeyboardInterrupt):
        unzip_helper.main(archive, destination)
    assert target.read_bytes() == b"old" and not list(destination.glob("*.part"))
    monkeypatch.setattr(unzip_helper.shutil, "copyfileobj", original_copy)
    assert unzip_helper.main(archive, destination) == {"skipped": 0, "extracted": 1}
    assert target.read_bytes() == b"complete bytes" and len(downloads) == 1
    assert downloads[0]["resume"] is True


def test_data_unzip_checks_space_before_replacing_files(unzip_helper, tmp_path, monkeypatch):
    import errno
    import zipfile
    from types import SimpleNamespace

    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("data.bin", b"new bytes")
    destination = tmp_path / "output"
    destination.mkdir()
    target = destination / "data.bin"
    target.write_bytes(b"old bytes")
    monkeypatch.setattr(unzip_helper.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(OSError) as error:
        unzip_helper.main(archive, destination)
    assert error.value.errno == errno.ENOSPC
    assert target.read_bytes() == b"old bytes" and zipfile.is_zipfile(archive)
    assert list(destination.iterdir()) == [target]


def test_data_unzip_keeps_invalid_existing_archive(unzip_helper, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    archive = tmp_path / "data.zip"
    archive.write_bytes(b"incomplete ZIP to preserve")
    monkeypatch.setitem(
        sys.modules,
        "gdown",
        SimpleNamespace(download=lambda **kwargs: pytest.fail("Must preserve the existing file")),
    )
    with pytest.raises(ValueError, match="not a readable ZIP"):
        unzip_helper.main(archive, tmp_path / "output")
    assert archive.read_bytes() == b"incomplete ZIP to preserve"


@pytest.mark.parametrize("name", ["M4FC.zip", "MCFEND.zip"])
def test_data_unzip_missing_external_archive_never_downloads_mr2(
    unzip_helper, tmp_path, monkeypatch, name
):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules,
        "gdown",
        SimpleNamespace(
            download=lambda **kwargs: pytest.fail("External archives must not use the MR2 source")
        ),
    )
    with pytest.raises(FileNotFoundError, match="Upload the external archive"):
        unzip_helper.main(tmp_path / name, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("name", ["../outside.bin", "/outside.bin", "C:\\outside.bin"])
def test_data_unzip_rejects_archive_path_escape(unzip_helper, tmp_path, name):
    import zipfile

    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(name, b"outside")
    with pytest.raises(ValueError, match="escapes its destination"):
        unzip_helper.main(archive, tmp_path / "output")
    assert not list((tmp_path / "output").iterdir())


@pytest.mark.parametrize("quota", [False, True])
def test_data_unzip_real_cli_uses_script_directory_and_explains_quota(tmp_path, quota):
    import shutil
    import subprocess
    import sys
    import zipfile

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    source = Path(__file__).resolve().parents[1] / "data_unzip.py"
    script = checkout / source.name
    shutil.copyfile(source, script)
    (checkout / "gdown.py").write_text(
        "def download(**kwargs):\n"
        "    raise RuntimeError('Too many users have viewed or downloaded this file recently')\n"
    )
    if not quota:
        with zipfile.ZipFile(checkout / "data.zip", "w") as archive:
            archive.writestr("data/input.txt", b"actual local bytes")
    result = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == (2 if quota else 0), result.stderr
    if quota:
        assert "Google Drive download quota exceeded" in result.stderr
        assert "Traceback" not in result.stderr
    else:
        assert "Reusing existing ZIP" in result.stdout
        assert (checkout / "data/input.txt").read_bytes() == b"actual local bytes"
        assert not (tmp_path / "data").exists()


def test_event_candidates_require_human_identity_and_do_not_repartition_training_groups():
    from protograph_fc.config import read_yaml
    from protograph_fc.science.overlap import overlap_annotation_items

    samples = [
        make_sample("a", "train", "First claim", evidence=False),
        make_sample("b", "test", "Different proposition", evidence=False),
    ]
    rules = read_yaml(ROOT / "configs/common.yaml")["dataset"]["overlap"]
    vectors = np.array([[1.0, 0.0], [0.85, np.sqrt(1 - 0.85**2)]])
    groups, report = audit_overlap(samples, rules, embeddings=vectors)
    assert len(groups) == 2 and len(report["event_candidates"]) == 1
    assert (
        not report["edges"] and report["equivalence_validation"]["event"]["status"] == "UNVERIFIED"
    )
    sheet = list(overlap_annotation_items(samples, report))
    assert sheet[0]["equivalent"] is None and sheet[0]["human_annotation"] is None
    assert not {"score", "predicted_label", "label_id"}.intersection(sheet[0])
    decision = {
        "left": "a",
        "right": "b",
        "kind": "event",
        "equivalent": True,
        "human_annotation": True,
        "annotator_id": "independent-reviewer",
        "prediction_blind": True,
    }
    after, reviewed = audit_overlap(samples, rules, embeddings=vectors, annotations=[decision])
    assert after == groups
    assert reviewed["equivalence_validation"]["event"]["status"] == "VERIFIED"
    assert any(e["signal"] == "validated_event_identity" for e in reviewed["edges"])
    with pytest.raises(ProtocolError, match="human identity"):
        audit_overlap(
            samples,
            rules,
            embeddings=vectors,
            annotations=[{**decision, "human_annotation": False}],
        )


def test_document_content_overlap_hashes_observed_bodies_and_deduplicates_claim_pairs():
    from protograph_fc.science.overlap import evidence_document_overlap

    samples = [
        make_sample("a", "train", "first"),
        make_sample("b", "val", "second"),
        make_sample("c", "test", "third", evidence=False),
    ]
    for i, s in enumerate(samples[:2]):
        s.evidence[0].text = "Observed shared article body"
        s.evidence[0].url = f"https://publisher.example/{i}"
        s.evidence.append(s.evidence[0].model_copy(update={"atom_id": str(i) + "copy"}))
    report = evidence_document_overlap(samples)
    pair = report["cross_partition"]["train-val"]
    assert pair["shared_content_sha256"] == pair["unique_claim_pairs"] == 1
    assert pair["shared_canonical_urls"] == 0 and pair["pair_ratio"] == 1
    assert report["claims_with_observed_bodies"] == 2 and report["status"] == "PARTIAL"
    assert not report["verified_fact_check_identity"]
