from __future__ import annotations
import math
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
import numpy as np
from protograph_fc.core import MissingDependencyError

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u9fff]")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


@dataclass
class BM25Index:
    k1: float = 1.5
    b: float = 0.75
    doc_ids: list[str] = field(default_factory=list)
    doc_lengths: list[int] = field(default_factory=list)
    term_freqs: list[Counter[str]] = field(default_factory=list)
    doc_freqs: dict[str, int] = field(default_factory=dict)
    term_postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    avg_doc_len: float = 0.0

    def fit(
        self,
        documents: list[tuple[str, str]],
        *,
        show_progress: bool = False,
        desc: str = "Building BM25",
    ) -> "BM25Index":
        self.doc_ids = []
        self.doc_lengths = []
        self.term_freqs = []
        df: defaultdict[str, int] = defaultdict(int)
        for doc_id, text in _progress_iter(
            documents,
            enabled=show_progress,
            total=len(documents),
            desc=desc,
            unit="doc",
        ):
            tokens = tokenize(text)
            tf = Counter(tokens)
            self.doc_ids.append(doc_id)
            self.doc_lengths.append(len(tokens))
            self.term_freqs.append(tf)
            for term in tf:
                df[term] += 1
        self.doc_freqs = dict(df)
        self.term_postings = {}
        self.avg_doc_len = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        return self

    def search(self, query: str, *, top_k: int = 20) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        self._ensure_postings()
        query_terms = tokenize(query)
        scores: defaultdict[int, float] = defaultdict(float)
        n_docs = len(self.doc_ids)
        for term in query_terms:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for idx, freq in self.term_postings.get(term, []):
                denom = freq + self.k1 * (
                    1.0 - self.b + self.b * self.doc_lengths[idx] / max(self.avg_doc_len, 1e-9)
                )
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.doc_ids[item[0]]))
        return [(self.doc_ids[idx], score) for idx, score in ranked[:top_k] if score > 0.0]

    def save(
        self,
        path: str | Path,
        *,
        show_progress: bool = False,
        desc: str = "Saving BM25",
    ) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.tmp")
        with tmp.open("wb") as f:
            writer = _ProgressWriter(f, enabled=show_progress, desc=desc)
            try:
                pickle.dump(self, writer, protocol=pickle.HIGHEST_PROTOCOL)
            finally:
                writer.close()
        tmp.replace(p)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        show_progress: bool = False,
        desc: str = "Loading BM25",
    ) -> "BM25Index":
        p = Path(path)
        with p.open("rb") as f:
            reader = _ProgressReader(f, enabled=show_progress, total=p.stat().st_size, desc=desc)
            try:
                obj = pickle.load(reader)
            finally:
                reader.close()
        if not isinstance(obj, cls):
            raise TypeError(f"Expected BM25Index in {path}")
        obj._ensure_postings(show_progress=show_progress)
        return obj

    def _ensure_postings(self, *, show_progress: bool = False) -> None:
        if getattr(self, "term_postings", None):
            return
        postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, tf in _progress_iter(
            enumerate(getattr(self, "term_freqs", [])),
            enabled=show_progress,
            total=len(getattr(self, "term_freqs", [])),
            desc="[retrieve] BM25 postings",
            unit="doc",
        ):
            for term, freq in tf.items():
                postings[term].append((idx, int(freq)))
        self.term_postings = dict(postings)
        self.term_freqs = []


def _progress_iter(
    iterable: Iterable[tuple[str, str]],
    *,
    enabled: bool,
    total: int | None,
    desc: str,
    unit: str,
) -> Iterable[tuple[str, str]]:
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit=unit, dynamic_ncols=True)


class _ProgressWriter:
    def __init__(self, handle: Any, *, enabled: bool, desc: str) -> None:
        self.handle = handle
        self.bar = None
        if enabled:
            try:
                from tqdm.auto import tqdm
            except ImportError:
                self.bar = None
            else:
                self.bar = tqdm(
                    total=None,
                    desc=desc,
                    unit="B",
                    unit_scale=True,
                    dynamic_ncols=True,
                )

    def write(self, data: bytes) -> int:
        written = self.handle.write(data)
        if self.bar is not None:
            self.bar.update(written if written is not None else len(data))
        return written

    def flush(self) -> None:
        self.handle.flush()

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.handle, name)


class _ProgressReader:
    def __init__(self, handle: Any, *, enabled: bool, total: int, desc: str) -> None:
        self.handle = handle
        self.bar = None
        if enabled:
            try:
                from tqdm.auto import tqdm
            except ImportError:
                self.bar = None
            else:
                self.bar = tqdm(
                    total=total,
                    desc=desc,
                    unit="B",
                    unit_scale=True,
                    dynamic_ncols=True,
                )

    def read(self, size: int = -1) -> bytes:
        data = self.handle.read(size)
        if self.bar is not None:
            self.bar.update(len(data))
        return data

    def readline(self, size: int = -1) -> bytes:
        data = self.handle.readline(size)
        if self.bar is not None:
            self.bar.update(len(data))
        return data

    def readinto(self, buffer: Any) -> int:
        count = self.handle.readinto(buffer)
        if self.bar is not None:
            self.bar.update(count or 0)
        return count

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.handle, name)


class VectorIndex:
    def __init__(
        self,
        dimension: int,
        *,
        backend: str = "numpy",
        require_faiss: bool = False,
        use_gpu: bool | str = False,
    ):
        self.dimension = dimension
        self.backend = backend
        self.require_faiss = require_faiss
        self.ids: list[str] = []
        self.vectors = np.zeros((0, dimension), dtype=np.float32)
        self._faiss_index = None
        self._faiss_gpu_resources = None
        self._torch = None
        self._torch_vectors = None
        self._torch_device = None
        self.accelerator = "numpy"
        if backend == "faiss":
            try:
                import faiss  # type: ignore
            except ModuleNotFoundError as exc:
                if require_faiss:
                    raise MissingDependencyError(
                        "FAISS is required for production dense retrieval indexes. "
                        "Install faiss-cpu/faiss-gpu or explicitly use the numpy "
                        "index backend for CI-sized tests."
                    ) from exc
                self.backend = "numpy"
            else:
                index = faiss.IndexFlatIP(dimension)
                self._faiss_index, self._faiss_gpu_resources, self.accelerator = (
                    _maybe_gpu_faiss_index(
                        faiss,
                        index,
                        use_gpu=use_gpu,
                    )
                )

    def add(
        self,
        ids: list[str],
        vectors: np.ndarray,
        *,
        show_progress: bool = False,
        desc: str = "Adding vectors",
        chunk_size: int = 100_000,
    ) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"Expected vectors shape [n,{self.dimension}], got {vectors.shape}")
        if len(ids) != vectors.shape[0]:
            raise ValueError(f"Expected {vectors.shape[0]} ids, got {len(ids)}")
        chunk_size = max(int(chunk_size), 1)
        normalized = np.empty_like(vectors, dtype=np.float32)
        self.ids.extend(ids)
        for start in _progress_iter(
            range(0, vectors.shape[0], chunk_size),
            enabled=show_progress,
            total=(vectors.shape[0] + chunk_size - 1) // chunk_size,
            desc=desc,
            unit="chunk",
        ):
            end = min(start + chunk_size, vectors.shape[0])
            chunk = vectors[start:end]
            norms = np.linalg.norm(chunk, axis=1, keepdims=True)
            chunk = chunk / np.maximum(norms, 1e-12)
            normalized[start:end] = chunk
            if self._faiss_index is not None:
                self._faiss_index.add(chunk)
        if self.vectors.size:
            combined = np.empty(
                (self.vectors.shape[0] + normalized.shape[0], self.dimension),
                dtype=np.float32,
            )
            combined[: self.vectors.shape[0]] = self.vectors
            combined[self.vectors.shape[0] :] = normalized
            self.vectors = combined
        else:
            self.vectors = normalized

    def search(
        self,
        query_vectors: np.ndarray,
        *,
        top_k: int = 20,
        show_progress: bool = False,
        desc: str = "Vector search",
    ) -> list[list[tuple[str, float]]]:
        query_vectors = np.asarray(query_vectors, dtype=np.float32)
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
        query_vectors = query_vectors / np.maximum(norms, 1e-12)
        if not self.ids:
            return [[] for _ in range(query_vectors.shape[0])]
        if self._torch_vectors is not None:
            return self._search_torch_cuda(
                query_vectors,
                top_k=top_k,
                show_progress=show_progress,
                desc=desc,
            )
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query_vectors, min(top_k, len(self.ids)))
            faiss_results: list[list[tuple[str, float]]] = []
            for score_row, index_row in zip(scores, indices):
                row = []
                for idx, score in zip(index_row, score_row):
                    if idx < 0:
                        continue
                    if float(score) > 0:
                        row.append((self.ids[int(idx)], float(score)))
                faiss_results.append(row)
            return faiss_results
        results: list[list[tuple[str, float]]] = []
        for row in _progress_iter(
            query_vectors,
            enabled=show_progress,
            total=query_vectors.shape[0],
            desc=desc,
            unit="query",
        ):
            scores = row @ self.vectors.T
            limit = min(top_k, len(scores))
            if limit <= 0:
                results.append([])
                continue
            if limit < len(scores):
                candidate_idx = np.argpartition(-scores, limit - 1)[:limit]
                idx = candidate_idx[np.argsort(-scores[candidate_idx])]
            else:
                idx = np.argsort(-scores)
            results.append([(self.ids[i], float(scores[i])) for i in idx if scores[i] > 0])
        return results

    def save(
        self,
        path: str | Path,
        *,
        show_progress: bool = False,
        desc: str = "Saving vector index",
    ) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.tmp")
        with tmp.open("wb") as f:
            writer = _ProgressWriter(f, enabled=show_progress, desc=desc)
            try:
                pickle.dump(
                    {
                        "dimension": self.dimension,
                        "ids": self.ids,
                        "vectors": self.vectors,
                        "backend": self.backend,
                    },
                    writer,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            finally:
                writer.close()
        tmp.replace(p)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        show_progress: bool = False,
        desc: str = "Loading vector index",
        use_gpu: bool | str = False,
    ) -> "VectorIndex":
        p = Path(path)
        with p.open("rb") as f:
            reader = _ProgressReader(f, enabled=show_progress, total=p.stat().st_size, desc=desc)
            try:
                payload = pickle.load(reader)
            finally:
                reader.close()
        obj = cls(
            int(payload["dimension"]),
            backend=str(payload.get("backend", "numpy")),
            use_gpu=use_gpu,
        )
        obj.ids = list(payload["ids"])
        obj.vectors = np.asarray(payload["vectors"], dtype=np.float32)
        if obj._faiss_index is not None and obj.vectors.size:
            chunk_size = 100_000
            for start in _progress_iter(
                range(0, obj.vectors.shape[0], chunk_size),
                enabled=show_progress,
                total=(obj.vectors.shape[0] + chunk_size - 1) // chunk_size,
                desc=f"{desc} FAISS add",
                unit="chunk",
            ):
                end = min(start + chunk_size, obj.vectors.shape[0])
                obj._faiss_index.add(obj.vectors[start:end])
        if obj.accelerator in {"faiss_cpu", "numpy"}:
            obj._maybe_enable_torch_cuda(use_gpu)
        return obj

    def _maybe_enable_torch_cuda(self, use_gpu: bool | str) -> None:
        if not _wants_gpu(use_gpu):
            return
        try:
            import torch  # type: ignore
        except ModuleNotFoundError:
            return
        if not torch.cuda.is_available():
            return
        try:
            device = torch.device(
                use_gpu if isinstance(use_gpu, str) and use_gpu.startswith("cuda") else "cuda"
            )
            self._torch_vectors = torch.from_numpy(self.vectors).to(device)
        except Exception:
            self._torch_vectors = None
            return
        self._torch = torch
        self._torch_device = device
        self.accelerator = "torch_cuda"

    def _search_torch_cuda(
        self,
        query_vectors: np.ndarray,
        *,
        top_k: int,
        show_progress: bool,
        desc: str,
    ) -> list[list[tuple[str, float]]]:
        torch = self._torch
        if torch is None or self._torch_vectors is None or self._torch_device is None:
            raise RuntimeError("Torch CUDA vector index was not initialized")
        q = torch.as_tensor(query_vectors, dtype=torch.float32, device=self._torch_device)
        # search() already normalized the float32 input, as for FAISS/NumPy.
        k = min(top_k, len(self.ids))
        results: list[list[tuple[str, float]]] = []
        query_chunk_size = 64
        with torch.no_grad():
            chunks = range(0, q.shape[0], query_chunk_size)
            for start in _progress_iter(
                chunks,
                enabled=show_progress,
                total=(q.shape[0] + query_chunk_size - 1) // query_chunk_size,
                desc=desc,
                unit="chunk",
            ):
                q_chunk = q[start : start + query_chunk_size]
                scores = q_chunk @ self._torch_vectors.T
                values, indices = torch.topk(scores, k=k, dim=1)
                values_cpu = values.detach().cpu().numpy()
                indices_cpu = indices.detach().cpu().numpy()
                for value_row, index_row in zip(values_cpu, indices_cpu):
                    row = []
                    for idx, score in zip(index_row, value_row):
                        if float(score) > 0:
                            row.append((self.ids[int(idx)], float(score)))
                    results.append(row)
                del scores, values, indices
        return results


class _ProgressWriter:
    def __init__(self, handle: Any, *, enabled: bool, desc: str) -> None:
        self.handle = handle
        self.bar = None
        if enabled:
            try:
                from tqdm.auto import tqdm
            except ImportError:
                self.bar = None
            else:
                self.bar = tqdm(
                    total=None,
                    desc=desc,
                    unit="B",
                    unit_scale=True,
                    dynamic_ncols=True,
                )

    def write(self, data: bytes) -> int:
        written = self.handle.write(data)
        if self.bar is not None:
            self.bar.update(written if written is not None else len(data))
        return written

    def flush(self) -> None:
        self.handle.flush()

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.handle, name)


class _ProgressReader:
    def __init__(self, handle: Any, *, enabled: bool, total: int, desc: str) -> None:
        self.handle = handle
        self.bar = None
        if enabled:
            try:
                from tqdm.auto import tqdm
            except ImportError:
                self.bar = None
            else:
                self.bar = tqdm(
                    total=total,
                    desc=desc,
                    unit="B",
                    unit_scale=True,
                    dynamic_ncols=True,
                )

    def read(self, size: int = -1) -> bytes:
        data = self.handle.read(size)
        if self.bar is not None:
            self.bar.update(len(data))
        return data

    def readline(self, size: int = -1) -> bytes:
        data = self.handle.readline(size)
        if self.bar is not None:
            self.bar.update(len(data))
        return data

    def readinto(self, buffer: Any) -> int:
        count = self.handle.readinto(buffer)
        if self.bar is not None:
            self.bar.update(count or 0)
        return count

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.handle, name)


def _progress_iter(
    iterable: Any,
    *,
    enabled: bool,
    total: int | None,
    desc: str,
    unit: str,
) -> Any:
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit=unit, dynamic_ncols=True)


def _maybe_gpu_faiss_index(faiss: Any, index: Any, *, use_gpu: bool | str) -> tuple[Any, Any, str]:
    if not _wants_gpu(use_gpu):
        return index, None, "faiss_cpu"
    if not hasattr(faiss, "StandardGpuResources") or not hasattr(faiss, "index_cpu_to_gpu"):
        return index, None, "faiss_cpu"
    try:
        if hasattr(faiss, "get_num_gpus") and int(faiss.get_num_gpus()) <= 0:
            return index, None, "faiss_cpu"
        resources = faiss.StandardGpuResources()
        ordinal = (
            int(use_gpu.split(":")[1])
            if isinstance(use_gpu, str) and re.fullmatch(r"cuda:\d+", use_gpu)
            else 0
        )
        gpu_index = faiss.index_cpu_to_gpu(resources, ordinal, index)
    except Exception:
        return index, None, "faiss_cpu"
    return gpu_index, resources, "faiss_gpu"


def _wants_gpu(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "gpu", "cuda", "auto"} or bool(
        re.fullmatch(r"cuda:\d+", text)
    )
