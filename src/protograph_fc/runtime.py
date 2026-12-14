"""Portable execution policy and automatic resource/model initialization.

Hardware selection is independent of scientific budgets and model definitions.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.util
import importlib.metadata
import json
import os
import platform
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache

from .science.artifacts import atomic_json, fingerprint

MODELS = ("BAAI/bge-m3", "FacebookAI/xlm-roberta-large", "openai/clip-vit-large-patch14")
_CURRENT = contextvars.ContextVar("evigraph_runtime", default=None)


@lru_cache(maxsize=1)
def library_versions():
    """Record numerical/data library versions without importing pretrained stacks."""
    versions = {}
    for name in (
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "pydantic",
        "Pillow",
        "transformers",
        "sentence-transformers",
        "tokenizers",
        "torchvision",
        "sentencepiece",
        "safetensors",
        "protobuf",
        "accelerate",
        "huggingface-hub",
        "trafilatura",
        "htmldate",
        "courlan",
        "jusText",
        "lxml",
    ):
        try:
            versions[name] = importlib.metadata.version(name).split("+")[0]
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


@dataclass(frozen=True)
class Runtime:
    device: str
    precision: str
    progress: bool = True
    deterministic: bool = True
    allow_tf32: bool = False
    index_backend: str = "numpy"
    observations: dict | None = None
    retrieval_batch_size: int = 32
    image_batch_size: int = 16
    num_workers: int = 0
    vector_device: str = "auto"
    num_threads: int | None = None
    text_batch_size: int = 64
    text_batch_tokens: int = 16384

    @property
    def vector_search_device(self):
        return self.device if self.vector_device == "auto" else self.vector_device

    def preparation(self):
        return {
            "retrieval_batch_size": self.retrieval_batch_size,
            "image_batch_size": self.image_batch_size,
            "num_workers": self.num_workers,
            "num_threads": self.num_threads,
            "vector_device": self.vector_search_device,
            "embedding_precision": "fp32",
            "vector_precision": "fp32",
            **self.text_encoding(),
        }

    def text_encoding(self):
        return {
            "text_batch_size": self.text_batch_size,
            "text_batch_tokens": self.text_batch_tokens,
            "text_oom_policy": "halve_failed_cuda_inference_batch",
        }

    @property
    def device_type(self):
        return self.device.split(":")[0]

    def identity(self):
        import torch

        return {
            "device_type": self.device_type,
            "precision": self.precision,
            "deterministic": self.deterministic,
            "allow_tf32": self.allow_tf32,
            "torch": torch.__version__.split("+")[0],
            "software": library_versions(),
            "validation_precision": "fp32",
            "cuda": torch.version.cuda if self.device_type == "cuda" else None,
        }

    def record(self):
        identity = self.identity()
        return {
            "device": self.device,
            **identity,
            "runtime_fingerprint": fingerprint(identity),
            "index_backend": self.index_backend,
            "observations": self.observations or {},
            "preparation": self.preparation(),
        }

    def autocast(self, precision=None):
        import torch

        mode = precision or self.precision
        if mode == "fp32":
            return contextlib.nullcontext()
        return torch.autocast(
            self.device_type, dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[mode]
        )


def effective_cpu_count():
    """Respect CPU affinity and Linux container quotas without changing budgets."""
    count = os.cpu_count() or 1
    try:
        import psutil

        count = min(count, len(psutil.Process().cpu_affinity()))
    except (ImportError, AttributeError, OSError):
        pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, (int(quota) + int(period) - 1) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, count)


def resolve_runtime(settings=None):
    import torch

    settings = settings or {}
    requested = settings.get("device", "auto")
    device = (
        ("cuda:0" if torch.cuda.is_available() else "cpu")
        if requested == "auto"
        else str(requested)
    )
    if device == "cuda":
        device = "cuda:0"
    if device != "cpu" and not re.fullmatch(r"cuda:\d+", device):
        raise ValueError("runtime.device must be auto, cpu, cuda, or cuda:N")
    observations = {
        "os": platform.system(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cuda_available": torch.cuda.is_available(),
        "visible_cuda_devices": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    bf16 = False
    if device.startswith("cuda"):
        index = int(device.split(":")[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(
                f"Requested {device} is unavailable. Set runtime.device: cpu or install a compatible CUDA PyTorch build/driver."
            )
        with torch.cuda.device(index):
            properties = torch.cuda.get_device_properties(index)
            bf16 = torch.cuda.is_bf16_supported()
        observations.update(
            gpu=properties.name,
            gpu_memory_bytes=properties.total_memory,
            compute_capability=[properties.major, properties.minor],
            bf16_supported=bf16,
        )
    precision = settings.get("precision", "auto")
    if precision == "auto":
        precision = ("bf16" if bf16 else "fp16") if device.startswith("cuda") else "fp32"
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("runtime.precision must be auto, fp32, bf16, or fp16")
    if precision == "fp16" and device == "cpu":
        raise ValueError("fp16 training requires CUDA; choose fp32 or explicit CPU bf16.")
    if precision == "bf16" and device.startswith("cuda") and not bf16:
        raise ValueError(
            "The selected CUDA device does not support bf16; choose fp16, fp32 or auto."
        )
    if precision != "fp32" and not torch.amp.autocast_mode.is_autocast_available(
        device.split(":")[0]
    ):
        raise ValueError(
            "Autocast is unavailable for the selected device; choose runtime.precision: fp32."
        )
    backend = settings.get("index_backend", "auto")
    faiss = importlib.util.find_spec("faiss") is not None
    if backend == "auto":
        backend = "faiss" if faiss else "numpy"
    if backend not in {"faiss", "numpy"} or (backend == "faiss" and not faiss):
        raise ValueError(
            "Requested FAISS backend is unavailable. Install faiss-cpu or choose runtime.index_backend: numpy/auto (exact inner-product search)."
        )
    cpus = effective_cpu_count()
    workers = settings.get("num_workers", "auto")
    if workers == "auto":
        workers = min(4, cpus) if device.startswith("cuda") else 0
    vector_device = settings.get("vector_device", "auto")
    if vector_device == "cuda":
        vector_device = "cuda:0"
    if vector_device not in {"auto", "cpu"}:
        if not re.fullmatch(r"cuda:\d+", str(vector_device)):
            raise ValueError("runtime.vector_device must be auto, cpu, cuda, or cuda:N")
        if (
            not torch.cuda.is_available()
            or int(vector_device.split(":")[1]) >= torch.cuda.device_count()
        ):
            raise ValueError("Requested vector-search CUDA device is unavailable: " + vector_device)
    observations["effective_cpu_count"] = cpus
    return Runtime(
        device,
        precision,
        settings.get("progress", True),
        settings.get("deterministic", True),
        settings.get("allow_tf32", False),
        backend,
        observations,
        retrieval_batch_size=settings.get("retrieval_batch_size", 32),
        image_batch_size=settings.get("image_batch_size", 16),
        num_workers=workers,
        vector_device=vector_device,
        num_threads=settings.get("num_threads") or min(torch.get_num_threads(), cpus),
        text_batch_size=settings.get("text_batch_size", 64),
        text_batch_tokens=settings.get("text_batch_tokens", 16384),
    )


def current_runtime():
    return _CURRENT.get() or resolve_runtime()


def progress_enabled():
    """Read the active policy without initializing PyTorch or detecting hardware."""
    runtime = _CURRENT.get()
    return bool(runtime is not None and runtime.progress)


def encode_texts(encoder, texts, *, show_progress=False, desc="Encoding texts", runtime=None):
    """Encode text with a bounded padded-token budget.

    Padding, not only document count, determines transformer memory. Token lengths
    come from the unchanged model tokenizer on CPU. Completed batches stay on CPU;
    only a failed CUDA inference batch is retried, after its traceback is released.
    """
    import numpy as np

    model = getattr(encoder, "model", None)
    if getattr(encoder, "backend", None) != "sentence_transformers" or not callable(
        getattr(model, "tokenize", None)
    ):
        return encoder.encode(texts, show_progress=show_progress)
    import gc
    import torch
    from collections import deque
    from tqdm.auto import tqdm

    runtime = runtime or current_runtime()
    texts = list(texts)
    output = np.empty((len(texts), encoder.dimension), dtype=np.float32)
    # Sorting affects padding only; vectors are restored to the caller's order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    stats = {
        **runtime.text_encoding(),
        "documents": len(texts),
        "completed_documents": 0,
        "successful_batch_sizes": {},
        "oom_retries": 0,
        "longest_sequence_tokens": 0,
        "max_padded_batch_tokens": 0,
        "embedding_precision": "fp32",
    }
    encoder.encoding_stats = stats

    def attempt(indices):
        try:
            return np.asarray(
                encoder.encode([texts[i] for i in indices], show_progress=False),
                dtype=np.float32,
            )
        except torch.cuda.OutOfMemoryError as exc:
            device = str(getattr(encoder, "device", None) or runtime.device)
            if not device.startswith("cuda"):
                raise
            if len(indices) == 1:
                raise torch.cuda.OutOfMemoryError(
                    "Text embedding cannot fit even one document on "
                    + device
                    + "; input position "
                    + str(indices[0])
                    + ". Text, model sequence limit and fp32 are unchanged. Free GPU "
                    "memory or explicitly select runtime.device: cpu. " + str(exc)
                ) from exc
            # Release the exception traceback before collecting its live CUDA tensors.
            return None

    with tqdm(
        total=len(texts),
        desc=desc,
        unit="doc",
        dynamic_ncols=True,
        mininterval=1.0,
        disable=not show_progress,
    ) as bar:
        for start in range(0, len(order), runtime.text_batch_size):
            window = order[start : start + runtime.text_batch_size]
            features = model.tokenize([texts[i] for i in window])
            mask = features.get("attention_mask")
            lengths = (
                mask.sum(dim=1).tolist()
                if mask is not None
                else [features["input_ids"].shape[1]] * len(window)
            )
            del features, mask
            lengths = {i: max(1, int(n)) for i, n in zip(window, lengths, strict=True)}
            stats["longest_sequence_tokens"] = max(
                stats["longest_sequence_tokens"], *lengths.values()
            )
            pending, batch, longest = deque(), [], 0
            for i in window:
                padded = max(longest, lengths[i])
                if batch and (len(batch) + 1) * padded > runtime.text_batch_tokens:
                    pending.append(batch)
                    batch, longest = [], 0
                batch.append(i)
                longest = max(longest, lengths[i])
            if batch:
                pending.append(batch)
            while pending:
                indices = pending.popleft()
                vectors = attempt(indices)
                if vectors is None:
                    gc.collect()
                    device = str(getattr(encoder, "device", None) or runtime.device)
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                    middle = len(indices) // 2
                    pending.appendleft(indices[middle:])
                    pending.appendleft(indices[:middle])
                    stats["oom_retries"] += 1
                    bar.set_postfix(oom_retries=stats["oom_retries"], batch=middle)
                    continue
                if (
                    vectors.shape != (len(indices), encoder.dimension)
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError("Text encoder must return one finite vector per document")
                output[indices] = vectors
                size = str(len(indices))
                stats["successful_batch_sizes"][size] = (
                    stats["successful_batch_sizes"].get(size, 0) + 1
                )
                padded = len(indices) * max(lengths[i] for i in indices)
                stats["max_padded_batch_tokens"] = max(stats["max_padded_batch_tokens"], padded)
                stats["completed_documents"] += len(indices)
                bar.set_postfix(
                    batch=len(indices),
                    tokens=padded,
                    oom_retries=stats["oom_retries"],
                    refresh=False,
                )
                bar.update(len(indices))
                del vectors
    return output


@contextlib.contextmanager
def use_runtime(runtime):
    token = _CURRENT.set(runtime)
    try:
        yield runtime
    finally:
        _CURRENT.reset(token)


def preflight(config, *, create=True):
    """Resolve device capabilities and validate writable runtime resources."""
    import torch

    runtime = resolve_runtime(config.get("runtime"))
    settings = config.get("runtime", {})
    torch.set_num_threads(runtime.num_threads)
    if runtime.index_backend == "faiss":
        import faiss

        faiss.omp_set_num_threads(runtime.num_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = runtime.deterministic
    torch.backends.cuda.matmul.allow_tf32 = runtime.allow_tf32
    torch.backends.cudnn.allow_tf32 = runtime.allow_tf32
    os.environ["PROTOGRAPH_RETRIEVAL_DEVICE"] = runtime.device
    os.environ["PROTOGRAPH_CLIP_DEVICE"] = runtime.device
    if not create:
        return runtime
    try:
        value = torch.ones((2, 2), device=runtime.device, requires_grad=True)
        with runtime.autocast():
            loss = (value @ value).square().mean()
        loss.backward()
        if not torch.isfinite(value.grad).all():
            raise ValueError("Nonfinite device/precision probe")
        if runtime.device_type == "cuda":
            torch.cuda.synchronize(runtime.device)
        runtime.observations["tensor_forward_backward_probe"] = True
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"The selected {runtime.device}/{runtime.precision} cannot execute a basic tensor forward/backward. Check the PyTorch build/driver or choose a supported runtime override. {exc}"
        ) from exc
    for name, value in config["paths"].items():
        path = Path(value)
        try:
            path.mkdir(parents=True, exist_ok=True)
            import tempfile

            with tempfile.TemporaryFile(dir=path) as probe:
                probe.write(b"preflight")
                probe.flush()
        except OSError as exc:
            raise ValueError(f"Cannot initialize paths.{name}: {path}: {exc}") from exc
    minimum = settings.get("min_free_disk_gb", 0)
    free = shutil.disk_usage(config["paths"]["run"]).free
    if free < minimum * 1024**3:
        raise ValueError(
            f"Configured disk requirement is {minimum} GiB; execution filesystem has {free / 1024**3:.1f} GiB free."
        )
    minimum_gpu = settings.get("min_gpu_memory_gb", 0)
    if minimum_gpu and (
        runtime.device_type != "cuda"
        or runtime.observations["gpu_memory_bytes"] < minimum_gpu * 1024**3
    ):
        raise ValueError(f"Configured runtime.min_gpu_memory_gb={minimum_gpu} is not satisfied.")
    return runtime


def initialize_models(config, *, names=MODELS):
    """Pin revisions once; use existing snapshots or fetch missing files automatically."""
    from .experiments.recovery import process_lock

    root = Path(config["paths"]["model_cache"])
    settings = config.get("runtime", {})
    offline = settings.get("offline", False)
    can_download = settings.get("download_models", True) and not offline
    root.mkdir(parents=True, exist_ok=True)
    output = root / "revisions.json"
    with process_lock(root / "initialization.lock"):
        revisions = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
        overrides = settings.get("model_revisions", {})
        if any(name not in MODELS for name in overrides):
            raise ValueError(
                "runtime.model_revisions contains a model outside the scientific protocol"
            )
        from huggingface_hub import HfApi, snapshot_download

        for name in MODELS:
            revision = overrides.get(name) or revisions.get(name)
            model_dir = root / "hub" / ("models--" + name.replace("/", "--"))
            if revision is None:
                ref = model_dir / "refs/main"
                if ref.is_file():
                    revision = ref.read_text().strip()
            if revision is None:
                if not can_download:
                    raise ValueError(
                        f"No immutable cached revision for {name}. Enable runtime.download_models or supply runtime.model_revisions and a populated cache."
                    )
                revision = HfApi().model_info(name).sha
            if not re.fullmatch(r"[0-9a-f]{40}", str(revision)):
                raise ValueError(f"{name} requires an immutable 40-character model revision")
            if name in revisions and revisions[name] != revision:
                raise ValueError(
                    f"Model revision for {name} differs from the initialized cache. Use a separate paths.model_cache for a different revision."
                )
            revisions[name] = revision
        # Persist all immutable pins before downloading any model weights.
        atomic_json(output, revisions, replace=True)
        for name in names:
            try:
                cached = None
                try:
                    cached = snapshot_download(
                        name,
                        revision=revisions[name],
                        cache_dir=root / "hub",
                        local_files_only=True,
                    )
                except Exception:
                    pass
                if cached and snapshot_complete(cached):
                    continue
                if not can_download:
                    raise ValueError(
                        "Required config/tokenizer/model weight files are absent from the offline snapshot"
                    )
                info = HfApi().model_info(name, revision=revisions[name])
                files = [item.rfilename for item in info.siblings]
                safe = any("/" not in n and n.endswith(".safetensors") for n in files)
                allowed = [
                    n
                    for n in files
                    if (
                        "/" not in n
                        and (
                            n.endswith((".json", ".txt", ".model", ".safetensors"))
                            or (not safe and n.endswith(".bin"))
                        )
                    )
                    or n.startswith(("1_Pooling/", "2_Normalize/"))
                ]
                path = snapshot_download(
                    name, revision=revisions[name], cache_dir=root / "hub", allow_patterns=allowed
                )
                if not snapshot_complete(path):
                    raise ValueError(
                        "Downloaded snapshot is missing required config/tokenizer/weight files"
                    )
            except Exception as exc:
                raise ValueError(
                    f"Model cache for {name}@{revisions[name]} is incomplete or unavailable. Check runtime.offline/download_models, network/access and paths.model_cache. {type(exc).__name__}: {exc}"
                ) from exc
        return revisions


def snapshot_complete(path):
    path = Path(path)
    if not (path / "config.json").is_file():
        return False
    if not any(
        p.is_file() and p.stat().st_size > 0
        for pattern in ("*.safetensors", "*.bin")
        for p in path.glob(pattern)
    ):
        return False
    for index in path.glob("*index.json"):
        mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        if any(not (path / name).is_file() for name in mapping.values()):
            return False
    return any(
        (path / name).is_file()
        for name in ("tokenizer.json", "sentencepiece.bpe.model", "tokenizer.model", "vocab.json")
    )


def resource_error(exc):
    message = str(exc)
    if isinstance(exc, MemoryError) or "out of memory" in message.lower():
        return (
            "Actual memory allocation failed. For text preparation, runtime.text_batch_size "
            "and runtime.text_batch_tokens control inference memory; a single-document failure "
            "requires free memory or an explicit runtime.device: cpu override. Training budgets "
            "are independent and are never reduced automatically. " + message
        )
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == 28:
        return (
            "Execution filesystem is full. Add storage or choose paths with sufficient free space; checkpoints/logs are retained. "
            + message
        )
    return message
