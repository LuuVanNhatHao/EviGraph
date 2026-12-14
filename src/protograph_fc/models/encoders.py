from __future__ import annotations
import os
from abc import ABC, abstractmethod
from typing import Iterable
import numpy as np
from protograph_fc.core import MissingDependencyError
from protograph_fc.core import text_hash
from protograph_fc.core import suppress_model_loading_output
from .indexes import tokenize
from protograph_fc.schemas import EvidenceAtom, GraphNode
from protograph_fc.science.features import graph_node_text, source_domain
from pathlib import Path
from typing import Any, Sequence
from protograph_fc.core import file_sha256


class TextEncoder(ABC):
    dimension: int
    backend: str

    @abstractmethod
    def encode(
        self,
        texts: Iterable[str],
        *,
        show_progress: bool = False,
        total: int | None = None,
        desc: str = "Encoding texts",
    ) -> np.ndarray:
        raise NotImplementedError


class HashingTextEncoder(TextEncoder):
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.backend = "hashing"

    def encode(
        self,
        texts: Iterable[str],
        *,
        show_progress: bool = False,
        total: int | None = None,
        desc: str = "Encoding texts",
    ) -> np.ndarray:
        vectors = []
        for text in _progress_iter(
            texts, enabled=show_progress, total=total, desc=desc, unit="doc"
        ):
            vec = np.zeros(self.dimension, dtype=np.float32)
            for token in tokenize(text):
                h = int(text_hash(token, length=16), 16)
                idx = h % self.dimension
                sign = 1.0 if ((h >> 8) & 1) else -1.0
                vec[idx] += sign
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            vectors.append(vec)
        if not vectors:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack(vectors).astype(np.float32)


class SentenceTransformerTextEncoder(TextEncoder):
    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 64,
        device: str | None = None,
        quiet: bool = False,
        revision: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError(
                "Dense retrieval backend 'sentence_transformers' requires the "
                "sentence-transformers package. Install project dependencies or set "
                "retrieval.dense_backend='hashing' only for CI/no-model tests."
            ) from exc
        self.model_name = model_name
        self.batch_size = batch_size
        self.backend = "sentence_transformers"
        self.device = _resolve_device(device)
        with suppress_model_loading_output(quiet):
            self.model = SentenceTransformer(model_name, device=self.device, revision=revision)
        if hasattr(self.model, "get_embedding_dimension"):
            dim = self.model.get_embedding_dimension()
        else:
            dim = self.model.get_sentence_embedding_dimension()
        self.dimension = int(dim) if dim else 768

    def encode(
        self,
        texts: Iterable[str],
        *,
        show_progress: bool = False,
        total: int | None = None,
        desc: str = "Encoding texts",
    ) -> np.ndarray:
        arr = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
        )
        return arr.astype(np.float32, copy=False)


def build_text_encoder(config: dict | None = None) -> TextEncoder:
    config = config or {}
    backend = config.get("backend", "hashing")
    if backend == "hashing":
        return HashingTextEncoder(dimension=int(config.get("dimension", 384)))
    if backend == "sentence_transformers":
        model_name = config.get("model_name")
        if not model_name:
            raise ValueError("Dense backend 'sentence_transformers' requires model_name")
        return SentenceTransformerTextEncoder(
            model_name,
            batch_size=int(config.get("batch_size", 64)),
            device=config.get("device"),
            quiet=bool(config.get("quiet", False)),
            revision=config.get("revision"),
        )
    raise ValueError(f"Unsupported text encoder backend: {backend}")


def _resolve_device(device: str | None) -> str | None:
    requested = os.environ.get("PROTOGRAPH_RETRIEVAL_DEVICE") or device
    if requested is None or str(requested).lower() == "auto":
        try:
            import torch  # type: ignore
        except ModuleNotFoundError:
            return None
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(requested)


def _progress_iter(
    iterable: Iterable[str],
    *,
    enabled: bool,
    total: int | None,
    desc: str,
    unit: str,
) -> Iterable[str]:
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit=unit, dynamic_ncols=True)


class AtomEncoder:
    def __init__(
        self,
        *,
        backend: str = "sentence_transformers",
        model_name: str = "BAAI/bge-m3",
        dimension: int | None = None,
        device: str | None = None,
        quiet: bool = False,
        revision: str | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.text_encoder: TextEncoder
        if backend == "sentence_transformers":
            self.text_encoder = SentenceTransformerTextEncoder(
                model_name, device=device, quiet=quiet, revision=revision
            )
            self.dimension = self.text_encoder.dimension
        elif backend == "hashing":
            self.dimension = int(dimension or 384)
            self.text_encoder = HashingTextEncoder(dimension=self.dimension)
        else:
            raise ValueError(f"Unsupported atom encoder backend: {backend}")
        if dimension is not None and int(dimension) != self.dimension:
            raise ValueError(
                f"Configured atom_embedding_dim={dimension} does not match encoder dimension={self.dimension}"
            )

    def encode_atoms(self, atoms: list[EvidenceAtom], *, progress: bool = False) -> np.ndarray:
        return self.text_encoder.encode(
            [format_atom(atom) for atom in atoms],
            show_progress=progress,
            total=len(atoms),
            desc="encode evidence atoms",
        )

    def encode_graph_nodes(self, nodes: list[GraphNode], *, progress: bool = False) -> np.ndarray:
        return self.text_encoder.encode(
            [format_graph_node(node) for node in nodes],
            show_progress=progress,
            total=len(nodes),
            desc="encode graph nodes",
        )


def format_atom(atom: EvidenceAtom) -> str:
    parts = [
        f"modality={atom.modality}",
        f"publisher={source_domain(atom.url or atom.source_id)}",
        atom.text or "visual content unavailable as text",
        "entities=" + ", ".join(atom.entities),
    ]
    return " | ".join(parts)


def format_graph_node(node: GraphNode) -> str:
    parts = [
        f"node_type={node.node_type}",
        graph_node_text(node),
    ]
    return " | ".join(str(part) for part in parts)


class ImageFeatureExtractor:
    def __init__(
        self,
        backend: str = "histogram",
        bins: int = 32,
        *,
        model_name: str | None = None,
        device: str | None = None,
        quiet: bool = False,
        revision: str | None = None,
    ):
        self.backend = backend
        self.bins = bins
        self.model_name = model_name
        self.device = _resolve_torch_device(device)
        self.quiet = bool(quiet)
        self.revision = revision
        self._clip: tuple[Any, Any] | None = None

    def extract(self, image_path: str | Path) -> dict[str, Any]:
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(p)
        if self.backend == "histogram":
            return self._histogram_features(p)
        if self.backend in {"clip", "open_clip"}:
            return self._clip_features(p)
        raise ValueError(f"Unsupported image feature backend: {self.backend}")

    def extract_batch(
        self,
        image_paths: Sequence[str | Path],
        *,
        include_hash: bool = True,
    ) -> list[dict[str, Any]]:
        paths = [Path(path) for path in image_paths]
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(path)
        if self.backend == "histogram":
            return [self._histogram_features(path) for path in paths]
        if self.backend in {"clip", "open_clip"}:
            return self._clip_features_batch(paths, include_hash=include_hash)
        raise ValueError(f"Unsupported image feature backend: {self.backend}")

    def _histogram_features(self, path: Path) -> dict[str, Any]:
        from PIL import Image

        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((224, 224))
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            hist_parts = []
            for channel in range(3):
                hist, _ = np.histogram(arr[:, :, channel], bins=self.bins, range=(0.0, 1.0))
                hist = hist.astype(np.float32)
                hist = hist / max(float(hist.sum()), 1.0)
                hist_parts.append(hist)
            vector = np.concatenate(hist_parts)
        return {
            "backend": "histogram",
            "image_path": str(path),
            "sha256": file_sha256(path),
            "vector": vector.tolist(),
        }

    def _clip_features(self, path: Path) -> dict[str, Any]:
        return self._clip_features_batch([path], include_hash=True)[0]

    def _clip_features_batch(
        self,
        paths: Sequence[Path],
        *,
        include_hash: bool,
    ) -> list[dict[str, Any]]:
        try:
            import torch  # type: ignore
            from PIL import Image, ImageFile
            from transformers import CLIPModel, CLIPProcessor  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError(
                "Visual retrieval backend 'clip' requires torch and transformers. "
                "Install model dependencies or configure image backend 'histogram' only "
                "for CI/no-model tests."
            ) from exc
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        if self._clip is None:
            model_name = self.model_name or "openai/clip-vit-base-patch32"
            with suppress_model_loading_output(self.quiet):
                processor = CLIPProcessor.from_pretrained(model_name, revision=self.revision)
                model = CLIPModel.from_pretrained(model_name, revision=self.revision)
            if self.device:
                model.to(self.device)
            model.eval()
            self._clip = (processor, model)
        if self._clip is None:
            raise RuntimeError("CLIP model was not initialized")
        processor, model = self._clip
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt", padding=True)
        if self.device:
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            features = _as_feature_tensor(model.get_image_features(**inputs))
            if getattr(features, "ndim", 0) == 1:
                features = features.unsqueeze(0)
            features = torch.nn.functional.normalize(features, dim=-1)
        vectors = features.detach().cpu().numpy().astype(np.float32, copy=False)
        results = []
        for path, vector in zip(paths, vectors, strict=True):
            result = {
                "backend": "clip",
                "image_path": str(path),
                "vector": vector.tolist(),
            }
            if include_hash:
                result["sha256"] = file_sha256(path)
            results.append(result)
        return results


def _as_feature_tensor(output: Any) -> Any:
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        hidden = output.last_hidden_state
        if getattr(hidden, "ndim", 0) >= 3:
            return hidden[:, 0]
        return hidden
    if isinstance(output, (tuple, list)) and output:
        return _as_feature_tensor(output[0])
    return output


def _resolve_torch_device(device: str | None) -> str | None:
    requested = os.environ.get("PROTOGRAPH_RETRIEVAL_DEVICE") or device
    if requested is None or str(requested).lower() == "auto":
        try:
            import torch  # type: ignore
        except ModuleNotFoundError:
            return None
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(requested)
