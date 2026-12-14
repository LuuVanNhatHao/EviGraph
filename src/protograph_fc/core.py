from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
import contextlib
import io
import os
import sys
from typing import Iterable, TypeVar
import pickle
from typing import Iterator


class ProtoGraphError(Exception):
    """Base exception for project-specific failures."""


class ConfigError(ProtoGraphError):
    """Raised when configuration cannot be loaded or validated."""


class ConfigValidationError(ConfigError):
    """Raised when a configuration file contains invalid or unknown keys."""


class DataValidationError(ProtoGraphError):
    """Raised when required data files or directories are missing."""


class MissingDependencyError(ProtoGraphError):
    """Raised when an optional runtime dependency is needed but unavailable."""


class ArtifactMissingError(ProtoGraphError):
    """Raised when a required generated artifact is missing."""


def stable_hash(payload: Any, *, length: int = 16) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def text_hash(text: str, *, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def file_sha256(
    path: str | Path,
    *,
    chunk_size: int = 1024 * 1024,
    progress: Callable[[int], None] | None = None,
) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
            if progress is not None:
                progress(len(chunk))
    return digest.hexdigest()


@contextlib.contextmanager
def suppress_model_loading_output(enabled: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return
    previous_hf_progress = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            yield
        finally:
            if previous_hf_progress is None:
                os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
            else:
                os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = previous_hf_progress


T = TypeVar("T")


def progress_message(enabled: bool, message: str) -> None:
    if not enabled:
        return
    try:
        from tqdm.auto import tqdm

        tqdm.write(message, file=sys.stderr)
    except ImportError:
        print(message, file=sys.stderr, flush=True)


def progress_iter(
    iterable: Iterable[T],
    *,
    enabled: bool,
    desc: str,
    unit: str,
    total: int | None = None,
    leave: bool = True,
) -> Iterable[T]:
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        dynamic_ncols=True,
        mininterval=1.0,
        leave=leave,
    )


def count_lines(path: str | Path) -> int:
    with Path(path).open("rb") as handle:
        return sum(1 for _ in handle)


def set_progress_postfix(iterator: Iterable[Any], **values: Any) -> None:
    setter = getattr(iterator, "set_postfix", None)
    if callable(setter):
        setter(**values)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload: Any, *, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=indent)
        f.write("\n")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, records: Iterable[Any]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as f:
        for record in records:
            if hasattr(record, "model_dump"):
                record = record.model_dump(mode="json")
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def write_pickle(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(payload, f)


def read_pickle(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def label_names(num_labels: int = 4) -> list[str]:
    from protograph_fc.schemas.labels import ID_TO_VERDICT

    return [ID_TO_VERDICT.get(label, str(label)) for label in range(num_labels)]


def normalize_probs(values: list[float], *, num_labels: int = 4) -> list[float]:
    probs = [max(0.0, float(value)) for value in values[:num_labels]]
    if len(probs) < num_labels:
        probs.extend([0.0] * (num_labels - len(probs)))
    total = sum(probs)
    if total <= 0.0:
        return [1.0 / max(num_labels, 1) for _ in range(num_labels)]
    return [value / total for value in probs]


def probs_dict(probs: list[float], *, num_labels: int = 4) -> dict[str, float]:
    return {name: float(probs[idx]) for idx, name in enumerate(label_names(num_labels))}
