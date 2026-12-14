from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator

from protograph_fc.core import file_sha256 as file_fingerprint


class ArtifactError(ValueError):
    """An incomplete, historical, or incompatible artifact cannot be reused."""


def fingerprint(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_json(path: str | Path, value: Any, *, replace: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The target name can already be long under a protocol/diagnostic run root.
    # A sibling UUID retains atomic publication without repeating that basename.
    temp = path.with_name("partial-" + uuid.uuid4().hex)
    with temp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    if replace:
        os.replace(temp, path)
    else:
        # Hard-link publication is exclusive: a racing writer cannot replace history.
        os.link(temp, path)
        temp.unlink()


def write_jsonl(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            )


def namespace(root: str | Path, protocol: dict, stage: str, identity: str) -> Path:
    components = (protocol["benchmark"], protocol["protocol_id"], stage, identity)
    if any(not str(v) or any(c in str(v) for c in ("/", "\\", "..", ":")) for v in components):
        raise ArtifactError("Unsafe artifact namespace")
    # Short path components support Windows; sealed records retain full 256-bit IDs.
    # Artifact validation rejects a shortened-path collision.
    version = (
        "canonical-v2" if protocol["protocol_id"].startswith("canonical-v2-") else "canonical-v1"
    )
    protocol_directory = protocol["protocol_id"].removeprefix(version + "-")
    return Path(root) / version / protocol["benchmark"] / protocol_directory / stage / identity[:32]


def _payload_fingerprints(paths, *, progress, desc):
    from tqdm.auto import tqdm

    if progress is None:
        from protograph_fc.runtime import progress_enabled

        progress = progress_enabled()
    with (
        tqdm(
            total=sum(path.stat().st_size for path in paths.values()),
            desc=desc,
            unit="B",
            unit_scale=True,
            dynamic_ncols=True,
        )
        if progress
        else nullcontext(None)
    ) as bar:
        for name, path in paths.items():
            checksum = (
                file_fingerprint(path, progress=bar.update)
                if bar is not None
                else file_fingerprint(path)
            )
            yield name, checksum


@contextmanager
def artifact_writer(
    target: str | Path,
    *,
    kind: str,
    identity: str,
    dependencies: dict | None = None,
    progress: bool | None = None,
) -> Iterator[Path]:
    """Publish an immutable directory only after every payload has been written."""
    target = Path(target)
    if target.exists():
        raise ArtifactError(f"Refusing to overwrite existing artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_name(target.name + ".lock")
    from protograph_fc.experiments.recovery import process_lock

    with process_lock(lock):
        if target.exists():
            raise ArtifactError(f"Refusing to overwrite existing artifact: {target}")
        staging = target.with_name(target.name[:16] + ".partial-" + uuid.uuid4().hex[:12])
        staging.mkdir()
        # Preserve incomplete staging for diagnosis. Training recovery uses
        # fit_resumable; this writer publishes complete immutable bundles.
        yield staging
        files = dict(
            _payload_fingerprints(
                {
                    p.relative_to(staging).as_posix(): p
                    for p in sorted(staging.rglob("*"))
                    if p.is_file()
                },
                progress=progress,
                desc="Sealing " + kind,
            )
        )
        atomic_json(
            staging / "_artifact.json",
            {
                "schema": "evigraph-artifact-v1",
                "category": "canonical",
                "kind": kind,
                "identity": identity,
                "complete": True,
                "dependencies": dependencies or {},
                "files": files,
            },
        )
        staging.rename(target)


def validate_artifact(
    path: str | Path,
    *,
    kind: str | None = None,
    identity: str | None = None,
    progress: bool | None = None,
) -> dict:
    path = Path(path)
    marker = path / "_artifact.json"
    if not marker.is_file():
        raise ArtifactError(
            f"Historical or incomplete artifact has no canonical completion record: {path}"
        )
    record = json.loads(marker.read_text(encoding="utf-8"))
    if (
        record.get("schema") != "evigraph-artifact-v1"
        or record.get("category") != "canonical"
        or record.get("complete") is not True
    ):
        raise ArtifactError("Artifact schema/category/completion mismatch")
    if kind and record.get("kind") != kind:
        raise ArtifactError("Artifact kind mismatch")
    if identity and record.get("identity") != identity:
        raise ArtifactError("Artifact fingerprint mismatch")
    actual = {
        p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() and p != marker
    }
    if actual != set(record.get("files", {})):
        raise ArtifactError("Incomplete artifact payload membership")
    candidates = {}
    for rel in record["files"]:
        candidate = (path / rel).resolve()
        if not candidate.is_relative_to(path.resolve()) or not candidate.is_file():
            raise ArtifactError(f"Artifact payload checksum mismatch: {rel}")
        candidates[rel] = candidate
    for rel, checksum in _payload_fingerprints(
        candidates, progress=progress, desc="Validating " + record.get("kind", "artifacts")
    ):
        if checksum != record["files"][rel]:
            raise ArtifactError(f"Artifact payload checksum mismatch: {rel}")
    return record
