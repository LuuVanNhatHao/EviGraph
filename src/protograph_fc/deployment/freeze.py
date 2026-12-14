"""Dependency-free content verification; usable before installing ML packages."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from protograph_fc.science.artifacts import file_fingerprint as sha, fingerprint as digest


def source_files(root):
    root = Path(root)
    files = []
    for directory in ("src", "script", "configs", "tests", "docs", ".github"):
        files.extend(
            p
            for p in (root / directory).rglob("*")
            if p.is_file()
            and not any(part == "__pycache__" or part.endswith(".egg-info") for part in p.parts)
            and p.suffix in {".py", ".json", ".yaml", ".yml", ".txt", ".md"}
        )
    files.extend(root.glob("*.py"))
    files.extend(
        root / n
        for n in (".gitignore", ".gitattributes", "pyproject.toml", "requirements.txt", "README.md")
    )
    files.extend(root / n for n in ("CITATION.cff", "LICENSE") if (root / n).is_file())
    return sorted(set(files))


def create_freeze(root):
    from protograph_fc.science.architecture import (
        architecture_fingerprint,
        architecture_source_hashes,
    )
    from protograph_fc.experiments.registry import FROZEN

    root = Path(root).resolve()
    if architecture_fingerprint() != FROZEN:
        raise ValueError("Scientific implementation differs from its validated release")
    files = {p.relative_to(root).as_posix(): sha(p) for p in source_files(root)}
    return {
        "schema_version": "evigraph-phase04-content-freeze-v2",
        "release_tag": None,
        "predecessor_tag": None,
        "software_release": "0.6.0",
        "architecture_fingerprint": FROZEN,
        "content_id": digest(files),
        "files": files,
        "frozen_architecture_sources": architecture_source_hashes(),
        "status": "PORTABLE_CPU_VALIDATED_GPU_UNTESTED",
        "scientific_registration": {"configurations": 27, "seeds": [13, 44, 123, 256, 2024]},
        "results_prepopulated": False,
    }


def verify_freeze(root, manifest=None):
    from protograph_fc.experiments.registry import FROZEN

    root = Path(root).resolve()
    manifest = Path(manifest) if manifest else root / "phase04_freeze.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record["architecture_fingerprint"] != FROZEN or record["content_id"] != digest(
        record["files"]
    ):
        raise ValueError("Invalid freeze identity")
    actual = {p.relative_to(root).as_posix() for p in source_files(root)}
    if actual != set(record["files"]):
        raise ValueError(
            "Source membership changed after freeze: " + str(sorted(actual ^ set(record["files"])))
        )
    for name, expected in record["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha(path) != expected:
            raise ValueError("Source changed after freeze: " + name)
    for name, expected in record["frozen_architecture_sources"].items():
        if sha(root / "src/protograph_fc" / name) != expected:
            raise ValueError("Core architecture changed")
    return record


def git_hygiene(root):
    root = Path(root).resolve()
    command = ["git", "-c", "safe.directory=" + root.as_posix(), "ls-files", "-z"]
    tracked = (
        subprocess.run(command, cwd=root, capture_output=True, check=True)
        .stdout.decode()
        .strip("\0")
        .split("\0")
    )
    banned = re.compile(
        r"(^|/)(data|data_external|artifacts[^/]*|checkpoints|runs|logs|output|outputs|model_cache|\.aws|\.ssh|\.codex)/|(^|/)\.env($|\.)|\.(pt|pth|ckpt|bin|safetensors|pkl|pickle|npy|npz|jsonl|parquet|csv|pem|key|zip|docx|pdf)$|research_finalization/[^/]+/"
    )
    violations = [p for p in tracked if p and banned.search(p) and not p.endswith(".env.example")]
    # Credential findings contain paths only; matched values stay private.
    secret_paths = []
    token = re.compile(
        rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|hf_[A-Za-z0-9]{30,}"
    )
    for name in tracked:
        path = root / name
        if (
            path.is_file()
            and path.stat().st_size <= 2 * 1024**2
            and token.search(path.read_bytes())
        ):
            secret_paths.append(name)
    if violations or secret_paths:
        raise ValueError(
            "Tracked deployment exclusions or credential signatures: "
            + str(sorted(set(violations + secret_paths)))
        )
    return {
        "tracked_files": len([p for p in tracked if p]),
        "prohibited_tracked_files": [],
        "credential_signatures": [],
    }
