"""Download once and resume extraction with: python data_unzip.py."""

from __future__ import annotations

import errno
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import uuid
import zipfile
import zlib

from tqdm import tqdm

FILE_ID = "1y8JUI_iuzltbnG9INwTmq8YX_QcR95rh"
ROOT = Path(__file__).resolve().parent


def ensure_archive(archive):
    archive = Path(archive)
    if archive.exists():
        if not zipfile.is_zipfile(archive):
            raise ValueError(
                f"Existing {archive} is not a readable ZIP. Keep it for inspection; supply a complete ZIP before retrying."
            )
        print(f"Reusing existing ZIP: {archive}", flush=True)
        return archive
    if archive.name.casefold() in {"m4fc.zip", "mcfend.zip"}:
        raise FileNotFoundError(
            f"Upload the external archive before extraction: {archive}. No download source is configured for this benchmark."
        )
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: pip install -r requirements.txt") from exc
    print(f"Downloading {archive.name}; interrupted .part downloads will be resumed.", flush=True)
    try:
        result = gdown.download(id=FILE_ID, output=str(archive), quiet=False, resume=True)
    except Exception as exc:
        message = str(exc)
        if any(
            term in message.casefold()
            for term in ("too many users", "download quota", "quota exceeded")
        ):
            raise RuntimeError(
                "Google Drive download quota exceeded for this file. Retry when Drive permits downloads, "
                "or place an existing complete data.zip beside this script. "
                "Browser access while signed in may still work. Partial downloads are retained."
            ) from exc
        if isinstance(exc, OSError):
            raise
        raise RuntimeError("Download failed: " + message) from exc
    if not result or not zipfile.is_zipfile(archive):
        raise RuntimeError(
            "Download did not produce a readable ZIP. Partial files are retained; inspect the download message before retrying."
        )
    return archive


def member_target(destination, name):
    # Archive names cannot escape the chosen destination. Existing user mounts
    # and directory links still resolve to their intended storage locations.
    relative = PurePosixPath(name.replace("\\", "/"))
    if relative.is_absolute() or PureWindowsPath(name).drive or ".." in relative.parts:
        raise ValueError(f"ZIP member escapes its destination: {name}")
    return destination.joinpath(*relative.parts).resolve()


def matches_member(target, info):
    if not target.is_file() or target.stat().st_size != info.file_size:
        return False
    checksum = 0
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024**2), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF == info.CRC


def check_space(pending):
    filesystems = {}
    for info, target in pending:
        probe = target.parent
        while not probe.exists():
            probe = probe.parent
        device = probe.stat().st_dev
        state = filesystems.setdefault(device, {"probe": probe, "delta": 0, "peak": 0})
        old_size = target.stat().st_size if target.is_file() else 0
        # A replacement is published only after its full temporary copy exists.
        state["peak"] = max(state["peak"], state["delta"] + info.file_size)
        state["delta"] += info.file_size - old_size
    for state in filesystems.values():
        free = shutil.disk_usage(state["probe"]).free
        required = state["peak"]
        print(
            f"Storage at {state['probe']}: {free / 1024**3:.2f} GiB free; at least {required / 1024**3:.2f} GiB needed before filesystem overhead.",
            flush=True,
        )
        if free < required:
            raise OSError(
                errno.ENOSPC,
                "Insufficient space for the remaining ZIP contents. Free or expand this filesystem, then rerun the same command.",
                str(state["probe"]),
            )


def extract_archive(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        entries = {}
        directories = set()
        for info in source.infolist():
            target = member_target(destination, info.filename)
            if info.is_dir():
                directories.add(target)
            else:
                entries[target] = info  # Match extractall's last-member semantics.
        pending = []
        skipped = 0
        for target, info in tqdm(entries.items(), desc="Checking extracted files", unit="file"):
            if matches_member(target, info):
                skipped += 1
            else:
                pending.append((info, target))
        print(f"Already complete: {skipped}; remaining: {len(pending)} files.", flush=True)
        check_space(pending)
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        for info, target in tqdm(pending, desc="Extracting remaining files", unit="file"):
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(".unzip-" + uuid.uuid4().hex + ".part")
            created = False
            try:
                with temporary.open("xb") as output:
                    created = True
                    with source.open(info) as member:
                        shutil.copyfileobj(member, output, length=1024**2)
                os.replace(temporary, target)
            finally:
                if created:
                    temporary.unlink(missing_ok=True)
    return {"skipped": skipped, "extracted": len(pending)}


def main(archive=None, destination=None):
    archive = ROOT / "data.zip" if archive is None else Path(archive)
    destination = ROOT if destination is None else Path(destination)
    result = extract_archive(ensure_archive(archive), destination)
    print(f"Done: {result['extracted']} extracted; {result['skipped']} reused.", flush=True)
    return result


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "Interrupted. Rerun the same command to reuse the ZIP and completed files.",
            file=sys.stderr,
        )
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"data_unzip: {exc}", file=sys.stderr)
        raise SystemExit(2)
